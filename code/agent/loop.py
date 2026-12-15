"""The agent loop for one case: role "agent" (Nemotron Super VL), tool calls, submit gate.

Limits from docs/KE-HOACH.md section 4: at most 8 model steps per case, max_tokens >= 4096,
temperature 0, thinking on, 60 s per call, responses cached by the router. A step whose reasoning
hits max_tokens without a tool call is retried once with thinking off and a short reminder. The gate may
reject a plan twice; a third rejection, running out of steps or an error lands the case on
the deterministic baseline plan, flagged in the trace.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from agent import gate
from agent.prompts import SYSTEM_PROMPT, case_message
from agent.retrieval import CaseContext
from agent.tools import TOOL_SCHEMAS, baseline_row, call_tool
from data.store import DataStore, Request
from llm.router import LLMRouter

MAX_STEPS = 8
MAX_FIXES = 2
MAX_TOKENS = 8192


@dataclass
class CaseRun:
    case_id: str
    row: dict[str, str]
    accepted: bool
    flags: list[str] = field(default_factory=list)
    steps: int = 0
    model_calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    trace: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("case_id", "accepted", "flags", "steps", "model_calls",
                                              "prompt_tokens", "output_tokens", "seconds")}


def _assistant_message(message: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "assistant", "content": message.get("content") or ""}
    calls = message.get("tool_calls") or []
    if calls:
        out["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                             for c in calls]
    return out


LENGTH_NUDGE = ("Your reasoning reached the output limit before any tool call. Do not reason at length now: "
                "call the next tool you need, or call submit_plan with the plan, using the evidence already gathered.")


def _finish_reason(result: Any) -> str | None:
    try:
        return (result.raw.get("choices") or [{}])[0].get("finish_reason")
    except AttributeError:
        return None


def _step(router: LLMRouter, messages: list[dict[str, Any]], run: "CaseRun", case_id: str, *,
          thinking: bool, retry: bool = False) -> Any:
    result = router.chat(messages, tools=TOOL_SCHEMAS, tool_choice="auto", temperature=0, max_tokens=MAX_TOKENS,
                         thinking=thinking, purpose=f"agent_step_{run.steps}" + ("_retry_no_thinking" if retry else ""),
                         case_id=case_id)
    run.model_calls += 1
    run.prompt_tokens += result.usage["prompt_tokens"]
    run.output_tokens += result.usage["billed_output_tokens"]
    message = result.message or {}
    calls = message.get("tool_calls") or []
    run.trace.append({"event": "model", "step": run.steps, "cached": result.cached, "thinking": thinking,
                      "retry_after_length_cutoff": retry, "finish_reason": _finish_reason(result),
                      "usage": result.usage, "content": message.get("content"),
                      "reasoning_chars": len(result.reasoning or ""),
                      "tool_calls": [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                                     for c in calls]})
    return result


def run_case(store: DataStore, request: Request, router: LLMRouter | None = None, *,
             run_id: str | None = None) -> CaseRun:
    router = router or LLMRouter.for_role("agent", timeout=60, max_attempts=4, run_id=run_id)
    ctx = CaseContext(store, request)
    run = CaseRun(request.case_id, row={}, accepted=False)
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                      {"role": "user", "content": case_message(request)}]
    started = time.time()
    rejections = 0
    try:
        while run.steps < MAX_STEPS:
            run.steps += 1
            result = _step(router, messages, run, request.case_id, thinking=True)
            message = result.message or {}
            calls = message.get("tool_calls") or []
            if not calls and _finish_reason(result) == "length":
                # Reasoning used the whole max_tokens budget without a tool call: retry this step once with
                # thinking off and a short reminder, instead of spending another step on the same reasoning.
                retry = messages + [{"role": "user", "content": LENGTH_NUDGE}]
                result = _step(router, retry, run, request.case_id, thinking=False, retry=True)
                message = result.message or {}
                calls = message.get("tool_calls") or []
                if calls:
                    messages.append(retry[-1])
            messages.append(_assistant_message(message))
            if not calls:
                messages.append({"role": "user", "content": "Use the tools. When the plan is ready, call submit_plan."})
                continue
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError as error:
                    output = {"error": f"arguments are not valid JSON: {error}"}
                else:
                    output = call_tool(ctx, name, args)
                run.trace.append({"event": "tool", "step": run.steps, "name": name,
                                  "arguments": call["function"]["arguments"],
                                  "result": output if name in ("allocate", "price_test", "submit_plan")
                                  else {"chars": len(json.dumps(output, ensure_ascii=False))}})
                if name == "submit_plan" and isinstance(output, dict):
                    if output.get("accepted"):
                        run.row, run.accepted = output["row"], True
                        output = {"accepted": True}
                    else:
                        rejections += 1
                        if rejections > MAX_FIXES:
                            run.flags.append(f"gate rejected the plan {rejections} times")
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(output, ensure_ascii=False, separators=(",", ":"))})
            if run.accepted or rejections > MAX_FIXES:
                break
        if not run.accepted and not run.flags:
            run.flags.append(f"no accepted plan within {MAX_STEPS} steps")
    except Exception as error:  # noqa: BLE001 - any failure lands on the baseline plan
        run.flags.append(f"error: {type(error).__name__}: {str(error)[:300]}")
    if not run.accepted:
        run.row = baseline_row(ctx, reason="; ".join(run.flags))
        run.flags.append("fallback: deterministic baseline plan")
    run.seconds = round(time.time() - started, 1)
    run.trace.insert(0, {"event": "case", "case_id": request.case_id, "as_of": request.as_of,
                         "seen_ids": sorted(ctx.seen_ids)})
    return run
