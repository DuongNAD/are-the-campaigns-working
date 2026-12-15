"""Token and cost report for the run that produced output.csv, from the router's usage log.

Every model call goes through llm/router.py, which appends one line per call to runs/usage.jsonl
(run_id, case_id, purpose, provider, model, ok, cached, prompt/completion/hidden reasoning/billed output
tokens). This tool groups those lines into three parts of the submitted run:

- agent: the scored 500-case run (default run_id full_v1), including reruns of single cases
- media: the one-off creative cards (run_id creative_cards); made once, shared by every case
- judge: the tier 3 evaluator (default run_id judge_full_v1)

Token rules:
- input tokens = prompt_tokens of calls that reached the API (cache hits cost nothing and are counted apart)
- output tokens = billed_output_tokens, which include hidden reasoning tokens (Gemini reports its thinking
  only in total_tokens; the router puts the difference in hidden_reasoning_tokens)
- failed calls (rate limits, timeouts) are counted as calls but carry no tokens

Cost: the NVIDIA API Catalog endpoints and the Gemini free tier charged nothing for this run, so the
actual cost is $0. The estimate uses the reference prices in PRICES (sources in PRICE_SOURCE), or
figures given with --price.

Usage (from code/):
    python -m evaluation.usage_report [--agent-run full_v1] [--judge-run judge_full_v1]
        [--requests 500] [--price MODEL=IN,OUT ...] [--out evaluation/usage_report.md]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
USAGE_LOG = CODE_DIR / "runs" / "usage.jsonl"

# Reference prices in USD per 1M tokens (input, output) for an equivalent commercial estimate.
# The NVIDIA API Catalog developer endpoints used here are free and publish no per-token price, so the
# Nemotron rows use public prices of third-party hosts serving the same open-weight MoE model.
PRICES: dict[str, tuple[float, float]] = {
    "gemini-4-hydrogen": (1.50, 7.50),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": (0.20, 0.50),
    "nvidia/nemotron-3-ultra-550b-a55b": (0.50, 2.20),
}
PRICE_SOURCE = {
    "gemini-4-hydrogen": "Google Gemini API paid tier list price (thinking billed as output); docs/chon-model.md",
    "nvidia/nemotron-3.5-super-vl-120b-a12b": "Baseten hosted price as listed by the Bifrost LLM cost calculator "
                                              "(getmaxim.ai), 2026-12-09; other hosts list $0.10-0.20 input",
    "nvidia/nemotron-3-ultra-550b-a55b": "DeepInfra / Doubleword realtime price as listed by getdeploying.com and "
                                         "docs.doubleword.ai; other hosts list $0.25-1.00 input, $2.50-3.60 output",
}
PROVIDER_NOTE = {"nvidia": "NVIDIA API Catalog (free developer endpoint)", "gemini": "Google Gemini API (free tier)"}


def load(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def tally(rows: list[dict[str, Any]]) -> dict[str, Any]:
    t = defaultdict(int)
    for r in rows:
        t["calls"] += 1
        if not r.get("ok"):
            t["failed"] += 1
            continue
        if r.get("cached"):
            t["cache_hits"] += 1
            continue
        t["api_calls"] += 1
        t["input"] += r.get("prompt_tokens") or 0
        t["output"] += r.get("billed_output_tokens") or r.get("completion_tokens") or 0
        t["hidden"] += r.get("hidden_reasoning_tokens") or 0
    t["total"] = t["input"] + t["output"]
    return dict(t)


def cost(model: str, t: dict[str, Any], prices: dict[str, tuple[float, float]]) -> float | None:
    if model not in prices:
        return None
    price_in, price_out = prices[model]
    return t.get("input", 0) / 1e6 * price_in + t.get("output", 0) / 1e6 * price_out


def _row(label: str, model: str, t: dict[str, Any], n: int, prices: dict[str, tuple[float, float]]) -> str:
    c = cost(model, t, prices) if model else None
    return (f"| {label} | {t.get('calls', 0):,} | {t.get('api_calls', 0):,} | {t.get('cache_hits', 0):,} | "
            f"{t.get('failed', 0):,} | {t.get('input', 0):,} | {t.get('output', 0):,} | {t.get('hidden', 0):,} | "
            f"{t.get('total', 0):,} | {t.get('input', 0) / n:,.0f} | {t.get('output', 0) / n:,.0f} | $0.00 | "
            + ("n/a" if c is None and model else f"${c:,.2f}" if c is not None else "{est}") + " |")


TABLE = ["| Model | Calls | API calls | Cache hits | Failed | Input tokens | Billed output tokens | "
         "of which hidden reasoning | Total tokens | Input / request | Output / request | Actual cost | "
         "Est. cost at reference prices |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]


def _section(title: str, intro: str, rows: list[dict[str, Any]], n: int,
             prices: dict[str, tuple[float, float]]) -> tuple[list[str], dict[str, int], float]:
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_model[r["model"]].append(r)
    out = [f"## {title}", "", intro, ""] + TABLE
    total: dict[str, int] = defaultdict(int)
    est = 0.0
    for model, group in sorted(by_model.items()):
        t = tally(group)
        est += cost(model, t, prices) or 0.0
        for k, v in t.items():
            total[k] += v
        out.append(_row(f"`{model}`", model, t, n, prices))
    out.append(_row("**Total**", "", total, n, prices).replace("{est}", f"${est:,.2f}"))
    out += ["", f"Per request (÷ {n}): {total['calls'] / n:.2f} calls, {total['input'] / n:,.0f} input tokens, "
                f"{total['output'] / n:,.0f} billed output tokens, {total['total'] / n:,.0f} total tokens; "
                f"actual cost $0.00, estimated ${est / n:,.4f} at reference prices.", ""]
    return out, total, est


def build(rows: list[dict[str, Any]], agent_runs: list[str], judge_runs: list[str], requests: int,
          prices: dict[str, tuple[float, float]]) -> str:
    n = max(1, requests)
    agent = [r for r in rows if r.get("run_id") in agent_runs]
    agent_run = "`, `".join(agent_runs)
    media = [r for r in rows if r.get("run_id") == "creative_cards"]
    judge = [r for r in rows if r.get("run_id") in judge_runs]
    judge_run = "`, `".join(judge_runs)
    cases = {r.get("case_id") for r in agent if r.get("case_id")}
    provider = {r["model"]: r.get("provider", "?") for r in agent + media + judge}

    lines = ["# Token usage and cost report", "",
             f"Source: `code/runs/usage.jsonl`, one line per model call written by `code/llm/router.py`. "
             f"Generated by `python -m evaluation.usage_report`. Averages divide by the {requests} scored "
             f"requests ({len(cases)} case IDs appear in the agent run's calls).", "",
             "- **Output tokens are billed output tokens**: the visible completion plus hidden reasoning tokens "
             "(Nemotron counts its reasoning in completion tokens; Gemini reports its thinking only in "
             "total_tokens, and the router logs the difference as hidden reasoning).",
             "- **Input tokens** count only calls that reached the API. Answers served from the router's disk "
             "cache cost nothing and are listed as cache hits. Failed calls (HTTP 429 rate limits, timeouts) "
             "are counted as calls with no tokens.",
             "- **Actual cost charged: $0.00.** The agent and the judge used NVIDIA API Catalog developer "
             "endpoints, which are free; the creative cards used the Gemini API free tier.",
             "- **Estimated cost** is what the same tokens would cost at the reference commercial prices below.",
             "", "## Models and reference prices", "",
             "| Provider | Model | Role | Reference price, USD per 1M tokens (input / output) | Price source |",
             "|---|---|---|---:|---|"]
    roles = {}
    for part, group in (("agent (every request)", agent), ("creative cards (one-off media analysis)", media),
                        ("tier 3 judge", judge)):
        for r in group:
            roles.setdefault(r["model"], set()).add(part)
    for model in sorted(roles):
        price = prices.get(model)
        lines.append(f"| {PROVIDER_NOTE.get(provider[model], provider[model])} | `{model}` | "
                     f"{', '.join(sorted(roles[model]))} | "
                     + (f"{price[0]:.2f} / {price[1]:.2f}" if price else "none") + " | "
                     f"{PRICE_SOURCE.get(model, 'given with --price' if price else '-')} |")
    lines += ["", "NVIDIA publishes no per-token price for its free developer endpoints (build.nvidia.com); a "
              "production NIM deployment is licensed per GPU instead. The Nemotron reference prices are public "
              "per-token prices of hosts serving the same open-weight mixture-of-experts models, so the estimate "
              "shows the order of magnitude, not a quote.", ""]

    run_rows = agent + media
    sec, run_total, run_est = _section(
        "Run that generated output.csv",
        f"The scored agent run(s) `{agent_run}` over all {requests} requests, including every rerun of a "
        "single case (API-error retries, cases rerun after a fix, and targeted reruns whose checkpoints were "
        "merged into the scored run, counted whether or not their result was kept), plus the creative cards "
        "(`creative_cards`): made once for the 88 media files and read by every case from its cached card. "
        "Final cards: all 28 videos and 13 images analysed by Gemini; 47 images read by the Nemotron VL model "
        "(10 directly, 37 when every Gemini key was rate-limited). The Nemotron calls also include frame "
        "screening of sampled video frames. Gemini's failed calls are free-tier HTTP 429s that failed over to "
        "the next key.", run_rows, n, prices)
    lines += sec
    sec, judge_total, judge_est = _section(
        "Evaluator tier 3 (LLM judge)",
        f"The judge run `{judge_run}`: one verdict per scored case (thinking on, retried with thinking off when "
        "no verdict could be parsed), including rejudged cases. Tiers 1 and 2 are deterministic and make no "
        "model calls.", judge, n, prices)
    lines += sec
    all_total = {k: run_total.get(k, 0) + judge_total.get(k, 0) for k in set(run_total) | set(judge_total)}
    lines += ["## Everything together", "", "| | Total | Per request (÷ {}) |".format(requests), "|---|---:|---:|",
              f"| Model calls | {all_total['calls']:,} | {all_total['calls'] / n:.2f} |",
              f"| Calls that reached the API | {all_total['api_calls']:,} | {all_total['api_calls'] / n:.2f} |",
              f"| Input tokens | {all_total['input']:,} | {all_total['input'] / n:,.0f} |",
              f"| Billed output tokens (incl. hidden reasoning) | {all_total['output']:,} | "
              f"{all_total['output'] / n:,.0f} |",
              f"| Total tokens | {all_total['total']:,} | {all_total['total'] / n:,.0f} |",
              "| Actual cost charged | $0.00 | $0.00 |",
              f"| Estimated cost at reference prices | ${run_est + judge_est:,.2f} | "
              f"${(run_est + judge_est) / n:,.4f} |", "",
              "## Notes", "",
              "- The creative cards ran once for all 88 media files; dividing them by the request count spreads "
              "that one-off cost.",
              "- Sample runs (37 worked examples) used while developing are not part of the submitted run and are "
              "left out.",
              "- To price with other figures, rerun with `--price MODEL=IN,OUT` (USD per 1M tokens).", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Token and cost report from runs/usage.jsonl.")
    parser.add_argument("--agent-run", nargs="+", default=["full_v1", "targeted_v1"],
                        help="run IDs whose calls produced the checkpoints behind output.csv")
    parser.add_argument("--judge-run", nargs="+", default=["judge_full_v1", "judge_targeted_v1"],
                        help="run IDs of the tier 3 judge, including rejudged cases")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--price", action="append", default=[], help="MODEL=IN,OUT in USD per 1M tokens")
    parser.add_argument("--log", type=Path, default=USAGE_LOG)
    parser.add_argument("--out", type=Path, default=CODE_DIR / "evaluation" / "usage_report.md")
    args = parser.parse_args()
    prices = dict(PRICES)
    for item in args.price:
        model, _, pair = item.partition("=")
        price_in, price_out = (float(x) for x in pair.split(","))
        prices[model] = (price_in, price_out)
    text = build(load(args.log), args.agent_run, args.judge_run, args.requests, prices)
    args.out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
