"""The agent loop retries a step cut by max_tokens once, with thinking off."""

from llm.router import LLMResult
from agent import loop
from data.store import DataStore


def _result(calls, finish):
    message = {"role": "assistant", "content": None, "tool_calls": calls}
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "hidden_reasoning_tokens": 0,
             "billed_output_tokens": 5, "total_tokens": 15}
    return LLMResult(None, None, message, usage, "m", 1, False, 1, 1, {"choices": [{"finish_reason": finish}]})


class ScriptedRouter:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"thinking": kwargs.get("thinking"), "last": messages[-1]["content"]})
        return self.results.pop(0)


def test_length_cutoff_is_retried_without_thinking():
    store = DataStore()
    request = store.requests(sample=True)["case_01"]
    tool = [{"id": "c1", "type": "function", "function": {"name": "get_case", "arguments": "{}"}}]
    router = ScriptedRouter([_result([], "length"), _result(tool, "tool_calls")]
                            + [_result([], "length"), _result([], "stop")] * 7)
    run = loop.run_case(store, request, router)
    assert router.calls[0]["thinking"] is True
    assert router.calls[1]["thinking"] is False and router.calls[1]["last"] == loop.LENGTH_NUDGE
    retried = [e for e in run.trace if e.get("event") == "model" and e.get("retry_after_length_cutoff")]
    assert retried and retried[0]["tool_calls"][0]["name"] == "get_case"
    assert not run.accepted and "fallback: deterministic baseline plan" in run.flags
