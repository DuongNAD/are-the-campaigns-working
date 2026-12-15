"""Tier 3 judge: reply parsing and trace steps (no model calls)."""

from evaluation.tier3 import parse_verdict, trace_steps

REPLY = """Thinking about it... {"not": "this"}
Final:
{"evidence": {"verdict": "pass", "reason": "cites the latest reports"},
 "reasoning": {"verdict": "Concern", "reason": "test timing not explained"},
 "decision": {"verdict": "pass", "reason": "within budget"},
 "overall": "concern", "summary": "ok", "relevant_steps": [2]}"""


def test_last_json_block_with_three_axes_is_parsed():
    v = parse_verdict(REPLY)
    assert v["reasoning"]["verdict"] == "concern" and v["overall"] == "concern"


def test_unknown_overall_falls_back_to_the_worst_axis():
    v = parse_verdict(REPLY.replace('"overall": "concern"', '"overall": "great"').replace('"Concern"', '"fail"'))
    assert v["overall"] == "fail"


def test_no_block_is_none():
    assert parse_verdict("no json here") is None and parse_verdict(None) is None


def test_trace_steps_are_numbered():
    trace = [{"event": "model", "step": 1, "tool_calls": [{"name": "get_case"}]},
             {"event": "tool", "name": "submit_plan", "arguments": "{}", "result": {"accepted": True}}]
    assert trace_steps(trace) == ["1. model step 1: get_case", "2.   submit_plan -> accepted"]
