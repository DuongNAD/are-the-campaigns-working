"""Every pair shown in decision_metrics_json gets its outcome and secondary reports cited, funded or not."""

from __future__ import annotations

import json

from agent import gate
from agent.retrieval import CaseContext
from agent.tools import call_tool
from data.store import DataStore


def test_unfunded_pairs_in_decision_metrics_are_cited():
    store = DataStore()
    request = store.requests(sample=True)["case_02"]
    ctx = CaseContext(store, request)
    call_tool(ctx, "allocate", {"case_rules": {}})
    plan = {"creative_recommendations": [], "comparisons": [], "rationale": "x",
            "evidence_refs": [{"source_id": request.case_id, "detail": "budget"}]}
    row = gate.to_row(ctx, plan)
    cited = [r["source_id"] for r in json.loads(row["evidence_refs_json"])]
    needed = {i for m in ctx.last_allocation.metrics for i in m.outcome_report_ids + m.secondary_report_ids}
    assert needed and needed <= set(cited)
    assert len(cited) == len(set(cited)) and cited[0] == request.case_id   # the agent's own refs come first
    # nothing is added twice when the plan already cites a report
    again = gate.complete_metric_evidence(ctx, json.loads(row["evidence_refs_json"]))
    assert len(again) == len(cited)
