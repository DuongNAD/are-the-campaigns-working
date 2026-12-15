"""The submit gate: evidence IDs, comparisons, pricing fields, and the fallback row."""

import copy
import json

import pytest

from agent import gate
from agent.retrieval import CaseContext
from agent.tools import baseline_row, call_tool
from data.store import DataStore


@pytest.fixture(scope="module")
def store():
    return DataStore()


@pytest.fixture
def ctx01(store):
    ctx = CaseContext(store, store.requests(sample=True)["case_01"])   # as_of 2026-06-05
    call_tool(ctx, "allocate", {"case_rules": {}})
    return ctx


def later_report(store, as_of):
    row = store.db.execute("SELECT report_id FROM outcome_reports.outcome_reports WHERE reported_on > ? "
                           "ORDER BY report_id LIMIT 1", (as_of,)).fetchone()
    return row[0]


def test_evidence_ids_must_exist_belong_and_predate_the_cutoff(store, ctx01):
    assert gate.check_evidence_id(ctx01, "outcome-report_02", "x") == []
    assert gate.check_evidence_id(ctx01, "case_01", "x") == []
    assert "another case" in gate.check_evidence_id(ctx01, "case_02", "x")[0]
    assert "does not exist" in gate.check_evidence_id(ctx01, "outcome-report_999999", "x")[0]
    assert "not a dataset ID" in gate.check_evidence_id(ctx01, "report 2", "x")[0]
    assert "after the cutoff" in gate.check_evidence_id(ctx01, later_report(store, "2026-06-05"), "x")[0]


def good_plan(ctx):
    row = baseline_row(ctx)
    return {"creative_recommendations": [], "comparisons": [],
            "evidence_refs": json.loads(row["evidence_refs_json"]), "rationale": row["rationale"]}


def test_fallback_row_passes_the_gate_for_every_case(store):
    for sample in (True, False):
        for request in store.requests(sample=sample).values():
            ctx = CaseContext(store, request)
            row = baseline_row(ctx)
            plan = {"creative_recommendations": [], "comparisons": [],
                    "evidence_refs": json.loads(row["evidence_refs_json"]), "rationale": row["rationale"]}
            assert gate.check_plan(ctx, plan) == [], request.case_id


def test_missing_evidence_for_a_funded_pair_is_reported(ctx01):
    plan = good_plan(ctx01)
    plan["evidence_refs"] = [r for r in plan["evidence_refs"] if r["source_id"] != "outcome-report_04"]
    assert any("add outcome-report_04" in e for e in gate.check_plan(ctx01, plan))


def test_analyzed_comparison_must_use_recorded_ids(ctx01):
    plan = good_plan(ctx01)
    plan["comparisons"] = [{"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["arm_01", "arm_99"],
                            "varied": ["attachment"], "held_fixed": ["copy"], "finding": "Video was cheaper."}]
    assert any("recorded arm IDs" in e for e in gate.check_plan(ctx01, plan))
    plan["comparisons"][0].update(arms=["arm_01", "arm_02"], comparison_id="ab-test_999999")
    assert any("not a recorded comparison" in e for e in gate.check_plan(ctx01, plan))
    plan["comparisons"][0]["comparison_id"] = "ab-test_01"
    errors = gate.check_plan(ctx01, plan)
    assert len(errors) == 1 and "arm records ['ab-test_01']" in errors[0]   # the baseline already cites the arm reports
    plan["evidence_refs"] += [{"source_id": i, "detail": "arm record"}
                              for i in ("ab-test_01", "outcome-report_02", "secondary-report_01")]
    assert gate.check_plan(ctx01, plan) == []


def test_creative_source_fixes_the_ad(ctx01):
    plan = good_plan(ctx01)
    plan["evidence_refs"].append({"source_id": "video-segment_02", "detail": "Phone shot at 00:03-00:04."})
    plan["creative_recommendations"] = [{"ad_variant_id": None, "element": "video opening",
                                         "proposed_change": "Open with the phone shot.", "source_id": "video-segment_02"}]
    assert any("ad_variant_id must be 'ad_13'" in e for e in gate.check_plan(ctx01, plan))


def test_plan_sent_as_json_string_is_read(ctx01):
    plan = good_plan(ctx01)
    assert call_tool(ctx01, "submit_plan", {"plan": json.dumps(plan)})["accepted"] is True


def test_proposed_comparison_rules_and_pricing_from_price_test(ctx01):
    plan = good_plan(ctx01)
    proposal = {"status": "proposed", "comparison_id": None, "arms": ["current opening", "phone shot first"],
                "varied": ["opening scene"], "held_fixed": ["audience", "copy"],
                "decision_rule": "Switch if cost per order falls and uninstalls stay at or below 10%."}
    plan["comparisons"] = [dict(proposal, comparison_id="ab-test_01")]
    assert any("comparison_id null" in e for e in gate.check_plan(ctx01, plan))
    plan["comparisons"] = [dict(proposal, estimated_cost_usd=50, available_for_test_usd=15, fits_budget=False)]
    assert any("price_test" in e for e in gate.check_plan(ctx01, plan))
    priced = call_tool(ctx01, "price_test", {"test_spec": {"arm_cost_usd": 25, "quotes": [ctx01.request.question.split(".")[0]]}})
    plan["comparisons"] = [dict(proposal, **{k: priced[k] for k in ("estimated_cost_usd", "available_for_test_usd",
                                                                      "fits_budget")})]
    assert gate.check_plan(ctx01, plan) == []
    wrong = copy.deepcopy(plan)
    wrong["comparisons"][0]["fits_budget"] = True
    assert any("fits_budget" in e for e in gate.check_plan(ctx01, wrong))


def test_creative_recommendation_checks(ctx01):
    plan = good_plan(ctx01)
    plan["creative_recommendations"] = [{"ad_variant_id": "ad_13", "element": "video opening",
                                         "proposed_change": "Open with the phone shot.", "reference": "00:03-00:04",
                                         "source_id": "video-segment_02"}]
    assert any("must also be listed in evidence_refs" in e for e in gate.check_plan(ctx01, plan))
    plan["evidence_refs"].append({"source_id": "video-segment_02", "detail": "Phone shot at 00:03-00:04."})
    assert gate.check_plan(ctx01, plan) == []
    plan["creative_recommendations"][0]["ad_variant_id"] = "ad_999999"
    assert any("not a known ad" in e for e in gate.check_plan(ctx01, plan))


def test_submit_without_allocate_is_refused(store):
    ctx = CaseContext(store, store.requests(sample=True)["case_01"])
    out = call_tool(ctx, "submit_plan", {"plan": {"rationale": "x"}})
    assert out["accepted"] is False and "call allocate" in out["errors"][0]


def test_rule_quotes_must_be_in_the_case_text(store):
    ctx = CaseContext(store, store.requests(sample=True)["case_04"])
    out = call_tool(ctx, "allocate", {"case_rules": {"ad_values": [
        {"ad_id": "ad_16", "outcome_value_usd": 42, "quote": "outcome_value_usd: 42.0"}]}})
    assert "is not in the question" in out["details"][0] and ctx.last_allocation is None
    out = call_tool(ctx, "allocate", {"case_rules": {"exclusions": [
        {"ad_id": "ad_16", "scope_id": "scope_69", "reason": "not a pickup ad", "quote": "choose the pickup ad"}]}})
    assert "states no placement or creative condition" in out["details"][0]
    out = call_tool(ctx, "price_test", {"test_spec": {"arm_cost_usd": 25, "quotes": ["made-up sentence"]}})
    assert "error" in out


def test_quote_matching_ignores_case_curly_quotes_and_ellipses(store):
    from agent.retrieval import quote_found
    ctx = CaseContext(store, store.requests(sample=True)["case_04"])
    q = ctx.request.question
    assert quote_found(ctx, q.upper().replace("'", "’"))
    assert quote_found(ctx, q.split(".")[0] + " … " + q.split(".")[2])
    assert not quote_found(ctx, q.split(".")[0] + " and something else")
