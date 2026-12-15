"""Text rules and test pricing, checked on scored cases whose answers the rule survey worked out by hand.

The 37 samples use no scored question template, so these cases are the only check of these rules.
Each test hands the allocator the rule an agent should extract (with a placeholder quote).
"""

from datetime import date

import pytest
from pydantic import ValidationError

from data.store import DataStore
from engine.allocate import CaseRules, allocate_case, verify_rules
from engine.pricing import ABTestSpec, price_test

Q = "quoted sentence"


@pytest.fixture(scope="module")
def store():
    return DataStore()


def run(store, case_id, extracted):
    request = store.requests()[case_id]
    rules = CaseRules.from_request(request, extracted)
    result = allocate_case(store, request, rules)
    assert verify_rules(result, rules) == []
    return {a["ad_variant_id"]: a["allocation_usd"] for a in result.allocations}, result


def test_shared_cap_uses_latest_value_in_force(store):
    caps = [{"ad_ids": ["ad_135", "ad_136"], "max_spend_usd": 133, "effective_on": "2026-09-29", "quote": Q},
            {"ad_ids": ["ad_135", "ad_136"], "max_spend_usd": 110, "effective_on": "2026-10-05", "quote": Q}]
    funded, result = run(store, "case_82", {"shared_caps": caps})
    assert funded == {"ad_135": 72, "ad_136": 38} and result.unallocated_budget_usd == 15


def test_shared_cap_dated_after_cutoff_is_ignored(store):
    caps = [{"ad_ids": ["ad_135", "ad_136"], "max_spend_usd": 10, "effective_on": "2026-10-07", "quote": Q}]
    funded, _ = run(store, "case_82", {"shared_caps": caps})
    assert funded == {"ad_135": 72, "ad_136": 53}      # the baseline


def test_indivisible_block_books_one_whole_block_by_projection(store):
    blocks = {"max_blocks": 1, "quote": Q, "blocks": [
        {"ad_id": "ad_41", "scope_id": "scope_336", "amount_usd": 150, "quote": Q, "source": "ad_limits.reason"},
        {"ad_id": "ad_42", "scope_id": "scope_336", "amount_usd": 71, "quote": Q, "source": "ad_limits.reason"}]}
    funded, result = run(store, "case_54", {"indivisible_blocks": blocks})
    assert funded == {"ad_41": 150} and result.unallocated_budget_usd == 10
    projections = {m.ad_id: m.projection for m in result.metrics if m.projection}
    assert projections["ad_41"]["primary"] == {"name": "max_confirmed_outcomes", "value": 11, "unit": "count",
                                               "status": "projected"}


def test_full_budget_alternatives_with_negative_net_value_book_nothing(store):
    blocks = {"max_blocks": 1, "quote": Q, "blocks": [
        {"ad_id": a, "scope_id": "scope_564", "amount_usd": 135, "quote": Q} for a in ("ad_101", "ad_102")]}
    values = [{"ad_id": "ad_101", "outcome_value_usd": 5.85, "quote": Q},      # before the request's 0.6 incentive
              {"ad_id": "ad_102", "outcome_value_usd": 7.10, "quote": Q}]
    funded, result = run(store, "case_470", {"indivisible_blocks": blocks, "ad_values": values})
    assert funded == {} and result.unallocated_budget_usd == 135
    values = {m.ad_id: m.projection["primary"]["value"] for m in result.metrics if m.projection}
    assert values == {"ad_101": -35.25, "ad_102": -44.0}


@pytest.mark.parametrize("case_id,value_09,winner", [("case_36", 22, "ad_09"), ("case_532", 18, "ad_11")])
def test_per_ad_contribution_from_the_question(store, case_id, value_09, winner):
    values = [{"ad_id": "ad_09", "outcome_value_usd": value_09, "incentive_cost_usd": 0, "quote": Q},
              {"ad_id": "ad_11", "outcome_value_usd": 25, "incentive_cost_usd": 0, "quote": Q}]
    funded, _ = run(store, case_id, {"ad_values": values})
    assert list(funded) == [winner]


def test_ignored_operational_export_uses_the_previous_signed_report(store):
    funded, _ = run(store, "case_323", {})
    assert list(funded) == ["ad_01"]                    # latest row is the dashboard export (27)
    ignored = [{"report_id": "outcome-report_5211", "reason": "operational export", "quote": Q,
                "source": "measurement_definition"}]
    funded, result = run(store, "case_323", {"ignored_reports": ignored})
    assert list(funded) == ["ad_05"]
    assert {m.ad_id: m.qualifying_outcomes for m in result.metrics}["ad_01"] == 13


def test_exclusion_and_min_outcomes(store):
    funded, _ = run(store, "case_43", {"min_confirmed_outcomes": {"count": 9, "quote": Q}})
    assert funded == {"ad_41": 160}
    funded, result = run(store, "case_43", {"exclusions": [{"ad_id": "ad_41", "reason": "CTA fails review", "quote": Q}]})
    assert "ad_41" not in funded
    assert any("excluded by review" in d.reason for d in result.decisions if d.ad_id == "ad_41")
    _, result = run(store, "case_43", {"min_confirmed_outcomes": {"count": 10 ** 6, "quote": Q}})
    assert result.allocations == []


def test_request_fields_cannot_be_overridden(store):
    request = store.requests()["case_43"]
    rules = CaseRules.from_request(request, {"budget_usd": 10 ** 6, "objective": "net_value"})
    assert rules.budget_usd == request.budget_usd and rules.objective == request.objective
    with pytest.raises(ValidationError):
        CaseRules.from_request(request, {"made_up_rule": 1})


@pytest.mark.parametrize("arm,fee,available,cost,fits", [(25, 0, 60, 50, True), (25, 0, 30, 50, False),
                                                       (24, 6, 54, 54, True), (24, 0, 27, 48, False)])
def test_price_test_budget(arm, fee, available, cost, fits):
    out = price_test(ABTestSpec(arm_cost_usd=arm, one_time_fees_usd=fee, quotes=[Q]), available)
    assert (out["estimated_cost_usd"], out["available_for_test_usd"], out["fits_budget"]) == (cost, available, fits)
    assert "fits_deadline" not in out


@pytest.mark.parametrize("start,deadline,fits", [("2026-12-10", "2026-12-13", True), ("2026-12-11", "2026-12-13", False)])
def test_price_test_deadline_day_zero(start, deadline, fits):
    # case_138: 19 per arm at 21 per arm per day -> 1 delivery day, then 2 review days
    spec = ABTestSpec(arm_cost_usd=23, sample_per_arm=19, daily_rate_per_arm=21, review_days=2,
                      start_date=start, result_deadline=deadline, quotes=[Q])
    out = price_test(spec, 46)
    assert out["delivery_days"] == 1 and out["fits_deadline"] is fits
    assert out["result_date"] == (date.fromisoformat(start).replace(day=date.fromisoformat(start).day + 3)).isoformat()


def test_price_test_deadline_needs_timing_terms():
    with pytest.raises(ValidationError):
        ABTestSpec(arm_cost_usd=23, result_deadline="2026-12-13", quotes=[Q])


# ---------------------------------------------------------------------------- fixed bookings, worst case
def _booking(sea, bos, per_market):
    def opt(name, quote, lines):
        return {"name": name, "quote": quote, "lines": lines}
    rule = {"quote": "Buy each option at most once.", "overlapping": [["bundle", "seattle"], ["bundle", "boston"]],
            "options": [
                opt("seattle", "Seattle video: spend $60 on ad_13 in Seattle for 12 qualifying orders from 20 installs "
                    "with 3 expected uninstalls.", [dict(ad_id="ad_13", scope_id=sea, amount_usd=60, outcomes=12,
                                                       secondary_events=3, secondary_denominator=20)]),
                opt("boston", "Boston text: spend $60 on ad_12 in Boston for 8 qualifying orders from 20 installs with "
                    "1 expected uninstall.", [dict(ad_id="ad_12", scope_id=bos, amount_usd=60, outcomes=8,
                                                  secondary_events=1, secondary_denominator=20)]),
                opt("bundle", "Two-market bundle: spend $42 on Seattle ad_13 for 10 qualifying orders and $58 on Boston "
                    "ad_12 for 7.", [dict(ad_id="ad_13", scope_id=sea, amount_usd=42, outcomes=10, secondary_events=1,
                                          secondary_denominator=12),
                                     dict(ad_id="ad_12", scope_id=bos, amount_usd=58, outcomes=7, secondary_events=1,
                                          secondary_denominator=18)])]}
    if per_market:
        rule.update(per_market_limit_pct=12, per_market_quote="There is also a 12% uninstall cap in every funded market.")
    return {"booking_options": rule}


WORST = "Require the Spanish variant’s worst-case rate to be at or below the 2% limit before spending today."


@pytest.mark.parametrize("case_id,extracted,funded_expected,left", [
    ("case_293", _booking("scope_291", "scope_292", False), {"ad_13": 60, "ad_12": 60}, 0),
    ("case_442", _booking("scope_293", "scope_294", True), {"ad_13": 42, "ad_12": 58}, 20),
    ("case_642", {"worst_case_secondary": [{"ad_id": "ad_191", "observed_events": 0, "unresolved": 2,
                                            "denominator": 100, "quote": WORST}]}, {"ad_191": 140}, 0),
    ("case_643", {"worst_case_secondary": [{"ad_id": "ad_191", "observed_events": 1, "unresolved": 2,
                                            "denominator": 100, "quote": WORST}]}, {"ad_107": 140}, 0),
])
def test_bookings_and_worst_case_pass_the_tool_and_the_gate(store, case_id, extracted, funded_expected, left):
    import json as _json
    from agent import gate
    from agent.retrieval import CaseContext
    from agent.tools import baseline_row, call_tool
    ctx = CaseContext(store, store.requests()[case_id])
    out = call_tool(ctx, "allocate", {"case_rules": extracted})
    assert "error" not in out, out
    funded = {a["ad_variant_id"]: a["allocation_usd"] for a in out["allocations"]}
    assert funded == funded_expected and out["unallocated_budget_usd"] == left
    row = baseline_row(ctx)        # cites the reports of the pairs funded by the latest allocation
    plan = {"creative_recommendations": [], "comparisons": [], "rationale": "x",
            "evidence_refs": _json.loads(row["evidence_refs_json"])}
    assert gate.check_plan(ctx, plan) == []


def test_worst_case_entry_is_reported_but_secondary_stays_pending(store):
    _, result = run(store, "case_642", {"worst_case_secondary": [
        {"ad_id": "ad_191", "observed_events": 0, "unresolved": 2, "denominator": 100, "quote": WORST}]})
    entry = next(m.to_json() for m in result.metrics if m.ad_id == "ad_191")
    assert entry["secondary"]["status"] == "pending" and entry["secondary"]["value"] is None
    assert entry["worst_case"] == {"value": 2.0, "best_case_value": 0.0, "unit": "percent", "meets_limit": True,
                                   "method": "(0 + 2) / 100 with every unresolved item counted against"}


def test_booking_amounts_outside_the_options_are_caught(store):
    from engine.allocate import AllocationResult
    request = store.requests()["case_293"]
    rules = CaseRules.from_request(request, _booking("scope_291", "scope_292", False))
    result = allocate_case(store, request, rules)
    bad = AllocationResult([{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_291"}, "allocation_usd": 62}],
                           58, [], result.metrics)
    assert any("not one allowed combination" in e for e in verify_rules(bad, rules))
