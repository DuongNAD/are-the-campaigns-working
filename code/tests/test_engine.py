"""Metrics and allocation rules the worked samples do not exercise (docs/KE-HOACH.md 3 and 7)."""

from conftest import ad_limit, delivery, outcome, request_row, scope, secondary

from data.store import Request
from engine.allocate import CaseRules, allocate, baseline_plan
from engine.metrics import pair_metrics, round2


def plan(store, **request):
    req = Request.from_row(request_row(**request))
    return baseline_plan(store, req)


def by_pair(result):
    return {(m.scope_id, m.ad_id): m for m in result.metrics}


def funded(result):
    return {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in result.allocations}


def test_several_deliveries_pool_after_taking_each_ones_latest_report(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1")],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1", spend=30),
                            delivery("delivery_2", "scope_1", "ad_1", "2026-03-04", spend=20.5)],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 9, "2026-03-03"),
                            outcome("outcome-report_2", "delivery_1", 6, "2026-03-06"),  # replaces 9
                            outcome("outcome-report_3", "delivery_2", 4, "2026-03-07")],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 1, 20),
                              secondary("secondary-report_2", "delivery_2", 1, 10)],
    })
    m = by_pair(plan(store))[("scope_1", "ad_1")]
    assert m.delivery_ids == ["delivery_1", "delivery_2"]
    assert (m.spend_usd, m.qualifying_outcomes) == (50.5, 10)
    assert m.primary_value == 5.05 and m.primary_status == "confirmed"
    assert (m.numerator, m.denominator, m.secondary_value) == (2, 30, 6.67)
    assert m.outcome_report_ids == ["outcome-report_2", "outcome-report_3"]


def test_pending_reports_give_null_values_and_are_not_funded(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1")],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1"), delivery("delivery_2", "scope_1", "ad_2")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", None, settles_on="2026-03-12"),
                            outcome("outcome-report_2", "delivery_2", 10)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 0, 10),
                              secondary("secondary-report_2", "delivery_2", None, None, settles_on="2026-03-11")],
    })
    result = plan(store)
    m1, m2 = by_pair(result)[("scope_1", "ad_1")], by_pair(result)[("scope_1", "ad_2")]
    assert (m1.primary_value, m1.primary_status, m1.qualifying_outcomes) == (None, "pending", None)
    assert m1.pending_settles_on == ["2026-03-12"]
    assert (m2.secondary_value, m2.secondary_status, m2.meets_limit) == (None, "pending", None)
    assert result.allocations == [] and result.unallocated_budget_usd == 100


def test_zero_outcomes_and_zero_denominator_are_unavailable_not_zero(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1")],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 0)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 0, 0)],
    })
    m = by_pair(plan(store))[("scope_1", "ad_1")]
    assert (m.qualifying_outcomes, m.primary_value, m.primary_status) == (0, None, "unavailable")
    assert (m.secondary_value, m.secondary_status, m.meets_limit) == (None, "unavailable", None)


def test_missing_report_is_unavailable(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1")],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 5, "2026-03-11")],  # after as_of
    })
    m = by_pair(plan(store))[("scope_1", "ad_1")]
    assert m.primary_status == "unavailable" and m.secondary_status == "unavailable"


def test_ineligible_scope_never_listed_cap_zero_listed_not_funded(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1", cap=0), scope("scope_2", eligible=0), scope("scope_3", cap=60)],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1"), delivery("delivery_2", "scope_2", "ad_1"),
                            delivery("delivery_3", "scope_3", "ad_2")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 50), outcome("outcome-report_2", "delivery_2", 99),
                            outcome("outcome-report_3", "delivery_3", 5)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 0, 10),
                              secondary("secondary-report_2", "delivery_2", 0, 10),
                              secondary("secondary-report_3", "delivery_3", 0, 10)],
    })
    result = plan(store)
    assert set(by_pair(result)) == {("scope_1", "ad_1"), ("scope_3", "ad_2")}
    assert funded(result) == {("scope_3", "ad_2"): 60}
    reasons = {(d.scope_id, d.ad_id): d.reason for d in result.decisions}
    assert "scope cap left is 0" in reasons[("scope_1", "ad_1")]
    assert result.unallocated_budget_usd == 40


def test_scope_cap_is_shared_and_ad_limit_binds(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1", cap=70)],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1"), delivery("delivery_2", "scope_1", "ad_2")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 25), outcome("outcome-report_2", "delivery_2", 10)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 1, 20),
                              secondary("secondary-report_2", "delivery_2", 1, 20)],
        "ad_limits": [ad_limit("ad-limit_1", "scope_1", "ad_1", 45)],
    })
    result = plan(store)
    assert funded(result) == {("scope_1", "ad_1"): 45, ("scope_1", "ad_2"): 25}
    assert result.unallocated_budget_usd == 30
    assert sum(funded(result).values()) + result.unallocated_budget_usd == 100


def test_null_scope_cap_is_bounded_by_budget_and_ad_limit_only(make_store):
    # Participant's decision (2026-12-12): a NULL scope cap means no scope cap.
    store = make_store({
        "case_scopes": [scope("scope_1", cap=None), scope("scope_2", cap=None)],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1"), delivery("delivery_2", "scope_2", "ad_2")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 25), outcome("outcome-report_2", "delivery_2", 10)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 1, 20),
                              secondary("secondary-report_2", "delivery_2", 1, 20)],
        "ad_limits": [ad_limit("ad-limit_1", "scope_1", "ad_1", 62)],
    })
    result = plan(store)
    assert funded(result) == {("scope_1", "ad_1"): 62, ("scope_2", "ad_2"): 38}
    assert result.unallocated_budget_usd == 0
    reasons = {(d.scope_id, d.ad_id): d.reason for d in result.decisions}
    assert "ad limit ad-limit_1" in reasons[("scope_1", "ad_1")]
    assert "budget left" in reasons[("scope_2", "ad_2")]


def test_at_least_operator(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1"), scope("scope_2")],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1"), delivery("delivery_2", "scope_2", "ad_1")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 20), outcome("outcome-report_2", "delivery_2", 25)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 18, 20, metric="audited_rate"),
                              secondary("secondary-report_2", "delivery_2", 17, 20, metric="audited_rate")],
    })
    result = plan(store, secondary_metric="audited_rate", secondary_operator=">=", secondary_limit_pct="88")
    m = by_pair(result)
    assert (m[("scope_1", "ad_1")].meets_limit, m[("scope_2", "ad_1")].meets_limit) == (True, False)
    assert funded(result) == {("scope_1", "ad_1"): 100}


def test_net_value_ranks_by_value_per_dollar(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1", cap=60), scope("scope_2", cap=60)],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1", spend=100),
                            delivery("delivery_2", "scope_2", "ad_2", spend=20)],
        # ad_1: 10*30-100 = 200 net (2.0 per $); ad_2: 3*30-20 = 70 net (3.5 per $)
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 10), outcome("outcome-report_2", "delivery_2", 3)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 0, 10),
                              secondary("secondary-report_2", "delivery_2", 0, 10)],
    })
    result = plan(store, objective="net_value", outcome_value_usd="32", incentive_cost_usd="2")
    assert by_pair(result)[("scope_1", "ad_1")].primary_value == 200
    assert [d.ad_id for d in sorted((d for d in result.decisions if d.rank), key=lambda d: d.rank)] == ["ad_2", "ad_1"]
    assert funded(result) == {("scope_2", "ad_2"): 60, ("scope_1", "ad_1"): 40}


def test_rounding_matches_the_samples():
    assert round2(82 / 16) == 5.12       # exact half goes to the even digit, as in case_02
    assert round2(62 / 13) == 4.77


def test_allocate_is_repeatable_on_ties(make_store):
    store = make_store({
        "case_scopes": [scope("scope_2", cap=60), scope("scope_1", cap=60)],
        "delivery_report": [delivery("delivery_1", "scope_2", "ad_1"), delivery("delivery_2", "scope_1", "ad_1")],
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 10), outcome("outcome-report_2", "delivery_2", 10)],
        "secondary_reports": [secondary("secondary-report_1", "delivery_1", 0, 10),
                              secondary("secondary-report_2", "delivery_2", 0, 10)],
    })
    req = Request.from_row(request_row())
    metrics = pair_metrics(store, req)
    caps = {"scope_1": 60, "scope_2": 60}
    first = allocate(CaseRules.from_request(req), metrics, caps, {})
    second = allocate(CaseRules.from_request(req), list(reversed(metrics)), caps, {})
    assert first.allocations == second.allocations
    assert first.allocations[0]["scope"]["scope_id"] == "scope_1"
