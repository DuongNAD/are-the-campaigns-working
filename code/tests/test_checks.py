"""Mutation tests: break a valid answer in one way and the checks must say so.

Valid answers come from the deterministic engine on the real sample cases (read-only).
Mutations follow docs/KE-HOACH.md section 5: funding an ineligible scope, a $1 money gap,
a number for a pending report, plus schema and consistency breaks.
"""

import copy
import json

import pytest

from checks.decision_metrics import check_allocations, check_decision_metrics, compare_with_engine
from data.store import DataStore
from engine.allocate import baseline_plan
from evaluation.sample_regression import load_samples


@pytest.fixture(scope="module")
def store():
    return DataStore()


def context(store, request):
    scopes = store.scopes(request.case_id)
    eligible = {s["scope_id"]: s["max_spend_usd"] for s in scopes if s["eligible"] == 1}
    ineligible = [s["scope_id"] for s in scopes if s["eligible"] == 0]
    limits = {k: v["max_spend_usd"] for k, v in store.ad_limits(list(eligible), request.as_of).items()}
    pairs = {(d["scope_id"], d["ad_id"]) for d in store.deliveries(list(eligible), request.as_of)}
    return eligible, ineligible, limits, pairs


def run_checks(store, request, allocations, unallocated, metrics):
    eligible, _, limits, pairs = context(store, request)
    return (check_decision_metrics(metrics, objective=request.objective, secondary_metric=request.secondary_metric,
                                   operator=request.secondary_operator, limit=request.secondary_limit_pct,
                                   expected_pairs=pairs)
            + check_allocations(allocations, unallocated, budget_usd=request.budget_usd, metrics=metrics,
                                eligible_scopes=eligible, ad_limits=limits))


@pytest.fixture(scope="module")
def case02(store):
    request = store.requests(sample=True)["case_02"]
    result = baseline_plan(store, request)
    return request, result.allocations, result.unallocated_budget_usd, [m.to_json() for m in result.metrics]


def test_engine_answers_pass_for_every_sample_and_scored_case(store):
    for sample in (True, False):
        for request in store.requests(sample=sample).values():
            result = baseline_plan(store, request)
            metrics = [m.to_json() for m in result.metrics]
            assert run_checks(store, request, result.allocations, result.unallocated_budget_usd, metrics) == [], request.case_id


def test_worked_sample_answers_pass_the_checks(store):
    requests = store.requests(sample=True)
    for case_id, row in load_samples().items():
        request = requests[case_id]
        metrics = json.loads(row["decision_metrics_json"])
        errors = run_checks(store, request, json.loads(row["allocations_json"]),
                            json.loads(row["unallocated_budget_usd"]), metrics)
        errors += compare_with_engine(metrics, [m.to_json() for m in baseline_plan(store, request).metrics])
        assert errors == [], case_id


def test_funding_an_ineligible_scope_is_caught(store, case02):
    request, allocations, unallocated, metrics = case02
    _, ineligible, _, _ = context(store, request)
    bad = copy.deepcopy(allocations) + [{"ad_variant_id": "ad_01", "scope": {"scope_id": ineligible[0]},
                                         "allocation_usd": unallocated}]
    errors = run_checks(store, request, bad, 0, metrics)
    assert any("not eligible" in e for e in errors)


def test_one_dollar_gap_is_caught(store, case02):
    request, allocations, unallocated, metrics = case02
    errors = run_checks(store, request, allocations, unallocated + 1, metrics)
    assert any("but the budget is" in e for e in errors)


def test_number_for_a_pending_report_is_caught(store, case02):
    request, allocations, unallocated, metrics = case02
    bad = copy.deepcopy(metrics)
    pending = next(m for m in bad if m["secondary"]["status"] == "pending")
    pending["secondary"]["value"] = 4.0
    errors = run_checks(store, request, allocations, unallocated, bad)
    assert any("must be null when status is pending" in e for e in errors)


def test_meets_limit_that_contradicts_the_value_is_caught(store, case02):
    request, allocations, unallocated, metrics = case02
    bad = copy.deepcopy(metrics)
    failing = next(m for m in bad if m["secondary"]["meets_limit"] is False)
    failing["secondary"]["meets_limit"] = True
    assert any("meets_limit is True" in e for e in run_checks(store, request, allocations, unallocated, bad))


def test_dropping_a_pair_or_adding_an_ineligible_one_is_caught(store, case02):
    request, allocations, unallocated, metrics = case02
    _, ineligible, _, _ = context(store, request)
    funded_pairs = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in allocations}
    victim = next(m for m in metrics if (m["scope"]["scope_id"], m["ad_variant_id"]) not in funded_pairs)
    dropped = [m for m in metrics if m is not victim]
    errors = run_checks(store, request, allocations, unallocated, dropped)
    assert any("is missing" in e and victim["ad_variant_id"] in e for e in errors), errors
    extra = copy.deepcopy(metrics) + [dict(copy.deepcopy(metrics[0]), scope={"scope_id": ineligible[0]})]
    assert any("not an eligible scope" in e for e in run_checks(store, request, allocations, unallocated, extra))


def test_funding_a_pair_whose_secondary_fails_is_caught(store, case02):
    request, allocations, unallocated, metrics = case02
    failing = next(m for m in metrics if m["secondary"]["meets_limit"] is False)
    bad = [{"ad_variant_id": failing["ad_variant_id"], "scope": failing["scope"], "allocation_usd": unallocated}]
    errors = run_checks(store, request, allocations + bad, 0, metrics)
    assert any("is funded but its secondary metric" in e for e in errors)


def test_exceeding_a_scope_cap_is_caught(store, case02):
    request, allocations, unallocated, metrics = case02
    bad = copy.deepcopy(allocations)
    bad[0]["allocation_usd"] += unallocated
    assert any("above its cap" in e for e in run_checks(store, request, bad, 0, metrics))


@pytest.mark.parametrize("mutate, message", [
    (lambda m: m["primary"].__setitem__("value", True), "not a boolean"),
    (lambda m: m["primary"].__setitem__("status", "settled"), "primary.status"),
    (lambda m: m["primary"].__setitem__("unit", "count"), "must be 'USD'"),
    (lambda m: m["primary"].__setitem__("value", m["primary"]["value"] + 1), "does not match spend_usd"),
    (lambda m: m["secondary"].__setitem__("unit", "ratio"), "secondary.unit"),
    (lambda m: m["secondary"].__setitem__("limit", 99), "the request says"),
    (lambda m: m["secondary"].__setitem__("value", 140.0), "between 0 and 100"),
    (lambda m: m.__setitem__("note", "extra"), "Extra inputs"),
    (lambda m: m.pop("secondary"), "secondary: Field required"),
])
def test_schema_breaks_are_caught(store, case02, mutate, message):
    request, allocations, unallocated, metrics = case02
    bad = copy.deepcopy(metrics)
    confirmed = next(m for m in bad if m["secondary"]["status"] == "confirmed")
    mutate(confirmed)
    errors = run_checks(store, request, allocations, unallocated, bad)
    assert any(message in e for e in errors), errors


def test_not_a_json_array_is_caught():
    kwargs = dict(objective="cost_per_outcome", secondary_metric="x", operator="<=", limit=10)
    assert "not valid JSON" in check_decision_metrics("[{", **kwargs)[0]
    assert "must be a JSON array" in check_decision_metrics('{"a": 1}', **kwargs)[0]


def test_values_that_differ_from_the_records_are_reported(store, case02):
    request, _, _, metrics = case02
    bad = copy.deepcopy(metrics)
    bad[0]["qualifying_outcomes"] += 3
    bad[0]["primary"]["value"] = 1.11
    errors = compare_with_engine(bad, metrics)
    assert any("qualifying_outcomes" in e for e in errors) and any("primary.value" in e for e in errors)
