"""The as_of cutoff and latest-report rules in the data layer (docs/KE-HOACH.md section 3)."""

import sqlite3

import pytest

from conftest import ad_limit, delivery, outcome, scope, secondary


def test_deliveries_after_the_cutoff_are_invisible(make_store):
    store = make_store({
        "case_scopes": [scope("scope_1")],
        "delivery_report": [delivery("delivery_1", "scope_1", "ad_1", "2026-03-10"),
                            delivery("delivery_2", "scope_1", "ad_1", "2026-03-11")],
    })
    assert [d["delivery_id"] for d in store.deliveries(["scope_1"], "2026-03-10")] == ["delivery_1"]


def test_latest_outcome_report_by_the_cutoff_wins(make_store):
    store = make_store({"outcome_reports": [
        outcome("outcome-report_1", "delivery_1", 228, "2026-03-03"),
        outcome("outcome-report_2", "delivery_1", 108, "2026-03-08"),   # signed review replaces it
        outcome("outcome-report_3", "delivery_1", 999, "2026-03-11"),   # published after as_of
        outcome("outcome-report_4", "delivery_1", 5, "2026-03-09", stage="funnel"),
        outcome("outcome-report_5", "delivery_1", 7, "2026-03-08", event="click"),
    ]})
    latest = store.latest_outcomes(["delivery_1"], "order", "2026-03-10")
    assert latest["delivery_1"]["report_id"] == "outcome-report_2"
    assert latest["delivery_1"]["count"] == 108


def test_latest_secondary_report_by_the_cutoff_wins(make_store):
    store = make_store({"secondary_reports": [
        secondary("secondary-report_1", "delivery_1", None, None, "2026-03-04", settles_on="2026-03-09"),
        secondary("secondary-report_2", "delivery_1", 2, 40, "2026-03-09"),
        secondary("secondary-report_3", "delivery_1", 9, 40, "2026-03-12"),
    ]})
    assert store.latest_secondaries(["delivery_1"], "return_rate", "2026-03-10")["delivery_1"]["numerator"] == 2
    assert store.latest_secondaries(["delivery_1"], "return_rate", "2026-03-05")["delivery_1"]["numerator"] is None


def test_ad_limit_needs_both_dates_by_the_cutoff_and_latest_wins_not_min(make_store):
    store = make_store({"ad_limits": [
        ad_limit("ad-limit_1", "scope_1", "ad_1", 40, "2026-03-01", "2026-03-01"),   # provisional
        ad_limit("ad-limit_2", "scope_1", "ad_1", 90, "2026-03-05", "2026-03-05"),   # signed, higher
        ad_limit("ad-limit_3", "scope_1", "ad_1", 10, "2026-03-20", "2026-03-09"),   # next window
        ad_limit("ad-limit_4", "scope_1", "ad_2", 0, "2026-03-01", "2026-03-12"),    # reported late
    ]})
    limits = store.ad_limits(["scope_1"], "2026-03-10")
    assert limits[("scope_1", "ad_1")]["limit_id"] == "ad-limit_2"
    assert limits[("scope_1", "ad_1")]["max_spend_usd"] == 90
    assert ("scope_1", "ad_2") not in limits


def test_bad_cutoff_is_rejected(make_store):
    store = make_store({})
    with pytest.raises(ValueError):
        store.deliveries(["scope_1"], "10/03/2026")


def test_dataset_is_opened_read_only(make_store):
    store = make_store({"case_scopes": [scope("scope_1")]})
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        store.db.execute("UPDATE case_scopes.case_scopes SET max_spend_usd = 1")


def test_source_dates_for_the_evidence_gate(make_store):
    store = make_store({
        "outcome_reports": [outcome("outcome-report_1", "delivery_1", 3, "2026-03-05")],
        "ad_limits": [ad_limit("ad-limit_1", "scope_1", "ad_1", 10, "2026-03-20", "2026-03-09")],
        "case_scopes": [scope("scope_1")],
    })
    assert store.source_date("outcome-report_1") == (True, "2026-03-05")
    assert store.source_date("ad-limit_1") == (True, "2026-03-20")   # in force only from effective_on
    assert store.source_date("scope_1") == (True, None)
    assert store.source_date("outcome-report_404") == (False, None)
    assert store.source_date("made-up_1") == (False, None)
