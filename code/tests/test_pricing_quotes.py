"""Slot quotes priced as a total for both arms, and an approved pool smaller than the sample (case_459/433)."""

import pytest
from pydantic import ValidationError

from engine.pricing import ABTestSpec, price_test

STANDARD = "Standard costs $28 total, needs 24 assigned users per arm, has 30 available per arm in total"
ACCELERATED = "Accelerated costs $22 total, needs 16 per arm, can deliver 16 per arm per day"
COMMON = dict(review_days=2, start_date="2026-02-22", result_deadline="2026-02-25")


def test_standard_slot_fits_the_budget_but_settles_too_late():
    spec = ABTestSpec(total_cost_usd=28, sample_per_arm=24, available_per_arm=30, daily_rate_per_arm=12,
                      quotes=[STANDARD], **COMMON)
    out = price_test(spec, 30)                      # $140 budget, $110 to ad_24, $30 left
    assert out["estimated_cost_usd"] == 28 and out["fits_budget"] is True
    assert out["fits_sample"] is True
    assert out["result_date"] == "2026-02-26" and out["fits_deadline"] is False


def test_accelerated_slot_is_on_time_but_the_approved_pool_is_too_small():
    spec = ABTestSpec(total_cost_usd=22, sample_per_arm=16, available_per_arm=13, daily_rate_per_arm=16,
                      quotes=[ACCELERATED], **COMMON)
    out = price_test(spec, 30)
    assert out["estimated_cost_usd"] == 22 and out["fits_budget"] is True
    assert out["fits_sample"] is False and out["sample_shortfall_per_arm"] == 3
    assert out["result_date"] == "2026-02-25" and out["fits_deadline"] is False


def test_total_and_per_arm_cost_are_exclusive():
    with pytest.raises(ValidationError):
        ABTestSpec(total_cost_usd=28, arm_cost_usd=14, quotes=[STANDARD])


def test_per_arm_cost_is_still_doubled():
    assert price_test(ABTestSpec(arm_cost_usd=25, one_time_fees_usd=10, quotes=["x"]), 60)["estimated_cost_usd"] == 60
