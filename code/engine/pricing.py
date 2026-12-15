"""Deterministic cost and timing of a proposed A/B test (docs/KE-HOACH.md section 6).

The agent extracts the terms from the question AND ad_limits.reason, each with a quote;
this module does the arithmetic:

- estimated_cost_usd = 2 x arm cost + one-time fees, or the quoted total for both arms + one-time fees
- available_for_test_usd = unallocated_budget_usd after the rollout (never reduced by the test)
- fits_budget = estimated_cost_usd <= available_for_test_usd
- only when the request gives a date for using the result:
  delivery_days = ceil(sample per arm / daily rate per arm), the start date is day 0,
  result_date = start + delivery_days + review_days, fits_deadline = result_date <= deadline
- when the approved pool per arm is stated and is smaller than the sample each arm needs, the sample can
  never be reached: fits_sample = false and fits_deadline = false
"""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, Field, model_validator

TEST_SPEC_GUIDE = """price_test test_spec fields (numbers copied from the text, never computed by you):
- arm_cost_usd: media or price required for ONE arm (a per-arm minimum or floor counts as the arm cost)
- total_cost_usd: instead of arm_cost_usd, when the text quotes ONE price for the whole test or slot covering
  both arms ("costs $28 total"); never double it yourself
- available_per_arm: approved or eligible units available to each arm by the cutoff, when stated ("has 13
  approved unique users per arm in total"); a later roster refresh dated after the cutoff does not count
- one_time_fees_usd: sum of one-time fees charged once for the whole test (setup, readout), default 0
- sample_per_arm: people or outcomes each arm must reach, when stated
- daily_rate_per_arm: how many each arm gets per day, when stated
- review_days: days of reporting or review after delivery ends, when stated
- start_date: YYYY-MM-DD of day 0: the earliest date the TESTED change may run. If a clearance, approval or
  talent release for the new version begins on a later date, that date is day 0 (not the cutoff)
- result_deadline: YYYY-MM-DD by which the result must be usable, ONLY when the request gives one: the date the
  question names for having the result ("the review is on December 13", "a result by the readout")
- quotes: the verbatim sentences these numbers come from (question or ad_limits reason), copied exactly
price_test returns estimated_cost_usd, available_for_test_usd, fits_budget, and fits_deadline only when
result_deadline is given. Copy those fields into the proposed comparison unchanged."""


class ABTestSpec(BaseModel):
    arm_cost_usd: float | None = Field(default=None, ge=0)
    total_cost_usd: float | None = Field(default=None, ge=0)
    available_per_arm: float | None = Field(default=None, ge=0)
    one_time_fees_usd: float = Field(default=0, ge=0)
    sample_per_arm: float | None = Field(default=None, gt=0)
    daily_rate_per_arm: float | None = Field(default=None, gt=0)
    review_days: int | None = Field(default=None, ge=0)
    start_date: date | None = None
    result_deadline: date | None = None
    quotes: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _enough(self) -> "ABTestSpec":
        if self.arm_cost_usd is not None and self.total_cost_usd is not None:
            raise ValueError("give arm_cost_usd (per arm) or total_cost_usd (both arms), not both")
        if self.arm_cost_usd is None and self.total_cost_usd is None and self.result_deadline is None:
            raise ValueError("give arm_cost_usd or total_cost_usd (prices) and/or result_deadline (timing)")
        if self.result_deadline is not None:
            missing = [n for n in ("start_date", "sample_per_arm", "daily_rate_per_arm", "review_days")
                       if getattr(self, n) is None]
            if missing:
                raise ValueError(f"result_deadline needs {missing} to compute when the result settles")
        return self


def _money(value: float) -> int | float:
    value = round(value, 2)
    return int(value) if value == int(value) else value


def price_test(spec: ABTestSpec, unallocated_usd: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if spec.arm_cost_usd is not None or spec.total_cost_usd is not None:
        if spec.total_cost_usd is not None:
            estimated = spec.total_cost_usd + spec.one_time_fees_usd
            breakdown = f"{spec.total_cost_usd:g} quoted total for both arms + {spec.one_time_fees_usd:g} one-time"
        else:
            estimated = 2 * spec.arm_cost_usd + spec.one_time_fees_usd
            breakdown = f"2 x {spec.arm_cost_usd:g} per arm + {spec.one_time_fees_usd:g} one-time"
        available = float(unallocated_usd)
        out.update({
            "estimated_cost_usd": _money(estimated),
            "available_for_test_usd": _money(available),
            "fits_budget": estimated <= available + 1e-9,
            "shortfall_usd": _money(max(0.0, estimated - available)),
            "affordable_per_arm_usd": _money(max(0.0, available - spec.one_time_fees_usd) / 2),
            "cost_breakdown": breakdown,
        })
    short = None
    if spec.available_per_arm is not None and spec.sample_per_arm is not None:
        short = max(0.0, spec.sample_per_arm - spec.available_per_arm)
        out.update({"fits_sample": short == 0, "sample_shortfall_per_arm": _money(short),
                    "sample_breakdown": f"needs {spec.sample_per_arm:g} per arm, {spec.available_per_arm:g} "
                                        f"available per arm by the cutoff"})
    if spec.result_deadline is not None:
        delivery_days = math.ceil(spec.sample_per_arm / spec.daily_rate_per_arm - 1e-9)
        result_date = spec.start_date + timedelta(days=delivery_days + spec.review_days)
        out.update({
            "delivery_days": delivery_days,
            "result_date": result_date.isoformat(),
            "fits_deadline": result_date <= spec.result_deadline,
            "timing_breakdown": (f"start {spec.start_date.isoformat()} (day 0) + ceil({spec.sample_per_arm:g}/"
                                 f"{spec.daily_rate_per_arm:g}) = {delivery_days} delivery days + "
                                 f"{spec.review_days} review days = {result_date.isoformat()}, deadline "
                                 f"{spec.result_deadline.isoformat()}"),
        })
        if short:
            out["fits_deadline"] = False
            out["timing_breakdown"] += (f"; the sample can never be reached: {spec.available_per_arm:g} available "
                                        f"per arm < {spec.sample_per_arm:g} needed, so no settled result by the deadline")
    out["copy_into_comparison"] = [k for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget",
                                               "fits_deadline") if k in out]
    return out
