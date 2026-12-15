"""Deterministic metrics per (scope, ad) pair, from the records visible at the cutoff.

Per docs/KE-HOACH.md section 7:
- Several deliveries for one pair: take the latest report by the cutoff for each delivery
  first, then pool the deliveries (sum spend, outcomes, numerators and denominators).
- Pending report (count or numerator NULL): value null, status "pending", meets_limit null.
- Zero denominator (cost per outcome with 0 settled outcomes, or a rate over 0 reviewed):
  value null, status "unavailable"; qualifying_outcomes stays 0.
- No report at all by the cutoff: value null, status "unavailable".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from data.store import DataStore, Request

PRIMARY_UNITS = {"cost_per_outcome": "USD", "net_value": "USD", "max_confirmed_outcomes": "count"}
NO_VALUE_STATUSES = {"pending", "unavailable"}


def round2(value: float) -> float:
    """Python's round(value, 2): exact halves go to the even digit (82/16 = 5.125 -> 5.12).

    The worked samples round this way (8 of 37 cases have an exact half), so we do too.
    """
    return round(value, 2)


def passes(value: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    raise ValueError(f"unsupported secondary operator {operator!r}")


@dataclass
class PairMetrics:
    scope_id: str
    ad_id: str
    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    outcome_status: str
    outcome_report_ids: list[str]
    numerator: int | None
    denominator: int | None
    secondary_status: str
    secondary_report_ids: list[str]
    primary_name: str
    primary_unit: str
    primary_value: float | None
    primary_status: str
    secondary_name: str
    secondary_value: float | None
    operator: str
    limit: float
    meets_limit: bool | None
    pending_settles_on: list[str] = field(default_factory=list)
    projection: dict[str, Any] | None = None   # set for signed blocks: forecast, status "projected"
    worst_case: dict[str, Any] | None = None   # bound on a pending secondary from a stated audit cohort

    @property
    def key(self) -> tuple[str, str]:
        return (self.scope_id, self.ad_id)

    def to_json(self) -> dict[str, Any]:
        """One decision_metrics_json entry, in the shape of the worked samples."""
        return {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "spend_usd": round2(self.spend_usd),
            "qualifying_outcomes": self.qualifying_outcomes,
            "primary": {
                "name": self.primary_name,
                "unit": self.primary_unit,
                "value": self.primary_value,
                "status": self.primary_status,
            },
            "secondary": {
                "name": self.secondary_name,
                "unit": "percent",
                "value": self.secondary_value,
                "status": self.secondary_status,
                "limit": self.limit,
                "operator": self.operator,
                "meets_limit": self.meets_limit,
            },
            **({"projection": self.projection} if self.projection else {}),
            **({"worst_case": self.worst_case} if self.worst_case else {}),
        }


def _pool_status(values: list[int | None], reports_found: int, expected: int) -> str:
    if any(v is None for v in values):
        return "pending"
    if reports_found < expected:
        return "unavailable"
    return "confirmed"


def primary_value(objective: str, spend: float, outcomes: int, request: Request) -> tuple[float | None, str]:
    if objective == "cost_per_outcome":
        if outcomes == 0:
            return None, "unavailable"
        return round2(spend / outcomes), "confirmed"
    if objective == "max_confirmed_outcomes":
        return outcomes, "confirmed"
    if objective == "net_value":
        value = request.outcome_value_usd or 0.0
        incentive = request.incentive_cost_usd or 0.0
        return round2(outcomes * (value - incentive) - spend), "confirmed"
    raise ValueError(f"unsupported objective {objective!r}")


def pair_metrics(store: DataStore, request: Request, skip_report_ids: set[str] | None = None) -> list[PairMetrics]:
    """Metrics for every (eligible scope, ad) pair with a delivery by the cutoff."""
    eligible = [s["scope_id"] for s in store.scopes(request.case_id) if s["eligible"] == 1]
    deliveries = store.deliveries(eligible, request.as_of)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        grouped.setdefault((d["scope_id"], d["ad_id"]), []).append(d)
    results = [group_metrics(store, request, rows, scope_id, ad_id, skip_report_ids)
               for (scope_id, ad_id), rows in grouped.items()]
    results.sort(key=lambda m: (m.scope_id, m.ad_id))
    return results


def group_metrics(store: DataStore, request: Request, rows: list[dict[str, Any]],
                  scope_id: str, ad_id: str, skip_report_ids: set[str] | None = None) -> PairMetrics:
    """Pooled metrics for any group of delivery rows: a (scope, ad) pair, an A/B arm, or a
    benchmark delivery. Each delivery contributes its latest report by the cutoff."""
    as_of = request.as_of
    ids = [d["delivery_id"] for d in rows]
    outcomes = store.latest_outcomes(ids, request.success_event, as_of, skip_report_ids=skip_report_ids)
    secondaries = store.latest_secondaries(ids, request.secondary_metric, as_of)
    spend = sum(float(d["spend_usd"]) for d in rows)

    out_rows = [outcomes[i] for i in ids if i in outcomes]
    counts = [r["count"] for r in out_rows]
    outcome_status = _pool_status(counts, len(out_rows), len(ids))
    total_outcomes = sum(counts) if outcome_status == "confirmed" else None

    sec_rows = [secondaries[i] for i in ids if i in secondaries]
    nums = [r["numerator"] for r in sec_rows]
    secondary_status = _pool_status(nums, len(sec_rows), len(ids))
    numerator = sum(nums) if secondary_status == "confirmed" else None
    denominator = sum(r["denominator"] or 0 for r in sec_rows) if secondary_status == "confirmed" else None

    if outcome_status == "confirmed":
        p_value, p_status = primary_value(request.objective, spend, total_outcomes, request)
    else:
        p_value, p_status = None, outcome_status

    if secondary_status == "confirmed" and denominator:
        s_value = round2(100.0 * numerator / denominator)
        s_status = "confirmed"
        meets = passes(s_value, request.secondary_operator, request.secondary_limit_pct)
    else:
        s_value = None
        s_status = "unavailable" if secondary_status == "confirmed" else secondary_status
        meets = None

    settles = sorted({r["settles_on"] for r in out_rows + sec_rows if r.get("settles_on")})
    return PairMetrics(
        scope_id=scope_id, ad_id=ad_id, delivery_ids=ids, spend_usd=spend,
        qualifying_outcomes=total_outcomes, outcome_status=outcome_status,
        outcome_report_ids=[r["report_id"] for r in out_rows],
        numerator=numerator, denominator=denominator, secondary_status=s_status,
        secondary_report_ids=[r["report_id"] for r in sec_rows],
        primary_name=request.objective, primary_unit=PRIMARY_UNITS[request.objective],
        primary_value=p_value, primary_status=p_status,
        secondary_name=request.secondary_metric, secondary_value=s_value,
        operator=request.secondary_operator, limit=request.secondary_limit_pct,
        meets_limit=meets, pending_settles_on=settles,
    )
