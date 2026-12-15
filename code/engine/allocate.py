"""Deterministic budget allocation from CaseRules and pair metrics.

Baseline rule (matched against the 37 worked samples):

1. Candidates are (scope, ad) pairs in eligible scopes with a delivery by the cutoff.
2. A candidate can be funded only when its primary metric is confirmed with a value and its
   secondary metric is confirmed and meets the limit (docs/KE-HOACH.md section 3).
3. Rank by the primary metric: lower cost per outcome, more confirmed outcomes, or higher
   net value per dollar spent.
4. Walk the ranking and give each candidate min(budget left, scope cap left, ad limit).
   Scope caps are shared by every ad in the scope. A cap of 0 funds nothing. A NULL scope
   cap means the scope has no cap of its own: only the budget and any ad limit bound it
   (participant's decision, 2026-12-12; 80 eligible scopes in 73 scored cases, none in samples).
5. What is left stays in unallocated_budget_usd. Test costs are never subtracted here.

Rules the agent reads from text (question, brief, ad_limits.reason), each with its quote,
and that this module applies deterministically:

- min_confirmed_outcomes: a candidate needs at least N confirmed qualifying outcomes
- shared_caps: one spend cap across several ads, the latest value in force at the cutoff
- indivisible_blocks: signed whole bookings; fund at most max_blocks blocks at their full
  amount or not at all; rank blocks by a projection
  floor(block amount / historical spend x historical qualifying outcomes) with status
  "projected"; for net value, drop blocks whose projected net value is not positive
- ad_values: per-ad contribution (outcome value) for net value, replacing the request column
- exclusions: ads or placements that fail a placement or creative review

The request row's own fields (budget, objective, metric, operator, limit) always come from
the request and cannot be changed by the agent.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data.store import DataStore, Request
from engine.metrics import PRIMARY_UNITS, PairMetrics, pair_metrics, passes, round2

OBJECTIVES = ("cost_per_outcome", "max_confirmed_outcomes", "net_value")
REQUEST_FIELDS = ("case_id", "as_of", "budget_usd", "objective", "success_event", "secondary_metric",
                  "secondary_operator", "secondary_limit_pct", "outcome_value_usd", "incentive_cost_usd")

CASE_RULES_GUIDE = """allocate case_rules fields (all optional; each rule object needs "quote": the verbatim sentence it
comes from, copied exactly (the tool rejects a quote it cannot find in the case text), and "source":
"question", "brief", "ad_limits.reason" or "measurement_definition"). Add a rule only when the text states it;
a goal like "choose the best ad" is not a rule. Leave case_rules {} when the text adds nothing to the request row:
- min_confirmed_outcomes: {"count": N, "quote"} when the text requires at least N confirmed outcomes before funding
- shared_caps: [{"ad_ids": [...], "max_spend_usd": X, "effective_on": "YYYY-MM-DD" or null, "scope_ids": null or
  [...], "quote"}] for a cap covering several ads together. List every dated value the text gives; the allocator
  applies the latest one in force at the cutoff.
- indivisible_blocks: {"max_blocks": 1, "blocks": [{"ad_id", "scope_id", "amount_usd", "quote", "source",
  "source_id"}], "quote"} for signed whole bookings that cannot be split (use the signed amount, not a superseded
  quote). The allocator projects each block and funds whole blocks only.
- ad_values: [{"ad_id", "outcome_value_usd", "incentive_cost_usd": 0, "quote"}] for per-ad contribution values
  stated in the text (net value objective)
- exclusions: [{"ad_id", "scope_id" or null for every scope, "reason", "quote", "source", "source_id"}] for ads that
  fail a placement or creative review condition (name the image detail, copy line, CTA, file or video window that
  fails). Check the condition against inspect_creative, the in-force ad_limits reason and video segments.
- ignored_reports: [{"report_id": "outcome-report_N", "reason", "quote", "source": "measurement_definition"}] for an
  outcome report whose own definition shows it does not count the qualifying outcome (for example an operational
  dashboard export or rolling count); the allocator then uses that delivery's previous report.
- ad_values incentive_cost_usd: omit it when the value is stated "before the incentive" (the request's incentive is
  subtracted); give 0 when the text says the value already reflects incentives or credits.
- booking_options: {"options": [{"name", "lines": [{"ad_id", "scope_id", "amount_usd", "outcomes",
  "secondary_events", "secondary_denominator"}], "quote"}], "overlapping": [["bundle", "seattle"], ...],
  "combined_limit": true, "per_market_limit_pct": null or N, "per_market_quote": null or the sentence, "quote"} for
  fixed booking options with stated projected counts that cannot be prorated (each bought at most once). The
  allocator picks the best feasible combination under the budget, caps, the combined secondary limit and any
  per-market cap.
- worst_case_secondary: [{"ad_id", "scope_id", "observed_events", "unresolved", "denominator", "quote"}] when the
  text gives a fixed audit cohort for a pending secondary and asks for its worst case; the pair can be funded only
  if the worst-case rate meets the limit.
For two or more whole options that each use a quoted budget ("choose at most one"), use indivisible_blocks with
each option's quoted amount; for net value add the option's contribution in ad_values. Blocks with a projected net
value of 0 or less are dropped, so nothing may be booked."""


class Quoted(BaseModel):
    model_config = ConfigDict(extra="forbid")
    quote: str = Field(min_length=3)
    source: Literal["question", "brief", "ad_limits.reason", "measurement_definition", "creative"] = "question"
    source_id: str | None = None


class MinOutcomes(Quoted):
    count: int = Field(ge=1)


class SharedCap(Quoted):
    ad_ids: list[str] = Field(min_length=2)
    max_spend_usd: float = Field(ge=0)
    effective_on: date | None = None
    scope_ids: list[str] | None = None


class Block(Quoted):
    ad_id: str
    scope_id: str | None = None
    amount_usd: float = Field(gt=0)


class BlockRule(Quoted):
    max_blocks: int = Field(default=1, ge=1)
    blocks: list[Block] = Field(min_length=1)


class AdValue(Quoted):
    ad_id: str
    outcome_value_usd: float
    # None: subtract the request's incentive_cost_usd (text says "before the per-order incentive");
    # 0: the text says the value already reflects incentives or credits.
    incentive_cost_usd: float | None = None


class IgnoredReport(Quoted):
    report_id: str = Field(pattern=r"^outcome-report_\d+$")
    reason: str = Field(min_length=3)


class Exclusion(Quoted):
    ad_id: str
    scope_id: str | None = None
    reason: str = Field(min_length=3)


class BookingLine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_id: str
    scope_id: str
    amount_usd: float = Field(gt=0)
    outcomes: int = Field(ge=0)
    secondary_events: float | None = Field(default=None, ge=0)        # e.g. expected uninstalls
    secondary_denominator: float | None = Field(default=None, gt=0)   # e.g. installs


class BookingOption(Quoted):
    name: str = Field(min_length=1)
    lines: list[BookingLine] = Field(min_length=1)


class BookingRule(Quoted):
    """Fixed, non-proratable booking options; each bought at most once."""
    options: list[BookingOption] = Field(min_length=1)
    overlapping: list[list[str]] = []          # pairs of option names that cannot be bought together
    combined_limit: bool = True                # apply the request's secondary limit to the combined rollout
    per_market_limit_pct: float | None = None  # a cap on the secondary rate in every funded market
    per_market_quote: str | None = None

    @model_validator(mode="after")
    def _names(self) -> "BookingRule":
        names = [o.name for o in self.options]
        if len(set(names)) != len(names):
            raise ValueError("booking option names must be unique")
        for pair in self.overlapping:
            if len(pair) != 2 or any(n not in names for n in pair):
                raise ValueError(f"overlapping pair {pair} must name two options")
        if self.per_market_limit_pct is not None and not self.per_market_quote:
            raise ValueError("per_market_limit_pct needs per_market_quote")
        return self


class WorstCaseAudit(Quoted):
    """A fixed audit cohort with unresolved items, stated in the text, for a pending secondary."""
    ad_id: str
    scope_id: str | None = None
    observed_events: float = Field(ge=0)       # events counted among the adjudicated items
    unresolved: float = Field(ge=0)            # items that may each still add one event
    denominator: float = Field(gt=0)           # fixed cohort size


class CaseRules(BaseModel):
    """Request fields plus the text rules the agent extracted (with quotes)."""

    model_config = ConfigDict(extra="forbid")
    case_id: str
    as_of: str
    budget_usd: float = Field(ge=0)
    objective: str
    success_event: str
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    min_confirmed_outcomes: MinOutcomes | None = None
    shared_caps: list[SharedCap] = []
    indivisible_blocks: BlockRule | None = None
    ad_values: list[AdValue] = []
    exclusions: list[Exclusion] = []
    ignored_reports: list[IgnoredReport] = []
    booking_options: BookingRule | None = None
    worst_case_secondary: list[WorstCaseAudit] = []

    @model_validator(mode="after")
    def _known(self) -> "CaseRules":
        if self.objective not in OBJECTIVES:
            raise ValueError(f"unsupported objective {self.objective!r}")
        if self.secondary_operator not in ("<=", ">="):
            raise ValueError(f"unsupported operator {self.secondary_operator!r}")
        return self

    @classmethod
    def from_request(cls, request: Request, extracted: dict[str, Any] | None = None) -> "CaseRules":
        """Request fields always win; extracted rules come from the agent."""
        extra = {k: v for k, v in (extracted or {}).items() if k not in REQUEST_FIELDS and v is not None}
        return cls(
            case_id=request.case_id, as_of=request.as_of, budget_usd=request.budget_usd,
            objective=request.objective, success_event=request.success_event,
            secondary_metric=request.secondary_metric, secondary_operator=request.secondary_operator,
            secondary_limit_pct=request.secondary_limit_pct,
            outcome_value_usd=request.outcome_value_usd, incentive_cost_usd=request.incentive_cost_usd,
            **extra,
        )

    def text_rules(self) -> dict[str, Any]:
        return self.model_dump(exclude=set(REQUEST_FIELDS), exclude_defaults=True, mode="json")


@dataclass
class Decision:
    scope_id: str
    ad_id: str
    allocation_usd: float
    reason: str
    rank: int | None = None
    source_ids: list[str] = field(default_factory=list)


@dataclass
class AllocationResult:
    allocations: list[dict[str, Any]]
    unallocated_budget_usd: float
    decisions: list[Decision]
    metrics: list[PairMetrics]
    effective_ad_limits: dict[tuple[str, str], float] = field(default_factory=dict)
    applied_limit_ids: list[str] = field(default_factory=list)
    shared_caps_in_force: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def for_agent(self) -> dict[str, Any]:
        funded = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in self.allocations}
        cite = []
        for m in self.metrics:
            if m.key in funded:
                cite += m.outcome_report_ids + m.secondary_report_ids
        cite += self.applied_limit_ids
        return {
            "allocations": self.allocations,
            "unallocated_budget_usd": self.unallocated_budget_usd,
            "decisions": [{"ad_id": d.ad_id, "scope_id": d.scope_id, "allocation_usd": d.allocation_usd,
                           "rank": d.rank, "reason": d.reason} for d in self.decisions],
            "metrics": [{"ad_id": m.ad_id, "scope_id": m.scope_id, "spend_usd": round2(m.spend_usd),
                         "qualifying_outcomes": m.qualifying_outcomes,
                         "primary": f"{m.primary_value} ({m.primary_status})",
                         "secondary": f"{m.secondary_value} ({m.secondary_status}, meets_limit={m.meets_limit})",
                         **({"projection": m.projection} if m.projection else {})} for m in self.metrics],
            "shared_caps_in_force": self.shared_caps_in_force or None,
            "notes": self.notes or None,
            "evidence_to_cite": sorted(set(cite)),
        }


def money(value: float) -> int | float:
    """Whole dollars as int (the samples write 55, not 55.0); otherwise 2 decimals."""
    value = round(value + 0.0, 2)
    return int(value) if value == int(value) else value


def rank_key(m: PairMetrics, objective: str) -> tuple:
    """Smaller sorts first. Ties break on scope then ad ID so runs are repeatable."""
    if objective == "cost_per_outcome":
        primary = m.primary_value
    elif objective == "max_confirmed_outcomes":
        primary = -m.primary_value
    elif objective == "net_value":
        primary = -(m.primary_value / m.spend_usd) if m.spend_usd else float("-inf")
    else:
        raise ValueError(objective)
    return (primary, m.scope_id, m.ad_id)


def why_not_fundable(m: PairMetrics) -> str | None:
    if m.primary_status != "confirmed" or m.primary_value is None:
        return f"primary {m.primary_name} is {m.primary_status} at the cutoff"
    if m.secondary_status != "confirmed" or m.meets_limit is None:
        return f"secondary {m.secondary_name} is {m.secondary_status} at the cutoff"
    if not m.meets_limit:
        return f"secondary {m.secondary_name} {m.secondary_value}% fails {m.operator} {m.limit:g}%"
    return None


# ---------------------------------------------------------------------------- rule application
def apply_ad_values(metrics: list[PairMetrics], rules: CaseRules) -> list[PairMetrics]:
    if rules.objective != "net_value" or not rules.ad_values:
        return metrics
    values = {v.ad_id: v for v in rules.ad_values}
    out = []
    for m in metrics:
        v = values.get(m.ad_id)
        if v is not None and m.primary_status == "confirmed" and m.qualifying_outcomes is not None:
            net = round2(m.qualifying_outcomes * (v.outcome_value_usd - _incentive(v, rules)) - m.spend_usd)
            m = dataclasses.replace(m, primary_value=net)
        out.append(m)
    return out


def _incentive(v: AdValue, rules: CaseRules) -> float:
    return v.incentive_cost_usd if v.incentive_cost_usd is not None else (rules.incentive_cost_usd or 0.0)


def shared_caps_in_force(rules: CaseRules) -> list[SharedCap]:
    """Per group of ads (and scopes), the latest dated value on or before the cutoff."""
    cutoff = date.fromisoformat(rules.as_of)
    latest: dict[tuple, SharedCap] = {}
    for cap in rules.shared_caps:
        if cap.effective_on is not None and cap.effective_on > cutoff:
            continue
        key = (tuple(sorted(cap.ad_ids)), tuple(sorted(cap.scope_ids or [])))
        current = latest.get(key)
        if current is None or (cap.effective_on or date.min) >= (current.effective_on or date.min):
            latest[key] = cap
    return list(latest.values())


def _in_cap(cap: SharedCap, scope_id: str, ad_id: str) -> bool:
    return ad_id in cap.ad_ids and (not cap.scope_ids or scope_id in cap.scope_ids)


def _excluded(rules: CaseRules, m: PairMetrics) -> Exclusion | None:
    for ex in rules.exclusions:
        if ex.ad_id == m.ad_id and (ex.scope_id is None or ex.scope_id == m.scope_id):
            return ex
    return None


def _block_for(block: Block, metrics: list[PairMetrics]) -> PairMetrics | None:
    matches = [m for m in metrics if m.ad_id == block.ad_id and (block.scope_id is None or m.scope_id == block.scope_id)]
    return matches[0] if len(matches) == 1 else None


def project_block(block: Block, m: PairMetrics, rules: CaseRules) -> dict[str, Any] | None:
    """floor(block amount / historical spend x historical qualifying outcomes), per the case text."""
    if not m.spend_usd or m.qualifying_outcomes is None:
        return None
    outcomes = math.floor(block.amount_usd / m.spend_usd * m.qualifying_outcomes + 1e-9)
    value: float | None
    if rules.objective == "max_confirmed_outcomes":
        value = outcomes
    elif rules.objective == "cost_per_outcome":
        value = round2(block.amount_usd / outcomes) if outcomes else None
    else:
        per = next((v for v in rules.ad_values if v.ad_id == m.ad_id), None)
        unit = (per.outcome_value_usd - _incentive(per, rules)) if per else \
            ((rules.outcome_value_usd or 0) - (rules.incentive_cost_usd or 0))
        value = round2(outcomes * unit - block.amount_usd)
    return {"budget_usd": money(block.amount_usd), "qualifying_outcomes": outcomes,
            "method": f"floor({block.amount_usd:g} / {m.spend_usd:g} x {m.qualifying_outcomes})",
            "primary": {"name": rules.objective, "value": value, "unit": PRIMARY_UNITS[rules.objective],
                        "status": "projected" if value is not None else "unavailable"}}


def _block_score(projection: dict[str, Any], objective: str) -> float:
    value = projection["primary"]["value"]
    return value if objective == "cost_per_outcome" else -value


def apply_worst_case(metrics: list[PairMetrics], rules: CaseRules) -> list[PairMetrics]:
    if not rules.worst_case_secondary:
        return metrics
    out = []
    for m in metrics:
        audit = next((a for a in rules.worst_case_secondary
                      if a.ad_id == m.ad_id and (a.scope_id is None or a.scope_id == m.scope_id)), None)
        if audit is not None and m.secondary_status == "pending":
            low = 100.0 * audit.observed_events / audit.denominator
            high = 100.0 * (audit.observed_events + audit.unresolved) / audit.denominator
            worst, best = (high, low) if m.operator == "<=" else (low, high)
            n = audit.observed_events
            m = dataclasses.replace(m, worst_case={
                "value": round2(worst), "best_case_value": round2(best), "unit": "percent",
                "meets_limit": passes(worst, m.operator, m.limit),
                "method": (f"({n:g} + {audit.unresolved:g}) / {audit.denominator:g}" if m.operator == "<="
                           else f"{n:g} / {audit.denominator:g}") + " with every unresolved item counted against"})
        out.append(m)
    return out


def _booking_rate(lines: list[BookingLine]) -> float | None:
    if any(l.secondary_events is None or l.secondary_denominator is None for l in lines):
        return None
    denominator = sum(l.secondary_denominator for l in lines)
    return 100.0 * sum(l.secondary_events for l in lines) / denominator if denominator else None


def allocate_bookings(rules: CaseRules, metrics: list[PairMetrics], scope_caps: dict[str, float | None],
                      ad_limits: dict[tuple[str, str], dict[str, Any]]) -> AllocationResult:
    """Choose the best feasible set of fixed booking options (each at most once)."""
    from itertools import combinations
    rule = rules.booking_options
    by_key = {m.key: m for m in metrics}
    operator, limit = rules.secondary_operator, rules.secondary_limit_pct
    overlap = {frozenset(p) for p in rule.overlapping}
    notes, checked = [], []
    best, best_score = (), None
    for size in range(1, len(rule.options) + 1):
        for combo in combinations(rule.options, size):
            names = [o.name for o in combo]
            why = None
            if any(frozenset(p) in overlap for p in combinations(names, 2)):
                why = "overlapping options"
            lines = [l for o in combo for l in o.lines]
            spend = sum(l.amount_usd for l in lines)
            per_pair: dict[tuple[str, str], float] = {}
            per_scope: dict[str, float] = {}
            for l in lines:
                per_pair[(l.scope_id, l.ad_id)] = per_pair.get((l.scope_id, l.ad_id), 0) + l.amount_usd
                per_scope[l.scope_id] = per_scope.get(l.scope_id, 0) + l.amount_usd
            if why is None and spend > rules.budget_usd + 1e-9:
                why = f"spend {spend:g} above the budget"
            if why is None:
                for key, amount in per_pair.items():
                    if key not in by_key or key[0] not in scope_caps:
                        why = f"{key[1]} in {key[0]} is not an eligible pair"
                    elif key in ad_limits and amount > float(ad_limits[key]["max_spend_usd"]) + 1e-9:
                        why = f"{key[1]} in {key[0]} above ad limit {ad_limits[key]['limit_id']}"
                    if why:
                        break
            if why is None:
                for scope_id, amount in per_scope.items():
                    cap = scope_caps.get(scope_id)
                    if cap is not None and amount > cap + 1e-9:
                        why = f"{scope_id} above its cap {cap:g}"
            rate = _booking_rate(lines)
            if why is None and rule.combined_limit and rate is not None and not passes(rate, operator, limit):
                why = f"combined secondary {round2(rate)}% fails {operator} {limit:g}%"
            if why is None and rule.per_market_limit_pct is not None:
                for scope_id in per_scope:
                    r = _booking_rate([l for l in lines if l.scope_id == scope_id])
                    if r is not None and not passes(r, operator, rule.per_market_limit_pct):
                        why = f"{scope_id} secondary {round2(r)}% fails the per-market {operator} {rule.per_market_limit_pct:g}%"
                        break
            outcomes = sum(l.outcomes for l in lines)
            checked.append(f"{'+'.join(names)}: spend {spend:g}, outcomes {outcomes}"
                           + (f", combined {round2(rate)}%" if rate is not None else "") + (f" -> {why}" if why else " -> feasible"))
            if why:
                continue
            if rules.objective == "max_confirmed_outcomes":
                score = (-outcomes, spend)
            elif rules.objective == "cost_per_outcome":
                if not outcomes:
                    continue
                score = (spend / outcomes, -outcomes)
            else:
                value = sum(l.outcomes * _unit_value(rules, l.ad_id) for l in lines) - spend
                if value <= 0:
                    continue
                score = (-value, spend)
            if best_score is None or score < best_score:
                best, best_score = combo, score

    decisions, allocations, applied = [], [], []
    chosen = [l for o in best for l in o.lines]
    rate = _booking_rate(chosen)
    totals: dict[tuple[str, str], list[BookingLine]] = {}
    for l in chosen:
        totals.setdefault((l.scope_id, l.ad_id), []).append(l)
    budget_left = float(rules.budget_usd)
    new_metrics = []
    for m in metrics:
        lines = totals.get(m.key)
        if lines:
            amount = sum(l.amount_usd for l in lines)
            outcomes = sum(l.outcomes for l in lines)
            budget_left -= amount
            primary = outcomes if rules.objective == "max_confirmed_outcomes" else (
                round2(amount / outcomes) if rules.objective == "cost_per_outcome" and outcomes else
                round2(outcomes * _unit_value(rules, m.ad_id) - amount) if rules.objective == "net_value" else None)
            m = dataclasses.replace(m, projection={
                "budget_usd": money(amount), "qualifying_outcomes": outcomes,
                "method": f"fixed booking option(s) {', '.join(o.name for o in best if any(l in o.lines for l in lines))}",
                "primary": {"name": rules.objective, "value": primary, "unit": PRIMARY_UNITS[rules.objective],
                            "status": "projected" if primary is not None else "unavailable"},
                **({"secondary": {"name": rules.secondary_metric, "unit": "percent", "value": round2(rate),
                                  "status": "projected", "operator": operator, "limit": limit,
                                  "meets_limit": passes(rate, operator, limit),
                                  "basis": "combined projected counts of the booked rollout"}} if rate is not None else {})})
            allocations.append({"ad_variant_id": m.ad_id, "scope": {"scope_id": m.scope_id}, "allocation_usd": money(amount)})
            row = ad_limits.get(m.key)
            if row is not None:
                applied.append(row["limit_id"])
            decisions.append(Decision(m.scope_id, m.ad_id, money(amount), f"booked in option(s) {m.projection['method'][24:]}",
                                      1, m.outcome_report_ids + m.secondary_report_ids))
        else:
            decisions.append(Decision(m.scope_id, m.ad_id, 0, "not in the chosen booking options"))
        new_metrics.append(m)
    notes.append("booking combinations checked: " + "; ".join(checked))
    if not best:
        notes.append("no feasible booking combination; nothing booked")
    return AllocationResult(
        allocations=allocations, unallocated_budget_usd=money(budget_left), decisions=decisions, metrics=new_metrics,
        effective_ad_limits={k: float(v["max_spend_usd"]) for k, v in ad_limits.items()},
        applied_limit_ids=sorted(set(applied)), notes=notes)


def _unit_value(rules: CaseRules, ad_id: str) -> float:
    per = next((v for v in rules.ad_values if v.ad_id == ad_id), None)
    if per is not None:
        return per.outcome_value_usd - _incentive(per, rules)
    return (rules.outcome_value_usd or 0) - (rules.incentive_cost_usd or 0)


# ---------------------------------------------------------------------------- allocation
def allocate(rules: CaseRules, metrics: list[PairMetrics], scope_caps: dict[str, float | None],
             ad_limits: dict[tuple[str, str], dict[str, Any]]) -> AllocationResult:
    """Fund the ranked candidates within budget, scope caps, ad limits and the text rules."""
    metrics = apply_ad_values(metrics, rules)
    metrics = apply_worst_case(metrics, rules)
    if rules.booking_options is not None:
        return allocate_bookings(rules, metrics, scope_caps, ad_limits)
    caps = shared_caps_in_force(rules)
    decisions: list[Decision] = []
    notes: list[str] = []
    fundable: list[PairMetrics] = []
    for m in metrics:
        sources = m.outcome_report_ids + m.secondary_report_ids
        blocked = why_not_fundable(m)
        if blocked and m.worst_case and m.worst_case["meets_limit"] and m.secondary_status == "pending" \
                and m.primary_status == "confirmed" and m.primary_value is not None:
            blocked = None      # the stated worst case already meets the limit
        excluded = _excluded(rules, m)
        if blocked is None and excluded is not None:
            blocked = f"excluded by review: {excluded.reason}"
        if blocked is None and rules.min_confirmed_outcomes is not None \
                and (m.qualifying_outcomes or 0) < rules.min_confirmed_outcomes.count:
            blocked = (f"{m.qualifying_outcomes} confirmed outcomes, below the required "
                       f"{rules.min_confirmed_outcomes.count}")
        if blocked:
            decisions.append(Decision(m.scope_id, m.ad_id, 0, f"not funded: {blocked}", source_ids=sources))
        else:
            fundable.append(m)

    budget_left = float(rules.budget_usd)
    scope_left = {s: (None if cap is None else float(cap)) for s, cap in scope_caps.items()}
    cap_left = [float(c.max_spend_usd) for c in caps]
    allocations: list[dict[str, Any]] = []
    applied_limits: list[str] = []

    def bounds_for(m: PairMetrics) -> dict[str, float]:
        bounds = {"budget left": budget_left}
        if scope_left.get(m.scope_id) is not None:
            bounds["scope cap left"] = scope_left[m.scope_id]
        row = ad_limits.get(m.key)
        if row is not None:
            bounds[f"ad limit {row['limit_id']}"] = float(row["max_spend_usd"])
        for i, cap in enumerate(caps):
            if _in_cap(cap, m.scope_id, m.ad_id):
                bounds[f"shared cap of {'+'.join(cap.ad_ids)} left"] = cap_left[i]
        return bounds

    def book(m: PairMetrics, amount: float, reason: str, rank: int) -> None:
        nonlocal budget_left
        allocations.append({"ad_variant_id": m.ad_id, "scope": {"scope_id": m.scope_id},
                            "allocation_usd": money(amount)})
        budget_left -= amount
        if scope_left.get(m.scope_id) is not None:
            scope_left[m.scope_id] -= amount
        for i, cap in enumerate(caps):
            if _in_cap(cap, m.scope_id, m.ad_id):
                cap_left[i] -= amount
        row = ad_limits.get(m.key)
        if row is not None:
            applied_limits.append(row["limit_id"])
        decisions.append(Decision(m.scope_id, m.ad_id, money(amount), reason, rank,
                                  m.outcome_report_ids + m.secondary_report_ids + ([row["limit_id"]] if row else [])))

    if rules.indivisible_blocks is not None:
        block_rule = rules.indivisible_blocks
        scored = []
        by_key = {m.key: m for m in fundable}
        for block in block_rule.blocks:
            m = _block_for(block, metrics)
            if m is None:
                notes.append(f"block for {block.ad_id} ({block.scope_id}) matches no single eligible pair; ignored")
                continue
            projection = project_block(block, m, rules)
            idx = metrics.index(m)
            metrics[idx] = m = dataclasses.replace(m, projection=projection)
            if m.key not in by_key:
                continue
            if projection is None or projection["primary"]["value"] is None:
                decisions.append(Decision(m.scope_id, m.ad_id, 0, "not funded: block cannot be projected"))
                continue
            if rules.objective == "net_value" and projection["primary"]["value"] <= 0:
                decisions.append(Decision(m.scope_id, m.ad_id, 0, f"not funded: projected net value "
                                          f"{projection['primary']['value']} is not positive"))
                continue
            scored.append((_block_score(projection, rules.objective), m.scope_id, m.ad_id, block, m))
        scored.sort(key=lambda s: s[:3])
        booked = 0
        for rank, (_, _, _, block, m) in enumerate(scored, start=1):
            if booked >= block_rule.max_blocks:
                decisions.append(Decision(m.scope_id, m.ad_id, 0, f"ranked {rank}: block not booked, at most "
                                          f"{block_rule.max_blocks} block(s) allowed"))
                continue
            bounds = bounds_for(m)
            short = {k: v for k, v in bounds.items() if v + 1e-9 < block.amount_usd}
            if short:
                decisions.append(Decision(m.scope_id, m.ad_id, 0, f"ranked {rank}: block of {block.amount_usd:g} "
                                          f"does not fit the {', '.join(f'{k} {v:g}' for k, v in short.items())}"))
                continue
            book(m, block.amount_usd, f"ranked {rank}: whole block of {block.amount_usd:g} booked", rank)
            booked += 1
        for m in fundable:
            if not any(d.scope_id == m.scope_id and d.ad_id == m.ad_id for d in decisions):
                decisions.append(Decision(m.scope_id, m.ad_id, 0, "not funded: only whole signed blocks are booked"))
    else:
        fundable.sort(key=lambda m: rank_key(m, rules.objective))
        for rank, m in enumerate(fundable, start=1):
            bounds = bounds_for(m)
            binding = min(bounds, key=bounds.get)
            amount = max(0.0, bounds[binding])
            if amount <= 0:
                decisions.append(Decision(m.scope_id, m.ad_id, 0, f"ranked {rank} but {binding} is 0", rank))
                continue
            book(m, amount, f"ranked {rank}, funded up to the {binding}", rank)

    return AllocationResult(
        allocations=allocations, unallocated_budget_usd=money(budget_left), decisions=decisions, metrics=metrics,
        effective_ad_limits={k: float(v["max_spend_usd"]) for k, v in ad_limits.items()},
        applied_limit_ids=sorted(set(applied_limits)),
        shared_caps_in_force=[{"ad_ids": c.ad_ids, "scope_ids": c.scope_ids, "max_spend_usd": c.max_spend_usd,
                               "effective_on": c.effective_on.isoformat() if c.effective_on else None} for c in caps],
        notes=notes)


def verify_rules(result: AllocationResult, rules: CaseRules) -> list[str]:
    """Independent re-check of the text rules on a finished allocation (used by the gate)."""
    errors = []
    funded = {(a["scope"]["scope_id"], a["ad_variant_id"]): float(a["allocation_usd"]) for a in result.allocations}
    for cap in shared_caps_in_force(rules):
        total = sum(v for (s, a), v in funded.items() if _in_cap(cap, s, a))
        if total > cap.max_spend_usd + 1e-9:
            errors.append(f"shared cap {cap.max_spend_usd:g} for {cap.ad_ids} exceeded: {total:g}")
    by_key = {m.key: m for m in result.metrics}
    for (scope_id, ad_id), amount in funded.items():
        m = by_key.get((scope_id, ad_id))
        if m is not None and _excluded(rules, m):
            errors.append(f"{ad_id} in {scope_id} is excluded by review but funded")
        if rules.min_confirmed_outcomes and m is not None and \
                (m.qualifying_outcomes or 0) < rules.min_confirmed_outcomes.count:
            errors.append(f"{ad_id} in {scope_id} has fewer than {rules.min_confirmed_outcomes.count} outcomes")
    if rules.booking_options is not None:
        from itertools import combinations
        rule = rules.booking_options
        overlap = {frozenset(p) for p in rule.overlapping}
        shapes = [{}]
        for size in range(1, len(rule.options) + 1):
            for combo in combinations(rule.options, size):
                if any(frozenset(p) in overlap for p in combinations([o.name for o in combo], 2)):
                    continue
                shape: dict[tuple[str, str], float] = {}
                for line in (l for o in combo for l in o.lines):
                    shape[(line.scope_id, line.ad_id)] = shape.get((line.scope_id, line.ad_id), 0) + line.amount_usd
                shapes.append(shape)
        if not any(set(shape) == set(funded) and all(abs(shape[k] - funded[k]) < 1e-9 for k in shape)
                   for shape in shapes):
            errors.append("the funded amounts are not one allowed combination of the fixed booking options")
    for (scope_id, ad_id), amount in funded.items():
        m = by_key.get((scope_id, ad_id))
        if m is not None and m.secondary_status == "pending" and rules.booking_options is None \
                and not (m.worst_case or {}).get("meets_limit"):
            errors.append(f"{ad_id} in {scope_id} is funded with a pending secondary and no passing worst case")
    if rules.indivisible_blocks is not None:
        amounts = {(b.scope_id, b.ad_id): b.amount_usd for b in rules.indivisible_blocks.blocks}
        if len(funded) > rules.indivisible_blocks.max_blocks:
            errors.append(f"{len(funded)} placements funded; at most {rules.indivisible_blocks.max_blocks} block(s)")
        for (scope_id, ad_id), amount in funded.items():
            block = amounts.get((scope_id, ad_id), amounts.get((None, ad_id)))
            if block is None or abs(block - amount) > 1e-9:
                errors.append(f"{ad_id} in {scope_id} is funded {amount:g}, not a whole signed block")
    return errors


def allocate_case(store: DataStore, request: Request, rules: CaseRules | None = None) -> AllocationResult:
    """Metrics plus allocation for one case."""
    rules = rules or CaseRules.from_request(request)
    metrics = pair_metrics(store, request, skip_report_ids={r.report_id for r in rules.ignored_reports})
    scopes = store.scopes(request.case_id)
    caps = {s["scope_id"]: s["max_spend_usd"] for s in scopes if s["eligible"] == 1}
    limits = store.ad_limits(list(caps), request.as_of)
    return allocate(rules, metrics, caps, limits)


def baseline_plan(store: DataStore, request: Request, rules: CaseRules | None = None) -> AllocationResult:
    """The baseline rules only (used by the sample regression and the fallback)."""
    return allocate_case(store, request, rules)
