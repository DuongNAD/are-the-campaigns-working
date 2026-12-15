"""Deterministic checks for decision_metrics_json and allocations_json.

Used by the submit gate (the agent gets the error list and may fix it twice, then the case
falls back to the baseline plan) and by tier 1 of the evaluator. Every error is a plain
sentence naming the entry and the field, so the agent can act on it.

Contract: dataset/output_json.md. Extra fields seen in the worked samples are allowed:
spend_usd and qualifying_outcomes on an entry, numerator and denominator on secondary.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from engine.metrics import PRIMARY_UNITS, passes

STATUSES = ("confirmed", "pending", "unavailable", "partial_window", "projected")
Status = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
NO_VALUE = {"pending", "unavailable"}
Number = float | int


def _reject_bool(value: Any, where: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{where} must be a number or null, not a boolean")


def _no_bool(value: Any) -> Any:
    """Runs before pydantic's coercion, which would otherwise turn true into 1."""
    if isinstance(value, bool):
        raise ValueError("must be a number or null, not a boolean")
    return value


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope_id: str = Field(pattern=r"^scope_\d+$")


class Primary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: Number | None
    unit: str
    status: Status

    _numbers = field_validator("value", mode="before")(_no_bool)

    @model_validator(mode="after")
    def _consistent(self) -> "Primary":
        _reject_bool(self.value, "primary.value")
        if self.status in NO_VALUE and self.value is not None:
            raise ValueError(f"primary.value must be null when status is {self.status}")
        if self.status not in NO_VALUE and self.value is None:
            raise ValueError(f"primary.value is null but status is {self.status}; use pending or unavailable")
        expected_unit = PRIMARY_UNITS.get(self.name)
        if expected_unit and self.unit != expected_unit:
            raise ValueError(f"primary.unit for {self.name} must be {expected_unit!r}, got {self.unit!r}")
        return self


class Secondary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: Number | None
    unit: Literal["percent"]
    status: Status
    operator: Literal["<=", ">="]
    limit: Number
    meets_limit: bool | None
    numerator: int | None = Field(default=None, ge=0)
    denominator: int | None = Field(default=None, ge=0)

    _numbers = field_validator("value", "limit", "numerator", "denominator", mode="before")(_no_bool)

    @model_validator(mode="after")
    def _consistent(self) -> "Secondary":
        _reject_bool(self.value, "secondary.value")
        _reject_bool(self.limit, "secondary.limit")
        if self.status in NO_VALUE and self.value is not None:
            raise ValueError(f"secondary.value must be null when status is {self.status}")
        if self.status not in NO_VALUE and self.value is None:
            raise ValueError(f"secondary.value is null but status is {self.status}; use pending or unavailable")
        if self.value is None:
            if self.meets_limit is not None:
                raise ValueError("secondary.meets_limit must be null when the value is null")
            return self
        if not 0 <= self.value <= 100:
            raise ValueError(f"secondary.value {self.value} is not a percentage between 0 and 100")
        if self.status == "confirmed" and self.meets_limit is None:
            raise ValueError("secondary.meets_limit must be true or false when the value is confirmed")
        if self.meets_limit is not None:
            actual = passes(float(self.value), self.operator, float(self.limit))
            if self.meets_limit != actual:
                raise ValueError(
                    f"secondary.meets_limit is {self.meets_limit} but {self.value} {self.operator} "
                    f"{self.limit} is {actual}")
        if self.numerator is not None and self.denominator:
            implied = 100.0 * self.numerator / self.denominator
            if abs(implied - float(self.value)) > 0.01:
                raise ValueError(f"secondary.value {self.value} does not match "
                                 f"{self.numerator}/{self.denominator} = {implied:.2f}%")
        return self


class ProjectedSecondary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    unit: Literal["percent"]
    value: Number | None
    status: Literal["projected"]
    operator: Literal["<=", ">="]
    limit: Number
    meets_limit: bool | None
    basis: str


class WorstCase(BaseModel):
    """Bound on a pending secondary from a stated fixed cohort (unresolved events counted against)."""
    model_config = ConfigDict(extra="forbid")
    value: Number
    best_case_value: Number
    unit: Literal["percent"]
    meets_limit: bool
    method: str


class Projection(BaseModel):
    """Forecast for a signed block or fixed booking (output_json.md: status "projected")."""
    model_config = ConfigDict(extra="forbid")
    budget_usd: Number = Field(ge=0)
    qualifying_outcomes: int = Field(ge=0)
    method: str
    primary: Primary
    secondary: ProjectedSecondary | None = None

    @model_validator(mode="after")
    def _projected(self) -> "Projection":
        if self.primary.status not in ("projected", "unavailable"):
            raise ValueError("projection.primary.status must be 'projected' (or 'unavailable')")
        return self


class MetricEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str = Field(pattern=r"^ad_\d+$")
    scope: ScopeRef
    spend_usd: Number | None = Field(default=None, ge=0)
    qualifying_outcomes: int | None = Field(default=None, ge=0)
    primary: Primary
    secondary: Secondary
    projection: Projection | None = None
    worst_case: WorstCase | None = None

    _numbers = field_validator("spend_usd", "qualifying_outcomes", mode="before")(_no_bool)

    @model_validator(mode="after")
    def _consistent(self) -> "MetricEntry":
        _reject_bool(self.spend_usd, "spend_usd")
        p = self.primary
        if (p.name == "cost_per_outcome" and p.status == "confirmed"
                and self.spend_usd is not None and self.qualifying_outcomes):
            implied = float(self.spend_usd) / self.qualifying_outcomes
            if abs(implied - float(p.value)) > 0.01:
                raise ValueError(f"primary.value {p.value} does not match spend_usd/qualifying_outcomes "
                                 f"= {implied:.2f}")
        if p.name == "cost_per_outcome" and self.qualifying_outcomes == 0 and p.status == "confirmed":
            raise ValueError("cost per outcome with 0 qualifying outcomes must be null and unavailable")
        if (p.name == "max_confirmed_outcomes" and p.status == "confirmed"
                and self.qualifying_outcomes is not None and p.value != self.qualifying_outcomes):
            raise ValueError(f"primary.value {p.value} differs from qualifying_outcomes {self.qualifying_outcomes}")
        return self

    @property
    def key(self) -> tuple[str, str]:
        return (self.scope.scope_id, self.ad_variant_id)


def _label(raw: Any, index: int) -> str:
    if isinstance(raw, dict):
        scope = (raw.get("scope") or {}).get("scope_id") if isinstance(raw.get("scope"), dict) else None
        return f"decision_metrics[{index}] ({raw.get('ad_variant_id')}, {scope})"
    return f"decision_metrics[{index}]"


def parse_json_array(cell: str | list, column: str) -> tuple[list | None, list[str]]:
    if isinstance(cell, list):
        return cell, []
    try:
        value = json.loads(cell)
    except (TypeError, json.JSONDecodeError) as error:
        return None, [f"{column} is not valid JSON: {error}"]
    if not isinstance(value, list):
        return None, [f"{column} must be a JSON array, got {type(value).__name__}"]
    return value, []


def check_decision_metrics(cell: str | list, *, objective: str, secondary_metric: str,
                           operator: str, limit: float,
                           expected_pairs: set[tuple[str, str]] | None = None) -> list[str]:
    """Schema, internal consistency, request fields and pair coverage.

    expected_pairs: every (eligible scope, ad) pair with a delivery by the cutoff. The list
    must contain each exactly once, including scopes whose cap is 0, and nothing else.
    """
    entries, errors = parse_json_array(cell, "decision_metrics_json")
    if entries is None:
        return errors
    seen: dict[tuple[str, str], int] = {}
    for index, raw in enumerate(entries):
        where = _label(raw, index)
        try:
            entry = MetricEntry.model_validate(raw)
        except ValidationError as error:
            for item in error.errors():
                loc = ".".join(str(p) for p in item["loc"]) or "entry"
                errors.append(f"{where} {loc}: {item['msg']}")
            continue
        if entry.primary.name != objective:
            errors.append(f"{where} primary.name is {entry.primary.name!r}, the request objective is {objective!r}")
        if entry.secondary.name != secondary_metric:
            errors.append(f"{where} secondary.name is {entry.secondary.name!r}, "
                          f"the request metric is {secondary_metric!r}")
        if entry.secondary.operator != operator:
            errors.append(f"{where} secondary.operator is {entry.secondary.operator!r}, the request says {operator!r}")
        if abs(float(entry.secondary.limit) - float(limit)) > 1e-9:
            errors.append(f"{where} secondary.limit is {entry.secondary.limit}, the request says {limit:g}")
        if entry.key in seen:
            errors.append(f"{where} repeats the pair listed at decision_metrics[{seen[entry.key]}]")
        seen.setdefault(entry.key, index)
    if expected_pairs is not None:
        for scope_id, ad_id in sorted(expected_pairs - set(seen)):
            errors.append(f"decision_metrics is missing ({ad_id}, {scope_id}): an eligible scope "
                          f"with a delivery by the cutoff must be listed, even with a cap of 0")
        for scope_id, ad_id in sorted(set(seen) - expected_pairs):
            errors.append(f"decision_metrics lists ({ad_id}, {scope_id}), which is not an eligible "
                          f"scope with a delivery by the cutoff")
    return errors


def compare_with_engine(cell: str | list, engine_entries: list[dict[str, Any]]) -> list[str]:
    """Differences between submitted metrics and the deterministic recomputation."""
    entries, errors = parse_json_array(cell, "decision_metrics_json")
    if entries is None:
        return errors
    expected = {(e["scope"]["scope_id"], e["ad_variant_id"]): e for e in engine_entries}
    for index, raw in enumerate(entries):
        try:
            key = (raw["scope"]["scope_id"], raw["ad_variant_id"])
        except (KeyError, TypeError):
            continue
        exp = expected.get(key)
        if exp is None:
            continue
        for block in ("primary", "secondary"):
            for name in ("value", "status") + (("meets_limit",) if block == "secondary" else ()):
                got, want = (raw.get(block) or {}).get(name), exp[block][name]
                if isinstance(want, float) and isinstance(got, (int, float)) and not isinstance(got, bool):
                    same = abs(float(got) - want) <= 0.005
                else:
                    same = got == want
                if not same:
                    errors.append(f"{_label(raw, index)} {block}.{name} is {got!r}; the records at the "
                                  f"cutoff give {want!r}")
        for name in ("spend_usd", "qualifying_outcomes"):
            if name in raw and raw[name] != exp[name] and not (
                    isinstance(raw[name], (int, float)) and exp[name] is not None
                    and abs(float(raw[name]) - float(exp[name])) <= 0.005):
                errors.append(f"{_label(raw, index)} {name} is {raw[name]!r}; the records give {exp[name]!r}")
    return errors


def check_allocations(cell: str | list, unallocated: Any, *, budget_usd: float,
                      metrics: list[dict[str, Any]], eligible_scopes: dict[str, float | None],
                      ad_limits: dict[tuple[str, str], float]) -> list[str]:
    """Money and eligibility invariants from docs/KE-HOACH.md section 3.

    - allocations + unallocated == budget, exactly; no negative amounts
    - only eligible scopes; at most the scope cap per scope and the ad limit per pair
    - a funded pair must be in decision_metrics with a confirmed primary value and a
      confirmed secondary that meets the limit
    """
    rows, errors = parse_json_array(cell, "allocations_json")
    if rows is None:
        return errors
    try:
        unallocated_value = float(unallocated)
    except (TypeError, ValueError):
        return errors + [f"unallocated_budget_usd {unallocated!r} is not a number"]
    if isinstance(unallocated, bool) or unallocated_value < 0:
        errors.append(f"unallocated_budget_usd {unallocated!r} must be a number of at least 0")

    by_pair = {(m["scope"]["scope_id"], m["ad_variant_id"]): m for m in metrics
               if isinstance(m, dict) and isinstance(m.get("scope"), dict)}
    total = 0.0
    per_scope: dict[str, float] = {}
    seen = set()
    for index, row in enumerate(rows):
        where = f"allocations[{index}]"
        if not isinstance(row, dict) or set(row) != {"ad_variant_id", "scope", "allocation_usd"}:
            errors.append(f"{where} must have exactly ad_variant_id, scope and allocation_usd")
            continue
        scope_id = (row["scope"] or {}).get("scope_id") if isinstance(row["scope"], dict) else None
        ad_id, amount = row["ad_variant_id"], row["allocation_usd"]
        where = f"allocations[{index}] ({ad_id}, {scope_id})"
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount <= 0:
            errors.append(f"{where} allocation_usd must be a positive number, got {amount!r}")
            continue
        if (scope_id, ad_id) in seen:
            errors.append(f"{where} is listed twice")
        seen.add((scope_id, ad_id))
        total += amount
        per_scope[scope_id] = per_scope.get(scope_id, 0.0) + amount
        if scope_id not in eligible_scopes:
            errors.append(f"{where} funds a scope that is not eligible for this case")
            continue
        limit = ad_limits.get((scope_id, ad_id))
        if limit is not None and amount > limit + 1e-9:
            errors.append(f"{where} allocation {amount:g} exceeds the ad limit {limit:g}")
        metric = by_pair.get((scope_id, ad_id))
        if metric is None:
            errors.append(f"{where} is funded but missing from decision_metrics_json")
            continue
        p, s = metric.get("primary") or {}, metric.get("secondary") or {}
        if p.get("status") != "confirmed" or p.get("value") is None:
            errors.append(f"{where} is funded but its primary metric is {p.get('status')}")
        projected = ((metric.get("projection") or {}).get("secondary") or {}).get("meets_limit") is True \
            and (metric.get("projection") or {}).get("budget_usd") == amount
        bounded = s.get("status") == "pending" and (metric.get("worst_case") or {}).get("meets_limit") is True
        if not (s.get("status") == "confirmed" and s.get("meets_limit") is True) and not projected and not bounded:
            errors.append(f"{where} is funded but its secondary metric is {s.get('status')} "
                          f"with meets_limit {s.get('meets_limit')}")
    for scope_id, spent in per_scope.items():
        cap = eligible_scopes.get(scope_id)
        if cap is not None and spent > cap + 1e-9:
            errors.append(f"scope {scope_id} receives {spent:g} in total, above its cap of {cap:g}")
    if abs(total + unallocated_value - budget_usd) > 1e-6:
        errors.append(f"allocations {total:g} + unallocated {unallocated_value:g} = "
                      f"{total + unallocated_value:g}, but the budget is {budget_usd:g}")
    return errors
