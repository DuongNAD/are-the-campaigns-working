"""The submit gate: deterministic checks on a whole plan before it can become an output row.

docs/KE-HOACH.md section 3:
- allocations, unallocated and decision_metrics come from the deterministic allocator, and
  are re-checked here (schema, pair coverage, money identity, eligibility, caps)
- every source_id in evidence_refs_json (and in creative recommendations) must exist in the
  dataset and be dated on or before as_of (store.source_date)
- comparisons_json: analyzed tests must use recorded comparison and arm IDs visible by the
  cutoff; proposed tests need a null comparison ID and a decision rule; any pricing fields
  must equal a price_test result
- on failure the agent gets this error list and may fix it twice; then the case falls back
  to the baseline plan and is flagged in the trace
"""

from __future__ import annotations

import json
import re
from typing import Any

from checks.decision_metrics import check_allocations, check_decision_metrics
from agent.retrieval import ab_test_evidence
from engine.allocate import verify_rules

ID_PATTERN = re.compile(r"^(case|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test|arm|video-segment)_\d+$")
STRING_LISTS = ("arms", "varied", "held_fixed")


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and value != [] and all(isinstance(v, str) and v.strip() for v in value)


def check_evidence_id(ctx, source_id: Any, where: str) -> list[str]:
    if not isinstance(source_id, str) or not ID_PATTERN.match(source_id):
        return [f"{where}: source_id {source_id!r} is not a dataset ID such as outcome-report_12 or scope_40"]
    if source_id.startswith("case_"):
        if source_id != ctx.request.case_id:
            return [f"{where}: {source_id} is another case; cite only {ctx.request.case_id}"]
        return []
    exists, date = ctx.store.source_date(source_id)
    if not exists:
        return [f"{where}: {source_id} does not exist in the dataset"]
    if date is not None and date > ctx.as_of:
        return [f"{where}: {source_id} is dated {date}, after the cutoff {ctx.as_of}; remove it"]
    return []


def check_evidence(ctx, refs: Any) -> list[str]:
    if not isinstance(refs, list) or not refs:
        return ["evidence_refs must be a non-empty list of {source_id, detail}"]
    errors = []
    for i, ref in enumerate(refs):
        where = f"evidence_refs[{i}]"
        if not isinstance(ref, dict) or set(ref) - {"source_id", "detail"} or "source_id" not in ref:
            errors.append(f"{where} must be an object with exactly source_id and detail")
            continue
        if not isinstance(ref.get("detail"), str) or not ref["detail"].strip():
            errors.append(f"{where} ({ref.get('source_id')}): detail must say what the source supports")
        errors += check_evidence_id(ctx, ref["source_id"], where)
    cited = {r.get("source_id") for r in refs if isinstance(r, dict)}
    if ctx.request.case_id not in cited:
        errors.append(f"evidence_refs must cite {ctx.request.case_id} for the budget, objective and limit")
    result = ctx.last_allocation
    if result is not None:
        for alloc in result.allocations:
            key = (alloc["scope"]["scope_id"], alloc["ad_variant_id"])
            metric = next((m for m in result.metrics if m.key == key), None)
            needed = (metric.outcome_report_ids + metric.secondary_report_ids) if metric else []
            missing = [i for i in needed if i not in cited]
            if missing:
                errors.append(f"evidence_refs must cite the reports behind the funded pair "
                              f"({key[1]}, {key[0]}): add {', '.join(missing)}")
    return errors


def check_creative(ctx, recs: Any) -> list[str]:
    if not isinstance(recs, list):
        return ["creative_recommendations must be a list (use [] when there are none)"]
    errors = []
    allowed = {"ad_variant_id", "element", "proposed_change", "reference", "reason", "source_id"}
    for i, rec in enumerate(recs):
        where = f"creative_recommendations[{i}]"
        if not isinstance(rec, dict):
            errors.append(f"{where} must be an object")
            continue
        extra = set(rec) - allowed
        if extra:
            errors.append(f"{where} has unknown fields {sorted(extra)}; allowed: {sorted(allowed)}")
        for name in ("element", "proposed_change"):
            if not isinstance(rec.get(name), str) or not rec[name].strip():
                errors.append(f"{where}.{name} must be a non-empty string")
        ad_id = rec.get("ad_variant_id")
        if ad_id is not None and (not isinstance(ad_id, str) or not ctx.store.ads([ad_id])):
            errors.append(f"{where}.ad_variant_id {ad_id!r} is not a known ad (use null for a new idea)")
        source_id = rec.get("source_id")
        if source_id is not None:
            errors += check_evidence_id(ctx, source_id, f"{where}.source_id")
        owner = _ad_behind(ctx, source_id) if isinstance(source_id, str) else None
        if owner is not None and ad_id != owner:
            errors.append(f"{where}: source {source_id} belongs to {owner}, so ad_variant_id must be {owner!r}, not {ad_id!r}")
    return errors


def _ad_behind(ctx, source_id: str) -> str | None:
    """The ad an ad-level record belongs to (video segment, delivery or ad), if any."""
    if source_id.startswith("ad_"):
        return source_id
    if source_id.startswith("video-segment_"):
        rows = ctx.store._rows("SELECT d.ad_id FROM video_segment_metrics.video_segment_metrics v JOIN "
                               "delivery_report.delivery_report d USING (delivery_id) WHERE v.segment_report_id = ?",
                               (source_id,))
    elif source_id.startswith("delivery_"):
        rows = ctx.store._rows("SELECT ad_id FROM delivery_report.delivery_report WHERE delivery_id = ?", (source_id,))
    else:
        return None
    return rows[0]["ad_id"] if rows else None


def check_comparisons(ctx, comparisons: Any) -> list[str]:
    if not isinstance(comparisons, list):
        return ["comparisons must be a list (use [] when there are none)"]
    errors = []
    unallocated = ctx.last_allocation.unallocated_budget_usd if ctx.last_allocation else None
    for i, comp in enumerate(comparisons):
        where = f"comparisons[{i}]"
        if not isinstance(comp, dict):
            errors.append(f"{where} must be an object")
            continue
        for name in STRING_LISTS:
            if not _is_str_list(comp.get(name)):
                errors.append(f"{where}.{name} must be a non-empty list of strings")
        status = comp.get("status")
        if status == "analyzed":
            cid = comp.get("comparison_id")
            rows = ctx.store._rows("SELECT arm_id, reported_on FROM ab_tests.ab_tests WHERE comparison_id = ?",
                                   (cid,)) if isinstance(cid, str) else []
            if not rows:
                errors.append(f"{where}.comparison_id {cid!r} is not a recorded comparison. 'analyzed' is only "
                              "for an ab-test_N returned by get_ab_tests; for a test you design use status "
                              "'proposed' with comparison_id null; put an observational comparison of "
                              "deliveries in the rationale instead")
            elif max(r["reported_on"] for r in rows) > ctx.as_of:
                errors.append(f"{where}: {cid} is reported after the cutoff {ctx.as_of}")
            else:
                known = {r["arm_id"] for r in rows}
                bad = [a for a in comp.get("arms") or [] if a not in known]
                if bad:
                    errors.append(f"{where}.arms must be the recorded arm IDs {sorted(known)}, not {bad}")
            if not isinstance(comp.get("finding"), str) or not comp["finding"].strip():
                errors.append(f"{where}: an analyzed comparison needs a finding")
        elif status == "proposed":
            if comp.get("comparison_id") is not None:
                errors.append(f"{where}: a proposed comparison must have comparison_id null")
            if not isinstance(comp.get("decision_rule"), str) or not comp["decision_rule"].strip():
                errors.append(f"{where}: a proposed comparison needs a decision_rule")
            errors += _check_pricing(ctx, comp, where, unallocated)
        else:
            errors.append(f"{where}.status must be 'analyzed' or 'proposed', got {status!r}")
    return errors


def _check_pricing(ctx, comp: dict, where: str, unallocated) -> list[str]:
    fields = ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline")
    if not any(f in comp for f in fields):
        return []
    priced = next((p for p in reversed(ctx.priced_tests)
                   if p.get("estimated_cost_usd") == comp.get("estimated_cost_usd")), None)
    if priced is None:
        return [f"{where}: pricing fields must come from a price_test call; call price_test and copy its result"]
    errors = []
    for name in fields:
        if name in priced and comp.get(name) != priced[name]:
            errors.append(f"{where}.{name} is {comp.get(name)!r}; price_test gave {priced[name]!r}")
    if "fits_deadline" in comp and "fits_deadline" not in priced:
        errors.append(f"{where}: fits_deadline is only for a request that gives a deadline for the result")
    if unallocated is not None and comp.get("available_for_test_usd") not in (None, unallocated):
        errors.append(f"{where}.available_for_test_usd must equal unallocated_budget_usd {unallocated}")
    return errors


def check_plan(ctx, plan: dict[str, Any]) -> list[str]:
    """All checks for submit_plan. Returns plain-sentence errors; empty means accepted."""
    if ctx.last_allocation is None:
        return ["call allocate before submit_plan; the allocations come from the allocator"]
    request, result = ctx.request, ctx.last_allocation
    metrics = [m.to_json() for m in result.metrics]
    eligible = {s["scope_id"]: s["max_spend_usd"] for s in ctx.case_scopes() if s["eligible"] == 1}
    pairs = {(d["scope_id"], d["ad_id"]) for d in ctx.store.deliveries(list(eligible), ctx.as_of)}
    errors = check_decision_metrics(metrics, objective=request.objective, secondary_metric=request.secondary_metric,
                                    operator=request.secondary_operator, limit=request.secondary_limit_pct,
                                    expected_pairs=pairs)
    errors += check_allocations(result.allocations, result.unallocated_budget_usd, budget_usd=request.budget_usd,
                                metrics=metrics, eligible_scopes=eligible,
                                ad_limits=result.effective_ad_limits)
    if ctx.last_rules is not None:
        errors += verify_rules(result, ctx.last_rules)
    errors += check_creative(ctx, plan.get("creative_recommendations"))
    errors += check_comparisons(ctx, plan.get("comparisons"))
    errors += check_evidence(ctx, plan.get("evidence_refs"))
    cited = {r.get("source_id") for r in plan.get("evidence_refs") or [] if isinstance(r, dict)}
    for ref_holder in plan.get("creative_recommendations") or []:
        if isinstance(ref_holder, dict) and ref_holder.get("source_id"):
            if ref_holder["source_id"] not in cited:
                errors.append(f"creative source {ref_holder['source_id']} must also be listed in evidence_refs")
    for comp in plan.get("comparisons") or []:
        if isinstance(comp, dict) and comp.get("status") == "analyzed" and isinstance(comp.get("comparison_id"), str):
            missing = [i for i in ab_test_evidence(ctx, comp["comparison_id"]) if i not in cited]
            if missing:
                errors.append(f"analyzed {comp['comparison_id']}: also cite the arm records {missing} in evidence_refs")
    rationale = plan.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string")
    elif len(rationale) > 1200:
        errors.append(f"rationale is {len(rationale)} characters; keep it under 1200")
    return errors


def complete_metric_evidence(ctx, refs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add the outcome and secondary reports behind every pair in decision_metrics that the plan left uncited.

    The gate only forces citations for funded pairs; a pair shown as excluded or unproven is still a claim
    in decision_metrics_json, so its reports are appended here with a factual detail (no model text)."""
    result = ctx.last_allocation
    cited = {r.get("source_id") for r in refs if isinstance(r, dict)}
    out = list(refs)
    for m in result.metrics if result is not None else []:
        for kind, ids in (("primary metric", m.outcome_report_ids), ("secondary metric", m.secondary_report_ids)):
            for source_id in ids:
                if source_id not in cited:
                    cited.add(source_id)
                    out.append({"source_id": source_id,
                                "detail": f"{kind} of {m.ad_id} in {m.scope_id} as listed in decision_metrics"})
    return out


def to_row(ctx, plan: dict[str, Any]) -> dict[str, str]:
    result = ctx.last_allocation
    dump = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))  # noqa: E731
    return {
        "case_id": ctx.request.case_id,
        "allocations_json": dump(result.allocations),
        "unallocated_budget_usd": dump(result.unallocated_budget_usd),
        "decision_metrics_json": dump([m.to_json() for m in result.metrics]),
        "creative_recommendations_json": dump(plan.get("creative_recommendations") or []),
        "comparisons_json": dump(plan.get("comparisons") or []),
        "evidence_refs_json": dump(complete_metric_evidence(ctx, plan.get("evidence_refs") or [])),
        "rationale": plan["rationale"].strip(),
    }
