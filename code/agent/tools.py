"""Tool schemas for the model, the dispatcher, and the deterministic fallback row."""

from __future__ import annotations

import json
import re

from typing import Any

from pydantic import ValidationError

from agent import gate
from agent.retrieval import (CaseContext, get_ab_tests, get_ad_limits, get_case, get_performance, get_scopes,
                             get_placement_review, get_video_segments, inspect_creative, normalize_text,
                             quote_found)
from engine.allocate import CaseRules, allocate_case
from engine.pricing import ABTestSpec, price_test


def _fn(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


TOOL_SCHEMAS = [
    _fn("get_case", "The request (question, budget, objective, success event, secondary limit, cutoff) and the "
                    "campaign brief."),
    _fn("get_scopes", "The case's scopes: targeting dimensions, eligible flag and scope spend cap."),
    _fn("get_performance",
        "Per (scope, ad) pair visible at the cutoff: deliveries, spend, qualifying outcomes, primary and secondary "
        "metrics with report IDs, funnel counts, replaced reports. Eligible scopes by default.",
        {"include_ineligible_scopes": {"type": "boolean",
                                       "description": "Also list pairs in this case's ineligible scopes (never fundable)."},
         "include_ids": {"type": "array", "items": {"type": "string"},
                         "description": "delivery_N or ad_N to look up as a benchmark, including peer ads (never fundable)."}}),
    _fn("get_ad_limits", "Ad spend limits for the case's scopes with their verbatim reason text and whether each is "
                         "in force at the cutoff."),
    _fn("get_ab_tests", "Completed A/B comparisons touching the case's deliveries, with arms, what changed, what was "
                        "held fixed, and pooled metrics per arm."),
    _fn("get_video_segments", "Video segment engagement for the case's deliveries (window bounds from the start of "
                              "the original video, retention, CTA clicks)."),
    _fn("inspect_creative", "Ad copy, CTA and the cached creative card (on-screen text, objects, counts, per-segment "
                            "and per-second video description) for up to 12 ads.",
        {"ad_ids": {"type": "array", "items": {"type": "string"}},
         "detail": {"type": "string", "enum": ["full", "summary"]}}, ["ad_ids"]),
    _fn("get_placement_review",
        "For placement, creative, CTA, copy, crop or footage conditions: the limit rows (in force, superseded, "
        "future), the question's requirement sentences, and per eligible ad its copy, CTA, media files, creative "
        "card facts and, for video, the window that actually played in each delivery with per-second notes."),
    _fn("allocate", "Run the deterministic allocator with the case rules you extracted. Returns the funded "
                    "placements, unallocated budget, a decision per candidate, and the evidence to cite.",
        {"case_rules": {"type": "object", "description": "Rules from the question, brief and reason texts, each with "
                                                         "its verbatim quote. Omit fields that do not apply."}},
        ["case_rules"]),
    _fn("price_test", "Deterministic cost and timing of a proposed A/B test from the terms you extracted.",
        {"test_spec": {"type": "object"}}, ["test_spec"]),
    _fn("submit_plan", "Submit the final plan. Allocations and metrics come from your latest allocate call. The gate "
                       "checks everything and returns errors to fix, or accepts.",
        {"plan": {"type": "object", "properties": {
            "creative_recommendations": {"type": "array", "items": {"type": "object"}},
            "comparisons": {"type": "array", "items": {"type": "object"}},
            "evidence_refs": {"type": "array", "items": {"type": "object"}},
            "rationale": {"type": "string"}},
            "required": ["creative_recommendations", "comparisons", "evidence_refs", "rationale"]}},
        ["plan"]),
]


CONDITION_WORDS = ("requir", "must", "approv", "review", "only", "not allowed", "cannot", "can't", "hard stop",
                   "sign-off", "signed", "condition", "reject", "fail", "prohibit", "may not", "needs", "need to",
                   "can use", "rule", "check", "correct", "exclud", "allowed", "display", "should", "unless",
                   "cleared", "permit", "eligible to run", "no other", "in full", "locked")


# An exclusion quoted from the question must name what the ad shows or says, not only a condition word:
# "Use the approved ... reports" is about evidence, not placement.
CREATIVE_WORDS = ("creative", "image", "photo", "picture", "artwork", "render", "crop", "copy", "wording", "caption",
                  "cta", "call to action", "headline", "line", "text", "video", "footage", "frame", "scene", "clip",
                  "shot", "placement", "storefront", "logo", "colour", "color", "edition", "language", "gallery",
                  "carousel", "asset", "media", "version", "variant", "display", "show", "visible", "address",
                  "name", "label", "packag", "product", "sku", "trim", "model", "flavour", "flavor", "cup", "unit",
                  "market", "store", "parlour", "dealer", "played", "opening", "sign-off", "signed", "cleared")


def rule_quote_problems(ctx: CaseContext, rules: CaseRules) -> list[str]:
    """Every extracted rule must quote the case text verbatim; exclusions must quote a condition."""
    problems = []
    for name, value in rules:
        items = value if isinstance(value, list) else [value]
        for i, item in enumerate(items):
            quote = getattr(item, "quote", None)
            if quote is None:
                continue
            where = f"{name}[{i}]" if isinstance(value, list) else name
            if not quote_found(ctx, quote):
                problems.append(f"{where}: quote {quote[:120]!r} is not in the question, brief, ad_limits reasons, "
                                "measurement definitions or ad copy of this case")
            elif name == "exclusions" and not quote_found(ctx, quote, limits_only=True) \
                    and not (any(w in normalize_text(quote) for w in CONDITION_WORDS)
                             and any(w in normalize_text(quote) for w in CREATIVE_WORDS)):
                problems.append(f"{where}: quote {quote[:120]!r} states no placement or creative condition; an "
                                "exclusion is for an ad that fails a requirement on what it shows or says (from "
                                "ad_limits or a stated requirement). Metric status such as a pending report is "
                                "handled by the allocator: do not exclude for it")
            for j, block in enumerate(getattr(item, "blocks", []) or []):
                if not quote_found(ctx, block.quote):
                    problems.append(f"{where}.blocks[{j}]: quote {block.quote[:120]!r} is not in the case text")
    return problems


def as_object(value: Any, name: str) -> tuple[dict[str, Any] | None, str | None]:
    """Tool arguments some models send as JSON strings: decode the leading object, ignore stray closing
    brackets, and explain a broken string with the text around the error."""
    if value is None:
        return {}, None
    if isinstance(value, dict):
        return value, None
    if not isinstance(value, str):
        return None, f"{name} must be a JSON object"
    text = value.strip()
    try:
        obj, end = json.JSONDecoder().raw_decode(text)
        # A brace closed too early ("...}}, \"evidence_refs\": [...]}"): drop that brace and decode again.
        for _ in range(3):
            if not text[end:].lstrip().startswith(",") or text[end - 1] != "}":
                break
            text = text[:end - 1] + text[end:]
            obj, end = json.JSONDecoder().raw_decode(text)
    except ValueError as error:
        pos = getattr(error, "pos", 0) or 0
        return None, (f"{name} is a string that is not valid JSON ({error.msg} at char {pos}, near "
                      f"{text[max(0, pos - 60):pos + 20]!r}). Send {name} as a JSON object, not a string, and "
                      f"escape any double quotes inside text values.")
    if text[end:].strip(" \n]}"):
        return None, f"{name} has unexpected text after the object: {text[end:end + 40]!r}"
    if not isinstance(obj, dict):
        return None, f"{name} must be a JSON object"
    return obj, None


ARM_LABEL = re.compile(r"^\s*(arm_\d+)\b")


def normalize_arms(plan: dict[str, Any]) -> dict[str, Any]:
    """An analyzed comparison's arms written as 'arm_01 (ad_200, delivery_1978)' keep only the arm ID.
    The gate still checks the IDs against the recorded test."""
    comps = plan.get("comparisons")
    if not isinstance(comps, list):
        return plan
    fixed = []
    for comp in comps:
        if isinstance(comp, dict) and comp.get("status") == "analyzed" and isinstance(comp.get("arms"), list):
            ids = [ARM_LABEL.match(a).group(1) if isinstance(a, str) and ARM_LABEL.match(a) else a
                   for a in comp["arms"]]
            comp = {**comp, "arms": ids}
        fixed.append(comp)
    return {**plan, "comparisons": fixed}


def market_exclusion_problems(ctx: CaseContext, rules: CaseRules) -> list[str]:
    """An exclusion under a "<market> wording and storefront creative" condition may not drop an ad whose
    copy and storefront asset are for that market (get_placement_review's wording_and_storefront_check)."""
    excluded = [e for e in rules.exclusions or [] if "wording and storefront" in normalize_text(e.quote)]
    if not excluded:
        return []
    from agent.retrieval import get_placement_review
    checks = {a["ad_id"]: a.get("wording_and_storefront_check") for a in get_placement_review(ctx)["ads"]}
    return [f"exclusions: {e.ad_id} meets the condition (copy names {checks[e.ad_id]['market']} and its storefront "
            f"asset is for that market); an address printed in the artwork is not part of this condition. Do not "
            f"exclude it" for e in excluded if (checks.get(e.ad_id) or {}).get("meets")]


def _allocate(ctx: CaseContext, args: dict[str, Any]) -> dict[str, Any]:
    raw, problem = as_object(args.get("case_rules"), "case_rules")
    if problem:
        return {"error": "case_rules are not valid", "details": problem}
    raw = dict(raw)
    raw.update({"case_id": ctx.request.case_id})
    try:
        rules = CaseRules.from_request(ctx.request, raw)
    except (ValidationError, ValueError) as error:
        return {"error": "case_rules are not valid", "details": str(error)[:2000]}
    problems = rule_quote_problems(ctx, rules) + market_exclusion_problems(ctx, rules)
    if problems:
        return {"error": "case_rules rejected; nothing was allocated", "details": problems,
                "instruction": "Quote the exact sentence from the case text, or drop the rule."}
    result = allocate_case(ctx.store, ctx.request, rules)
    ctx.last_allocation, ctx.last_rules = result, rules
    return result.for_agent()


def _price(ctx: CaseContext, args: dict[str, Any]) -> dict[str, Any]:
    if ctx.last_allocation is None:
        return {"error": "call allocate first: available_for_test_usd is the budget left after the rollout"}
    try:
        spec_raw, problem = as_object(args.get("test_spec"), "test_spec")
        if problem:
            return {"error": "test_spec is not valid", "details": problem}
        spec = ABTestSpec.model_validate(spec_raw)
    except ValidationError as error:
        return {"error": "test_spec is not valid", "details": str(error)[:2000]}
    missing = [q[:120] for q in spec.quotes if not quote_found(ctx, q)]
    if missing:
        return {"error": "test_spec quotes are not in the case text", "details": missing,
                "instruction": "Quote the exact sentences the prices and dates come from."}
    priced = price_test(spec, ctx.last_allocation.unallocated_budget_usd)
    ctx.priced_tests.append(priced)
    return priced


def _submit(ctx: CaseContext, args: dict[str, Any]) -> dict[str, Any]:
    plan, problem = as_object(args.get("plan", args), "plan")
    if problem:
        return {"accepted": False, "errors": [problem],
                "instruction": "Call submit_plan again with plan as a JSON object."}
    plan = normalize_arms(plan)
    errors = gate.check_plan(ctx, plan)
    if errors:
        return {"accepted": False, "errors": errors[:25],
                "instruction": "Fix every error and call submit_plan again with the whole plan."}
    return {"accepted": True, "row": gate.to_row(ctx, plan)}


def call_tool(ctx: CaseContext, name: str, args: dict[str, Any]) -> dict[str, Any]:
    try:
        if name == "get_case":
            return get_case(ctx)
        if name == "get_scopes":
            return get_scopes(ctx)
        if name == "get_performance":
            return get_performance(ctx, bool(args.get("include_ineligible_scopes")), args.get("include_ids") or [])
        if name == "get_ad_limits":
            return get_ad_limits(ctx)
        if name == "get_ab_tests":
            return get_ab_tests(ctx)
        if name == "get_video_segments":
            return get_video_segments(ctx)
        if name == "get_placement_review":
            return get_placement_review(ctx)
        if name == "inspect_creative":
            return inspect_creative(ctx, list(args.get("ad_ids") or []), args.get("detail") or "full")
        if name == "allocate":
            return _allocate(ctx, args)
        if name == "price_test":
            return _price(ctx, args)
        if name == "submit_plan":
            return _submit(ctx, args)
        return {"error": f"unknown tool {name!r}"}
    except Exception as error:  # noqa: BLE001 - report tool failures to the model
        return {"error": f"{type(error).__name__}: {str(error)[:500]}"}


def baseline_row(ctx: CaseContext, reason: str = "") -> dict[str, str]:
    """The deterministic fallback: baseline rules, cited reports, no creative or test advice."""
    rules = CaseRules.from_request(ctx.request)
    problems = rule_quote_problems(ctx, rules) + market_exclusion_problems(ctx, rules)
    if problems:
        return {"error": "case_rules rejected; nothing was allocated", "details": problems,
                "instruction": "Quote the exact sentence from the case text, or drop the rule."}
    result = allocate_case(ctx.store, ctx.request, rules)
    ctx.last_allocation, ctx.last_rules = result, rules
    r = ctx.request
    refs = [{"source_id": r.case_id, "detail": f"Budget ${r.budget_usd:g}, objective {r.objective}, "
                                                f"{r.secondary_metric} {r.secondary_operator} {r.secondary_limit_pct:g}%, "
                                                f"cutoff {r.as_of}."}]
    for m in result.metrics:
        for rid in m.outcome_report_ids:
            refs.append({"source_id": rid, "detail": f"{m.ad_id} in {m.scope_id}: {m.qualifying_outcomes} "
                                                      f"qualifying outcomes ({m.outcome_status}) on ${m.spend_usd:g} spend."})
        for rid in m.secondary_report_ids:
            value = f"{m.numerator} of {m.denominator}" if m.numerator is not None else m.secondary_status
            refs.append({"source_id": rid, "detail": f"{m.ad_id} in {m.scope_id}: {m.secondary_name} {value}."})
    for limit_id in result.applied_limit_ids:
        refs.append({"source_id": limit_id, "detail": "Ad spend limit in force at the cutoff."})
    funded = ", ".join(f"{a['ad_variant_id']} in {a['scope']['scope_id']} ${a['allocation_usd']}"
                       for a in result.allocations) or "nothing"
    rationale = (f"Funded {funded} by {r.objective.replace('_', ' ')} among eligible placements whose "
                 f"{r.secondary_metric.replace('_', ' ')} is confirmed and {r.secondary_operator} "
                 f"{r.secondary_limit_pct:g}% at the {r.as_of} cutoff, within scope caps and ad limits. "
                 f"${result.unallocated_budget_usd} stays unallocated until more results settle.")
    plan = {"creative_recommendations": [], "comparisons": [], "evidence_refs": refs, "rationale": rationale}
    return gate.to_row(ctx, plan)
