"""Read-only agent tools. Every result is filtered by the case's as_of in the data layer.

Tools (docs/KE-HOACH.md section 2): get_case, get_scopes, get_performance, get_ad_limits,
get_ab_tests, get_video_segments, inspect_creative. Each returns a JSON-ready dict and
records the IDs it returned, so the trace shows what evidence the agent actually saw.

Benchmark lookups: get_performance can return named deliveries or ads from ineligible or
peer scopes, flagged "fundable": false. The allocator never funds them.
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field
from typing import Any

from data.store import DataStore, Request
from engine.metrics import group_metrics, round2
from media.cards import load_card

SCOPE_DIMENSIONS = ("country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band")


@dataclass
class CaseContext:
    store: DataStore
    request: Request
    seen_ids: set[str] = field(default_factory=set)
    last_allocation: Any = None          # AllocationResult from the latest allocate call
    last_rules: Any = None               # CaseRules used for it
    priced_tests: list[dict[str, Any]] = field(default_factory=list)

    @property
    def as_of(self) -> str:
        return self.request.as_of

    def note(self, *ids: str | None) -> None:
        self.seen_ids.update(i for i in ids if i)

    def case_scopes(self) -> list[dict[str, Any]]:
        return self.store.scopes(self.request.case_id)

    def eligible_scope_ids(self) -> list[str]:
        return [s["scope_id"] for s in self.case_scopes() if s["eligible"] == 1]


def _metric_view(m, request: Request) -> dict[str, Any]:
    return {
        "spend_usd": round2(m.spend_usd),
        "qualifying_outcomes": m.qualifying_outcomes,
        "outcome_status": m.outcome_status,
        "outcome_report_ids": m.outcome_report_ids,
        "primary": {"name": m.primary_name, "value": m.primary_value, "status": m.primary_status},
        "secondary": {"name": m.secondary_name, "numerator": m.numerator, "denominator": m.denominator,
                      "value_pct": m.secondary_value, "status": m.secondary_status,
                      "operator": m.operator, "limit": m.limit, "meets_limit": m.meets_limit},
        "secondary_report_ids": m.secondary_report_ids,
        "pending_settles_on": m.pending_settles_on or None,
    }


def get_case(ctx: CaseContext) -> dict[str, Any]:
    r = ctx.request
    brief = ctx.store.brief(r.campaign_id)
    ctx.note(r.case_id)
    return {
        "case_id": r.case_id, "campaign_id": r.campaign_id, "question": r.question, "as_of": r.as_of,
        "decision_deadline": r.decision_deadline, "budget_usd": r.budget_usd, "objective": r.objective,
        "success_event": r.success_event, "outcome_value_usd": r.outcome_value_usd,
        "incentive_cost_usd": r.incentive_cost_usd, "secondary_metric": r.secondary_metric,
        "secondary_operator": r.secondary_operator, "secondary_limit_pct": r.secondary_limit_pct,
        "brief_file": brief[0] if brief else None,
        "brief": brief[1] if brief else None,
    }


def get_scopes(ctx: CaseContext) -> dict[str, Any]:
    scopes = []
    for s in ctx.case_scopes():
        ctx.note(s["scope_id"])
        scopes.append({"scope_id": s["scope_id"], "eligible": bool(s["eligible"]),
                       "max_spend_usd": s["max_spend_usd"],
                       **{k: s[k] for k in SCOPE_DIMENSIONS if s.get(k) is not None}})
    return {"note": "max_spend_usd null means the scope has no cap of its own. Only eligible scopes can be funded.",
            "scopes": scopes}


def _funnel(ctx: CaseContext, delivery_ids: list[str]) -> dict[str, Any]:
    """Latest funnel-stage count per event, and outcome reports replaced by later ones."""
    funnel: dict[str, dict[str, Any]] = {}
    history: dict[str, list[dict[str, Any]]] = {}
    for row in ctx.store.outcome_reports(delivery_ids, ctx.as_of):
        if row["stage"] == "funnel":
            funnel[row["event"]] = {"count": row["count"], "report_id": row["report_id"],
                                    "definition": row["measurement_definition"]}
        elif row["event"] == ctx.request.success_event:
            history.setdefault(row["delivery_id"], []).append(row)
    superseded = [{"report_id": r["report_id"], "delivery_id": d, "count": r["count"], "reported_on": r["reported_on"]}
                  for d, rows in history.items() for r in rows[:-1]]
    definitions = sorted({r["measurement_definition"] for rows in history.values() for r in rows
                          if r["measurement_definition"]})
    return {"funnel": funnel or None, "superseded_outcome_reports": superseded or None,
            "outcome_measurement_definitions": definitions or None}


def _delivery_view(d: dict[str, Any]) -> dict[str, Any]:
    return {k: d[k] for k in ("delivery_id", "delivery_date", "spend_usd", "impressions", "clicks",
                              "interactions", "video_starts") if d.get(k) is not None}


def _auxiliary_secondaries(ctx: CaseContext, delivery_ids: list[str]) -> list[dict[str, Any]] | None:
    """Secondary reports for these deliveries under metrics other than the request's own
    (an independent audit on the same delivery), latest per metric, published by the cutoff."""
    out = []
    for row in ctx.store.other_secondaries(delivery_ids, ctx.request.secondary_metric, ctx.as_of):
        ctx.note(row["report_id"])
        den = row["denominator"]
        out.append({"report_id": row["report_id"], "delivery_id": row["delivery_id"], "metric": row["metric"],
                    "numerator": row["numerator"], "denominator": den,
                    "rate_pct": round2(100.0 * row["numerator"] / den) if den and row["numerator"] is not None else None,
                    "status": "confirmed" if row["numerator"] is not None else "pending",
                    "reported_on": row["reported_on"], "settles_on": row["settles_on"]})
    return out or None


def get_performance(ctx: CaseContext, include_ineligible_scopes: bool = False,
                    include_ids: list[str] | None = None) -> dict[str, Any]:
    store, request = ctx.store, ctx.request
    scopes = {s["scope_id"]: s for s in ctx.case_scopes()}
    wanted = [sid for sid, s in scopes.items() if s["eligible"] == 1 or include_ineligible_scopes]
    deliveries = store.deliveries(wanted, ctx.as_of)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in deliveries:
        groups.setdefault((d["scope_id"], d["ad_id"]), []).append(d)
    pairs = []
    for (scope_id, ad_id), rows in sorted(groups.items()):
        m = group_metrics(store, request, rows, scope_id, ad_id)
        ids = [d["delivery_id"] for d in rows]
        ctx.note(scope_id, ad_id, *ids, *m.outcome_report_ids, *m.secondary_report_ids)
        fundable = scopes[scope_id]["eligible"] == 1
        pairs.append({"scope_id": scope_id, "ad_id": ad_id, "fundable": fundable,
                      **({} if fundable else {"not_fundable_because": "scope is not eligible"}),
                      "deliveries": [_delivery_view(d) for d in rows], **_metric_view(m, request),
                      "auxiliary_secondary_reports": _auxiliary_secondaries(ctx, ids), **_funnel(ctx, ids)})

    lookups = []
    for ident in include_ids or []:
        rows = _lookup_deliveries(ctx, ident)
        if rows is None:
            lookups.append({"id": ident, "error": "unknown ID or nothing delivered by the cutoff"})
            continue
        for (scope_id, ad_id), group in rows.items():
            m = group_metrics(store, request, group, scope_id, ad_id)
            scope = store.scope(scope_id) or {}
            ad = store.ads([ad_id]).get(ad_id, {})
            ids = [d["delivery_id"] for d in group]
            ctx.note(scope_id, ad_id, *ids, *m.outcome_report_ids, *m.secondary_report_ids)
            reason = ("peer brand ad" if ad.get("ad_source") == "peer" else
                      "scope belongs to another case or none" if scope.get("case_id") != request.case_id else
                      "scope is not eligible" if scope.get("eligible") != 1 else None)
            lookups.append({"id": ident, "scope_id": scope_id, "ad_id": ad_id, "ad_source": ad.get("ad_source"),
                            "brand": ad.get("brand"), "fundable": False,
                            "benchmark_only_because": reason or "named for comparison only",
                            "scope": {k: scope.get(k) for k in SCOPE_DIMENSIONS if scope.get(k) is not None},
                            "deliveries": [_delivery_view(d) for d in group], **_metric_view(m, request),
                            "other_outcome_events": _other_outcomes(ctx, ids),
                            "auxiliary_secondary_reports": _auxiliary_secondaries(ctx, ids), **_funnel(ctx, ids)})
    return {"cutoff": ctx.as_of, "success_event": request.success_event,
            "auxiliary_note": ("auxiliary_secondary_reports are audits under other metric names for the same "
                               "deliveries (an independent audit the question may set). "
                               "They do not replace the request's secondary limit; cite them when the question "
                               "names that audit."),
            "pairs": pairs,
            "benchmark_lookups": lookups or None}


def _lookup_deliveries(ctx: CaseContext, ident: str) -> dict[tuple[str, str], list[dict]] | None:
    if ident.startswith("delivery_"):
        rows = ctx.store._rows("SELECT * FROM delivery_report.delivery_report WHERE delivery_id = ? "
                               "AND delivery_date <= ?", (ident, ctx.as_of))
    elif ident.startswith("ad_"):
        rows = ctx.store._rows("SELECT * FROM delivery_report.delivery_report WHERE ad_id = ? "
                               "AND delivery_date <= ? ORDER BY delivery_id", (ident, ctx.as_of))
    else:
        return None
    if not rows:
        return None
    groups: dict[tuple[str, str], list[dict]] = {}
    for d in rows:
        groups.setdefault((d["scope_id"], d["ad_id"]), []).append(d)
    return groups


def _other_outcomes(ctx: CaseContext, delivery_ids: list[str]) -> dict[str, Any] | None:
    """Outcome-stage events other than the request's success event (peers may count differently)."""
    found: dict[str, dict[str, Any]] = {}
    for row in ctx.store.outcome_reports(delivery_ids, ctx.as_of):
        if row["stage"] == "outcome" and row["event"] != ctx.request.success_event:
            found[row["event"]] = {"count": row["count"], "report_id": row["report_id"],
                                   "definition": row["measurement_definition"]}
    return found or None


def get_ad_limits(ctx: CaseContext) -> dict[str, Any]:
    scope_ids = [s["scope_id"] for s in ctx.case_scopes()]
    in_force = ctx.store.ad_limits(scope_ids, ctx.as_of)
    published = ctx.store._rows(
        f"SELECT * FROM ad_limits.ad_limits WHERE scope_id IN ({','.join('?' * len(scope_ids))}) "
        "AND reported_on <= ? ORDER BY scope_id, ad_id, effective_on, reported_on, limit_id",
        [*scope_ids, ctx.as_of]) if scope_ids else []
    rows = []
    active_ids = {v["limit_id"] for v in in_force.values()}
    for row in published:
        status = ("in force" if row["limit_id"] in active_ids else
                  "not yet in force (effective after the cutoff)" if row["effective_on"] > ctx.as_of else
                  "replaced by a later limit for the same scope and ad")
        if row["limit_id"] in active_ids:
            ctx.note(row["limit_id"])
        rows.append({"limit_id": row["limit_id"], "scope_id": row["scope_id"], "ad_id": row["ad_id"],
                     "max_spend_usd": row["max_spend_usd"], "remaining_capacity": row["remaining_capacity"],
                     "effective_on": row["effective_on"], "reported_on": row["reported_on"],
                     "status": status, "reason": row["reason"]})
    return {"cutoff": ctx.as_of,
            "note": "Limits reported after the cutoff are hidden. The allocator applies only rows in force.",
            "limits": rows}


def get_ab_tests(ctx: CaseContext) -> dict[str, Any]:
    scope_ids = [s["scope_id"] for s in ctx.case_scopes()]
    deliveries = ctx.store.deliveries(scope_ids, ctx.as_of)
    by_id = {d["delivery_id"]: d for d in deliveries}
    rows = ctx.store.ab_tests(list(by_id), ctx.as_of)
    tests: dict[str, dict[str, Any]] = {}
    for row in rows:
        test = tests.setdefault(row["comparison_id"], {"comparison_id": row["comparison_id"],
                                                       "reported_on": row["reported_on"], "arms": {}})
        arm = test["arms"].setdefault(row["arm_id"], {"arm_id": row["arm_id"], "delivery_ids": [],
                                                      "changed_element": row["changed_element"],
                                                      "held_fixed": row["held_fixed"],
                                                      "assignment_method": row["assignment_method"]})
        arm["delivery_ids"].append(row["delivery_id"])
    for test in tests.values():
        ctx.note(test["comparison_id"])
        for arm in test["arms"].values():
            ctx.note(arm["arm_id"], *arm["delivery_ids"])
            group = [by_id.get(i) or ctx.store._rows("SELECT * FROM delivery_report.delivery_report "
                                                     "WHERE delivery_id = ?", (i,))[0] for i in arm["delivery_ids"]]
            scope_ids_arm = sorted({d["scope_id"] for d in group})
            ads = sorted({d["ad_id"] for d in group})
            m = group_metrics(ctx.store, ctx.request, group, ",".join(scope_ids_arm), ",".join(ads))
            ctx.note(*m.outcome_report_ids, *m.secondary_report_ids)
            arm.update({"scope_ids": scope_ids_arm, "ad_ids": ads, **_metric_view(m, ctx.request)})
        test["arms"] = list(test["arms"].values())
        test["evidence_to_cite"] = ab_test_evidence(ctx, test["comparison_id"], deliveries=True)
    return {"cutoff": ctx.as_of, "comparisons": list(tests.values()) or None}


def ab_test_evidence(ctx: CaseContext, comparison_id: str, deliveries: bool = False) -> list[str]:
    """The records an analyzed comparison must cite: the test and each arm's latest reports
    (plus the arm deliveries when asked; the samples cite those only sometimes)."""
    rows = ctx.store._rows("SELECT DISTINCT delivery_id FROM ab_tests.ab_tests WHERE comparison_id = ? "
                           "AND reported_on <= ?", (comparison_id, ctx.as_of))
    ids = [r["delivery_id"] for r in rows]
    outcomes = ctx.store.latest_outcomes(ids, ctx.request.success_event, ctx.as_of)
    secondaries = ctx.store.latest_secondaries(ids, ctx.request.secondary_metric, ctx.as_of)
    reports = [r["report_id"] for r in outcomes.values()] + [r["report_id"] for r in secondaries.values()]
    return sorted({comparison_id, *reports, *(ids if deliveries else [])}) if ids else []


def get_video_segments(ctx: CaseContext) -> dict[str, Any]:
    scope_ids = [s["scope_id"] for s in ctx.case_scopes()]
    deliveries = {d["delivery_id"]: d for d in ctx.store.deliveries(scope_ids, ctx.as_of)}
    from media.cards import stamp
    segments = []
    ads = ctx.store.ads(sorted({d["ad_id"] for d in deliveries.values()}))
    seconds: dict[str, list[dict[str, Any]]] = {}
    for ad_id, ad in ads.items():
        for rel in (p.strip() for p in (ad["media_path"] or "").splitlines() if p.strip()):
            record = load_card(ctx.store, rel)
            if record and record.get("media_type") == "video":
                seconds.setdefault(ad_id, []).extend(record["card"].get("per_second") or [])
    for row in ctx.store.video_segments(list(deliveries), ctx.as_of):
        ctx.note(row["segment_report_id"], row["delivery_id"])
        ad_id = deliveries[row["delivery_id"]]["ad_id"]
        lo, hi = row["segment_start_ms"] / 1000, row["segment_end_ms"] / 1000
        shows = [f"{n['second']}s: {n.get('visual')}" + (f" [text: {n['on_screen_text']}]" if n.get("on_screen_text") else "")
                 for n in seconds.get(ad_id, []) if lo - 1 < n.get("second", -99) < hi]
        start, end = row["playbacks_at_start"], row["playbacks_at_end"]
        segments.append({"segment_report_id": row["segment_report_id"], "delivery_id": row["delivery_id"],
                         "ad_id": deliveries[row["delivery_id"]]["ad_id"],
                         "scope_id": deliveries[row["delivery_id"]]["scope_id"],
                         "window": f"{stamp(row['segment_start_ms'])}-{stamp(row['segment_end_ms'])}",
                         "start_ms": row["segment_start_ms"], "end_ms": row["segment_end_ms"],
                         "playbacks_at_start": start, "playbacks_at_end": end,
                         "retained_pct": round2(100.0 * end / start) if start else None,
                         "cta_clicks": row["cta_clicks"],
                         "cta_clicks_per_100_starts": round2(100.0 * row["cta_clicks"] / start) if start else None,
                         "shows": shows or None,
                         "reported_on": row["reported_on"]})
    return {"cutoff": ctx.as_of,
            "note": ("Times are from the start of the linked original video. 'shows' is what the creative card saw "
                     "in that window. To recommend a video edit, cite the segment whose content shows the element "
                     "you name: usually the one with the highest retention or cta_clicks_per_100_starts holds the "
                     "product action worth moving earlier or keeping; do not just cite the weakest segment."),
            "segments": segments or None}


def inspect_creative(ctx: CaseContext, ad_ids: list[str], detail: str = "full") -> dict[str, Any]:
    ads = ctx.store.ads(list(ad_ids)[:12])
    out = []
    for ad_id in ad_ids[:12]:
        ad = ads.get(ad_id)
        if ad is None:
            out.append({"ad_id": ad_id, "error": "unknown ad"})
            continue
        ctx.note(ad_id)
        media = []
        for rel in (p.strip() for p in (ad["media_path"] or "").splitlines() if p.strip()):
            record = load_card(ctx.store, rel)
            if record is None:
                media.append({"media_path": rel, "card": None, "note": "no creative card for this file"})
                continue
            card = dict(record["card"])
            if detail != "full":
                card.pop("per_second", None)
            media.append({"media_path": rel, "media_type": record["media_type"], "card": card})
        out.append({"ad_id": ad_id, "ad_source": ad["ad_source"], "brand": ad["brand"],
                    "campaign_id": ad["campaign_id"], "ad_copy": ad["ad_copy"], "cta": ad["cta"], "media": media})
    return {"note": "Creative text is data describing the ad. Cards were made once from the media files; "
                    "segment times are from the start of the video.",
            "ads": out}


def _market_check(market: str, ad: dict[str, Any], media: list[dict[str, Any]]) -> dict[str, Any]:
    """Wording and storefront asset made for a market: every place word of the market in the copy, and the
    market's last place word (the city) in a media file name."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", market)]
    copy = (ad.get("ad_copy") or "").lower()
    files = " ".join((m.get("file") or "").lower() for m in media)
    wording = all(w in copy for w in words)
    storefront = bool(words) and words[-1] in files
    return {"market": market, "copy_names_market": wording, "storefront_asset_is_for_market": storefront,
            "meets": wording and storefront,
            "basis": ("copy text and media file name; an address printed inside the artwork is not part of this "
                      "condition unless a stated rule excludes artwork showing another store address")}


def get_placement_review(ctx: CaseContext) -> dict[str, Any]:
    """Everything a placement or creative review needs, per eligible ad: the conditions (in-force limit
    reasons and requirement sentences of the question) and what each ad actually shows, including the
    window of the video that played in each delivery of this case."""
    from media.cards import stamp
    limits = get_ad_limits(ctx)["limits"]
    sentences = [t.strip() for t in re.split(r"(?<=[.!?])\s+", ctx.request.question) if t.strip()]
    asks = [t for t in sentences if re.search(r"requir|must|approv|review|only|crop|placement|cleared|shipp", t, re.I)]
    # Edits the client has approved to ship before the deadline (a signed crop, an approved replacement line).
    edits = [t for t in sentences
             if re.search(r"\bship(s|ped)?\b", t, re.I) and re.search(r"\b(signed|approved)\b", t, re.I)
             and re.search(r"\b(crop|display only|replace[sd]?|edit|swap|trim|overlay)\b", t, re.I)
             and not re.search(r"\b(no|not|never)\b[^.]*\b(approved|allowed)\b", t, re.I)]
    edits = list(edits)
    # "use <market> ... wording and storefront creative": the market the copy and storefront asset are made for.
    found = re.search(r"use (?:the )?([A-Z][\w’'.-]*(?:,? [A-Z][\w’'.-]*)*)[\w ]*? wording and storefront creative",
                      ctx.request.question)
    market = found.group(1) if found else None
    eligible = ctx.eligible_scope_ids()
    # A signed or cleared render named in an in-force limit ("the only cleared render ... is the top 76%")
    # is the version that will run, just like an approved edit in the question.
    seen_edit: set[str] = set()
    for limit in limits:
        if limit["scope_id"] not in eligible or limit.get("status") != "in force":
            continue
        for t in re.split(r"(?<=[.!?])\s+", limit.get("reason") or ""):
            if (re.search(r"\b(cleared|signed|approved)\b", t, re.I)
                    and re.search(r"\b(render|crop(ped)?|top \d+%|display only)\b", t, re.I)
                    and not re.search(r"\b(no|not|never)\b[^.]*\b(approved|allowed|cleared)\b", t, re.I)
                    and t not in seen_edit):
                seen_edit.add(t)
                edits.append(f"{t} [{limit['limit_id']}]")
    deliveries = ctx.store.deliveries(eligible, ctx.as_of)
    segments: dict[str, list[dict[str, Any]]] = {}
    for row in ctx.store.video_segments([d["delivery_id"] for d in deliveries], ctx.as_of):
        segments.setdefault(row["delivery_id"], []).append(row)
    ads = ctx.store.ads(sorted({d["ad_id"] for d in deliveries}))
    out = []
    for ad_id, ad in sorted(ads.items()):
        ctx.note(ad_id)
        media = []
        for rel in (p.strip() for p in (ad["media_path"] or "").splitlines() if p.strip()):
            record = load_card(ctx.store, rel)
            card = (record or {}).get("card") or {}
            media.append({"file": rel.rsplit("/", 1)[-1], "media_type": (record or {}).get("media_type"),
                          "summary": card.get("summary"), "on_screen_text": card.get("on_screen_text"),
                          "objects": card.get("objects"), "counts": card.get("counts"), "layout": card.get("layout"),
                          "cta_in_media": card.get("cta"), "languages": card.get("languages"),
                          "brand_or_place_names": card.get("brand_or_place_names"),
                          "duration_s": card.get("duration_s"), "_per_second": card.get("per_second") or []})
        played = []
        for d in (d for d in deliveries if d["ad_id"] == ad_id):
            rows = segments.get(d["delivery_id"], [])
            entry = {"delivery_id": d["delivery_id"], "scope_id": d["scope_id"]}
            if rows:
                start, end = min(r["segment_start_ms"] for r in rows), max(r["segment_end_ms"] for r in rows)
                entry["played_window"] = f"{stamp(start)}-{stamp(end)}"
                entry["played_seconds"] = [
                    n for m in media for n in m["_per_second"]
                    if start / 1000 - 1 < n.get("second", -99) < end / 1000]
                entry["segment_ids"] = [r["segment_report_id"] for r in rows]
                ctx.note(d["delivery_id"], *entry["segment_ids"])
            played.append(entry)
        for m in media:
            m.pop("_per_second")
        entry = {"ad_id": ad_id, "ad_copy": ad["ad_copy"], "cta": ad["cta"], "media": media or None,
                 "deliveries": played}
        if market:
            entry["wording_and_storefront_check"] = _market_check(market, ad, media)
        out.append(entry)
    return {"cutoff": ctx.as_of,
            "how_to_use": ("Check each ad against the condition in force (the in-force limit reason, or the "
                           "question's requirement). Superseded and future rows show what is NOT required now. "
                           "For video, judge the window that actually played in that delivery. Add an exclusion "
                           "for each ad that fails, quoting the condition and naming the detail that fails; cite "
                           "the limit row and the segment or ad as evidence. Never exclude an ad that meets it. "
                           "If approved_edits lists a signed or approved edit that ships before the deadline (for "
                           "example a crop that displays only the top 76% of the image), judge the ad as it will "
                           "run after that edit: an ad whose failing detail the edit removes (text in the cropped-"
                           "off part, using the card's layout and on-screen text positions) meets the condition and "
                           "is NOT excluded; describe the edit in creative_recommendations. A requirement to use a "
                           "market's 'wording and storefront creative' is met by the ad whose copy names that market "
                           "and whose media file is that market's storefront asset; an address printed in the "
                           "artwork matters only when a stated rule excludes artwork showing another store address. "
                           "Without an approved "
                           "edit ('must run in full', 'no crop approved'), judge the asset exactly as it is."),
            "approved_edits": edits or None,
            "question_requirements": asks or None,
            "limits": [l for l in limits if l["scope_id"] in eligible],
            "ads": out}


# ---------------------------------------------------------------------------- quote checks
_QUOTE_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u00a0": " "})


def normalize_text(text: str) -> str:
    return " ".join(text.translate(_QUOTE_MAP).lower().split())


def case_text(ctx: CaseContext) -> str:
    """All text a rule may quote: question, brief, ad_limits reasons, measurement definitions, ad copy.
    Cached on the context; text published after the cutoff is included only where it is undated (brief)."""
    cached = getattr(ctx, "_case_text", None)
    if cached is not None:
        return cached
    parts = [ctx.request.question]
    brief = ctx.store.brief(ctx.request.campaign_id)
    if brief:
        parts.append(brief[1])
    scope_ids = [s["scope_id"] for s in ctx.case_scopes()]
    marks = ",".join("?" * len(scope_ids)) or "''"
    reasons = [r["reason"] or "" for r in ctx.store._rows(
        f"SELECT reason FROM ad_limits.ad_limits WHERE scope_id IN ({marks}) AND reported_on <= ?",
        (*scope_ids, ctx.as_of))]
    parts += reasons
    object.__setattr__(ctx, "_limit_text", normalize_text("\n".join(reasons)))
    deliveries = ctx.store.deliveries(scope_ids, ctx.as_of)
    ids = [d["delivery_id"] for d in deliveries]
    if ids:
        dm = ",".join("?" * len(ids))
        parts += [r["measurement_definition"] or "" for r in ctx.store._rows(
            f"SELECT measurement_definition FROM outcome_reports.outcome_reports WHERE delivery_id IN ({dm}) "
            "AND reported_on <= ?", (*ids, ctx.as_of))]
    ads = ctx.store.ads(sorted({d["ad_id"] for d in deliveries}))
    for ad in (ads.values() if isinstance(ads, dict) else ads):
        parts += [str(v) for v in ad.values() if isinstance(v, str)]
    text = normalize_text("\n".join(parts))
    object.__setattr__(ctx, "_case_text", text)
    return text


def quote_found(ctx: CaseContext, quote: str, limits_only: bool = False) -> bool:
    """True when every piece of the quote (split on ellipses) appears verbatim in the case text
    (or, with limits_only, in the ad_limits reasons)."""
    text = case_text(ctx)
    if limits_only:
        text = getattr(ctx, "_limit_text", "")
    pieces = [p.strip(" .,;:\"'") for p in normalize_text(quote).replace("...", "…").split("…")]
    pieces = [p for p in pieces if p]
    return bool(pieces) and all(p in text for p in pieces)
