"""Tier 1 of the evaluator: independent invariant checks on an output.csv.

It reads only the CSV, the request file and the SQLite tables. It does not call the agent, the
allocator or the submit gate, so it catches a bug in any of them. Per case it reports errors
(contract or rule broken) and warnings (worth a human look).

Errors:
- header is exactly the 8 published columns; every requested case_id appears once; no extra rows
- every *_json cell is a JSON array; unallocated_budget_usd is a number
- allocations: eligible scopes only, scope caps and in-force ad limits (re-read from SQLite),
  allocations + unallocated == budget, funded pairs confirmed and meeting the limit (or carrying
  a passing projected secondary / worst case)
- decision_metrics: schema, request fields, one entry per (eligible scope, ad) pair with a delivery
- evidence_refs: non-empty; each source_id exists, is this case's case ID if a case, and is dated
  on or before as_of; every funded pair's latest outcome and secondary reports are cited
- comparisons: analyzed entries use a recorded comparison and its arm IDs reported by the cutoff;
  proposed entries have a null comparison_id and a decision_rule
- creative_recommendations: ad_variant_id is null or a known ad; source_id (if any) is valid
- rationale: non-empty

Warnings: plan replaced by the deterministic fallback, trace flags, a creative or test question
mentioned with empty lists (a note only), evidence outside the case's scopes, nothing funded.

Run: python -m evaluation.tier1 <output.csv> [--sample] [--run-dir runs/<id>] [--report evaluation/tier1.md]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from checks.decision_metrics import check_allocations, check_decision_metrics
from data.store import DataStore

HEADER = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
          "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
ID_PATTERN = re.compile(r"^(case|scope|ad|delivery|outcome-report|secondary-report|ad-limit|ab-test|arm|video-segment)_\d+$")
ASKS_CREATIVE = re.compile(r"creative|edit|test|variant|comparison|copy|opening|image|video|headline", re.I)


def _array(cell: str, name: str, errors: list[str]) -> list | None:
    try:
        value = json.loads(cell)
    except (TypeError, ValueError) as error:
        errors.append(f"{name} is not valid JSON ({error})")
        return None
    if not isinstance(value, list):
        errors.append(f"{name} must be a JSON array")
        return None
    return value


def check_row(store: DataStore, request, row: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    notes: list[str] = []
    scopes = store.scopes(request.case_id)
    eligible = {s["scope_id"]: s["max_spend_usd"] for s in scopes if s["eligible"] == 1}
    case_scope_ids = {s["scope_id"] for s in scopes}
    deliveries = store.deliveries(list(eligible), request.as_of)
    pairs = {(d["scope_id"], d["ad_id"]) for d in deliveries}
    limits = {k: float(v["max_spend_usd"]) for k, v in store.ad_limits(list(eligible), request.as_of).items()}

    metrics = _array(row["decision_metrics_json"], "decision_metrics_json", errors)
    errors += check_decision_metrics(row["decision_metrics_json"], objective=request.objective,
                                     secondary_metric=request.secondary_metric,
                                     operator=request.secondary_operator, limit=request.secondary_limit_pct,
                                     expected_pairs=pairs)
    allocations = _array(row["allocations_json"], "allocations_json", errors)
    errors += check_allocations(row["allocations_json"], row["unallocated_budget_usd"],
                                budget_usd=request.budget_usd, metrics=metrics or [],
                                eligible_scopes=eligible, ad_limits=limits)
    if allocations == []:
        warnings.append("nothing funded: the whole budget stays unallocated")

    refs = _array(row["evidence_refs_json"], "evidence_refs_json", errors) or []
    cited = set()
    if not refs:
        errors.append("evidence_refs_json is empty")
    for i, ref in enumerate(refs):
        sid = ref.get("source_id") if isinstance(ref, dict) else None
        cited.add(sid)
        if not isinstance(sid, str) or not ID_PATTERN.match(sid):
            errors.append(f"evidence_refs[{i}].source_id {sid!r} is not a dataset ID")
            continue
        if sid.startswith("case_"):
            if sid != request.case_id:
                errors.append(f"evidence_refs[{i}] cites another case {sid}")
            continue
        exists, date = store.source_date(sid)
        if not exists:
            errors.append(f"evidence_refs[{i}] {sid} does not exist")
        elif date is not None and date > request.as_of:
            errors.append(f"evidence_refs[{i}] {sid} is dated {date}, after as_of {request.as_of}")
        if sid.startswith("scope_") and sid not in case_scope_ids:
            warnings.append(f"cites {sid}, which is not one of this case's scopes")
    if request.case_id not in cited:
        warnings.append("does not cite the case ID")

    funded = {(a["scope"]["scope_id"], a["ad_variant_id"]) for a in allocations or []
              if isinstance(a, dict) and isinstance(a.get("scope"), dict)}
    by_pair: dict[tuple[str, str], list[str]] = {}
    for d in deliveries:
        by_pair.setdefault((d["scope_id"], d["ad_id"]), []).append(d["delivery_id"])
    for key in sorted(funded):
        ids = by_pair.get(key, [])
        needed = [r["report_id"] for r in store.latest_outcomes(ids, request.success_event, request.as_of).values()]
        needed += [r["report_id"] for r in store.latest_secondaries(ids, request.secondary_metric, request.as_of).values()]
        missing = [i for i in needed if i not in cited]
        if missing and len(missing) == len(needed):
            errors.append(f"funded {key[1]} in {key[0]} cites none of its latest reports {needed}")
        elif missing:
            warnings.append(f"funded {key[1]} in {key[0]} does not cite {missing} (an earlier report may be "
                            f"cited on purpose, for example when a rule set aside the latest one)")

    comparisons = _array(row["comparisons_json"], "comparisons_json", errors) or []
    for i, comp in enumerate(comparisons):
        if not isinstance(comp, dict):
            errors.append(f"comparisons[{i}] must be an object")
            continue
        status = comp.get("status")
        if status == "analyzed":
            cid = comp.get("comparison_id")
            arms = store._rows("SELECT arm_id, reported_on FROM ab_tests.ab_tests WHERE comparison_id = ?", (cid,))
            if not arms:
                errors.append(f"comparisons[{i}] {cid!r} is not a recorded comparison")
            elif max(a["reported_on"] for a in arms) > request.as_of:
                errors.append(f"comparisons[{i}] {cid} is reported after as_of")
            elif not set(comp.get("arms") or []) <= {a["arm_id"] for a in arms}:
                errors.append(f"comparisons[{i}] arms {comp.get('arms')} are not the recorded arms of {cid}")
        elif status == "proposed":
            if comp.get("comparison_id") is not None:
                errors.append(f"comparisons[{i}] is proposed but has comparison_id {comp.get('comparison_id')!r}")
            if not comp.get("decision_rule"):
                errors.append(f"comparisons[{i}] is proposed without a decision_rule")
            if "estimated_cost_usd" in comp and comp.get("available_for_test_usd") is not None:
                try:
                    if float(comp["available_for_test_usd"]) != float(row["unallocated_budget_usd"]):
                        errors.append(f"comparisons[{i}] available_for_test_usd differs from unallocated_budget_usd")
                    fits = float(comp["estimated_cost_usd"]) <= float(comp["available_for_test_usd"]) + 1e-9
                    if "fits_budget" in comp and comp["fits_budget"] is not fits:
                        errors.append(f"comparisons[{i}] fits_budget {comp['fits_budget']} contradicts its numbers")
                except (TypeError, ValueError):
                    errors.append(f"comparisons[{i}] has non-numeric pricing fields")
        else:
            errors.append(f"comparisons[{i}] status {status!r} must be analyzed or proposed")

    creatives = _array(row["creative_recommendations_json"], "creative_recommendations_json", errors) or []
    for i, rec in enumerate(creatives):
        ad_id = rec.get("ad_variant_id") if isinstance(rec, dict) else None
        if ad_id is not None and not store.ads([ad_id]):
            errors.append(f"creative_recommendations[{i}] ad_variant_id {ad_id!r} is not a known ad")
        sid = rec.get("source_id") if isinstance(rec, dict) else None
        if sid is not None:
            exists, date = store.source_date(sid) if isinstance(sid, str) and not sid.startswith("case_") else (True, None)
            if not exists or (date is not None and date > request.as_of):
                errors.append(f"creative_recommendations[{i}] source_id {sid!r} is missing or after as_of")
    if not creatives and not comparisons and ASKS_CREATIVE.search(request.question):
        notes.append("the question mentions a creative or test word but both lists are empty (a weak signal: "
                     "on the 37 samples this pattern has 8 false alarms)")

    if not row.get("rationale", "").strip():
        errors.append("rationale is empty")
    return errors, warnings, notes


def evaluate(csv_path: Path, sample: bool = False, run_dir: Path | None = None) -> dict[str, Any]:
    store = DataStore()
    requests = store.requests(sample=sample)
    with open(csv_path, encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames
        rows = list(reader)
    report: dict[str, Any] = {"file": str(csv_path), "cases_requested": len(requests), "rows": len(rows),
                              "file_errors": [], "cases": {}}
    if header != HEADER:
        report["file_errors"].append(f"header {header} is not {HEADER}")
    counts = Counter(r.get("case_id") for r in rows)
    report["file_errors"] += [f"{cid} appears {n} times" for cid, n in counts.items() if n > 1]
    report["file_errors"] += [f"{cid} is not a requested case" for cid in counts if cid not in requests]
    missing = sorted(set(requests) - set(counts), key=lambda c: int(c.split("_")[1]))
    report["file_errors"] += [f"{len(missing)} requested cases have no row: {missing[:20]}"] if missing else []

    checkpoints = {}
    if run_dir is not None and (run_dir / "cases").is_dir():
        for path in (run_dir / "cases").glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            checkpoints[data["case_id"]] = data
    for row in rows:
        request = requests.get(row.get("case_id"))
        if request is None:
            continue
        errors, warnings, notes = check_row(store, request, row)
        point = checkpoints.get(request.case_id)
        if point is not None and not point.get("accepted"):
            warnings.insert(0, "FALLBACK: the agent's plan was replaced by the deterministic baseline")
        if point is not None and point.get("flags"):
            warnings.append(f"trace flags: {point['flags']}")
        report["cases"][request.case_id] = {"errors": errors, "warnings": warnings, "notes": notes}
    cases = report["cases"].values()
    report["cases_with_errors"] = sum(1 for c in cases if c["errors"])
    report["cases_with_warnings"] = sum(1 for c in cases if c["warnings"])
    report["fallbacks"] = sorted((cid for cid, c in report["cases"].items()
                                  if any(w.startswith("FALLBACK") for w in c["warnings"])),
                                 key=lambda c: int(c.split("_")[1]))
    return report


def to_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Tier 1 invariant check: `{report['file']}`", "",
             f"- rows {report['rows']} for {report['cases_requested']} requested cases",
             f"- file errors: {len(report['file_errors'])}",
             f"- cases with errors: {report['cases_with_errors']}",
             f"- cases with warnings: {report['cases_with_warnings']}",
             f"- fallbacks: {len(report['fallbacks'])} {report['fallbacks']}", ""]
    for e in report["file_errors"]:
        lines.append(f"- FILE: {e}")
    kinds = Counter(w.split(":")[0][:60] for c in report["cases"].values() for w in c["warnings"])
    if kinds:
        lines += ["", "## Warning kinds", ""] + [f"- {n} x {k}" for k, n in kinds.most_common()]
    lines += ["", "## Cases with errors or warnings", ""]
    for cid, c in sorted(report["cases"].items(), key=lambda kv: int(kv[0].split("_")[1])):
        if c["errors"] or c["warnings"]:
            lines.append(f"### {cid}")
            lines += [f"- ERROR: {e}" for e in c["errors"]] + [f"- warning: {w}" for w in c["warnings"]]
            lines += [f"- note: {n}" for n in c.get("notes", [])]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv")
    parser.add_argument("--sample", action="store_true", help="check against the 37 sample requests")
    parser.add_argument("--run-dir", help="runs/<run_id> with per-case checkpoints (for fallback flags)")
    parser.add_argument("--report", help="write a markdown report here")
    args = parser.parse_args()
    report = evaluate(Path(args.csv), args.sample, Path(args.run_dir) if args.run_dir else None)
    text = to_markdown(report)
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8", newline="\n")
    print("\n".join(text.splitlines()[:12]))
    return 1 if report["file_errors"] or report["cases_with_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
