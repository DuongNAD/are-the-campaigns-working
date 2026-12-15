"""Compare an agent run's output.csv with the 37 worked samples.

Numbers (allocations, unallocated, decision metrics) must match exactly, as in tier 2.
For the samples with creative recommendations or comparisons, it prints both sides side by
side, with the structural points a reader checks: same ads, same element, cited source,
comparison status and IDs, and the pricing fields.

Run: python -m evaluation.compare_run runs/<run_id>/output.csv  (from code/)
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from evaluation.sample_regression import compare_case, load_samples

RICH = ("creative_recommendations_json", "comparisons_json")


def _brief_comparison(c: dict) -> dict:
    keep = ("status", "comparison_id", "arms", "estimated_cost_usd", "available_for_test_usd", "fits_budget",
            "fits_deadline")
    return {k: c[k] for k in keep if k in c}


def main(path: str) -> int:
    samples = load_samples()
    with open(path, encoding="utf-8", newline="") as handle:
        rows = {r["case_id"]: r for r in csv.DictReader(handle)}
    numbers_ok, problems = 0, []
    for case_id, expected in samples.items():
        row = rows.get(case_id)
        if row is None:
            problems.append(f"{case_id}: missing from the run")
            continue
        diff = compare_case(expected, json.loads(row["allocations_json"]), float(row["unallocated_budget_usd"]),
                            json.loads(row["decision_metrics_json"]))
        if diff.ok:
            numbers_ok += 1
        else:
            problems += [f"{case_id}: {p}" for p in diff.problems]
    print(f"numbers: {numbers_ok}/{len(samples)} sample cases match")
    for p in problems:
        print("  ", p)

    for case_id, expected in samples.items():
        if not any(json.loads(expected[k]) for k in RICH) or case_id not in rows:
            continue
        row = rows[case_id]
        print(f"\n===== {case_id}")
        exp_cr, got_cr = json.loads(expected[RICH[0]]), json.loads(row[RICH[0]])
        exp_cmp, got_cmp = json.loads(expected[RICH[1]]), json.loads(row[RICH[1]])
        print(f"creative: expected {len(exp_cr)}, got {len(got_cr)}; ads expected "
              f"{sorted({c['ad_variant_id'] for c in exp_cr})}, got {sorted({c['ad_variant_id'] for c in got_cr})}")
        for label, items in (("  exp", exp_cr), ("  got", got_cr)):
            for c in items:
                print(f"{label} {c['ad_variant_id']} [{c.get('element')}] {c.get('reference')} src={c.get('source_id')}"
                      f" :: {c.get('proposed_change', '')[:150]}")
        print(f"comparisons: expected {[_brief_comparison(c) for c in exp_cmp]}")
        print(f"             got      {[_brief_comparison(c) for c in got_cmp]}")
        for c in got_cmp:
            print(f"     got rule: {c.get('decision_rule') or c.get('finding')}"[:400])
        exp_ids = {e['source_id'] for e in json.loads(expected['evidence_refs_json'])}
        got_ids = {e['source_id'] for e in json.loads(row['evidence_refs_json'])}
        print(f"evidence: sample cites {len(exp_ids)}, run cites {len(got_ids)}; sample-only "
              f"{sorted(exp_ids - got_ids)}")
    return 0 if numbers_ok == len(samples) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
