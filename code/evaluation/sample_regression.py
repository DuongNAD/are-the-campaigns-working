"""Tier 2 of the evaluator: compare deterministic results with the 37 worked samples.

Per docs/KE-HOACH.md section 5, a sample passes only when all of these match:
- allocations_json: the same (ad, scope, amount) set
- unallocated_budget_usd
- the (scope, ad) pairs listed in decision_metrics_json
- every number and status in decision_metrics_json: primary name/unit/value/status,
  secondary name/unit/value/status/operator/limit/meets_limit, and spend_usd and
  qualifying_outcomes when the sample reports them

Run: python -m evaluation.sample_regression  (from code/)
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data.store import DATASET_DIR, DataStore  # noqa: E402
from engine.allocate import baseline_plan  # noqa: E402

TOLERANCE = 0.005


@dataclass
class CaseDiff:
    case_id: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def _num_equal(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    return abs(float(a) - float(b)) <= TOLERANCE


def _pair(entry: dict) -> tuple[str, str]:
    return (entry["scope"]["scope_id"], entry["ad_variant_id"])


def load_samples(dataset_dir: Path = DATASET_DIR) -> dict[str, dict]:
    with open(dataset_dir / "sample_output.csv", encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def compare_case(expected: dict, allocations: list[dict], unallocated, metrics: list[dict]) -> CaseDiff:
    diff = CaseDiff(expected["case_id"])
    exp_alloc = {(*_pair(a), float(a["allocation_usd"])) for a in json.loads(expected["allocations_json"])}
    got_alloc = {(*_pair(a), float(a["allocation_usd"])) for a in allocations}
    if exp_alloc != got_alloc:
        diff.problems.append(f"allocations: expected {sorted(exp_alloc)}, got {sorted(got_alloc)}")
    if not _num_equal(float(expected["unallocated_budget_usd"]), unallocated):
        diff.problems.append(f"unallocated: expected {expected['unallocated_budget_usd']}, got {unallocated}")

    exp_metrics = {_pair(m): m for m in json.loads(expected["decision_metrics_json"])}
    got_metrics = {_pair(m): m for m in metrics}
    if set(exp_metrics) != set(got_metrics):
        diff.problems.append(
            f"metric pairs: missing {sorted(set(exp_metrics) - set(got_metrics))}, "
            f"extra {sorted(set(got_metrics) - set(exp_metrics))}")
    for key in sorted(set(exp_metrics) & set(got_metrics)):
        exp, got = exp_metrics[key], got_metrics[key]
        for top in ("spend_usd", "qualifying_outcomes"):
            if top in exp and not _num_equal(exp[top], got.get(top)):
                diff.problems.append(f"{key} {top}: expected {exp[top]}, got {got.get(top)}")
        for block, fields in (("primary", ("name", "unit", "value", "status")),
                              ("secondary", ("name", "unit", "value", "status", "operator", "limit", "meets_limit"))):
            for name in fields:
                e, g = exp[block].get(name), got[block].get(name)
                same = e == g if isinstance(e, str) or isinstance(g, str) else _num_equal(e, g)
                if not same:
                    diff.problems.append(f"{key} {block}.{name}: expected {e!r}, got {g!r}")
    return diff


def run(store: DataStore | None = None) -> list[CaseDiff]:
    store = store or DataStore()
    requests = store.requests(sample=True)
    samples = load_samples(store.dataset_dir)
    diffs = []
    for case_id in sorted(samples, key=lambda c: int(c.split("_")[1])):
        result = baseline_plan(store, requests[case_id])
        diffs.append(compare_case(samples[case_id], result.allocations, result.unallocated_budget_usd,
                                  [m.to_json() for m in result.metrics]))
    return diffs


def main() -> int:
    diffs = run()
    passed = sum(d.ok for d in diffs)
    for d in diffs:
        if not d.ok:
            print(f"FAIL {d.case_id}")
            for problem in d.problems[:12]:
                print(f"   {problem}")
            if len(d.problems) > 12:
                print(f"   ... {len(d.problems) - 12} more")
    print(f"\n{passed}/{len(diffs)} sample cases match")
    return 0 if passed == len(diffs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
