"""Tier 2 of the evaluator: sample regression.

1. The deterministic engine against the 37 worked samples (evaluation.sample_regression).
2. An agent run's output.csv against the same samples: numbers must match exactly, and the
   cases with creative recommendations or comparisons are printed side by side
   (evaluation.compare_run).

Run: python -m evaluation.tier2 [runs/<run_id>/output.csv]
"""

from __future__ import annotations

import sys

from evaluation import compare_run, sample_regression


def main(argv: list[str]) -> int:
    diffs = sample_regression.run()
    bad = [d for d in diffs if not d.ok]
    print(f"engine: {len(diffs) - len(bad)}/{len(diffs)} sample cases match")
    for d in bad:
        print("  ", d.case_id, d.problems[:3])
    status = 1 if bad else 0
    if argv:
        status |= compare_run.main(argv[0])
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
