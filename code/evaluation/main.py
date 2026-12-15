"""Run the three evaluator tiers and the usage report on a generated output.csv.

Run from code/:

    python -m evaluation.main ../output.csv --agent-run repro [--judge-run judge_repro] [--skip-judge]

Tier 1  deterministic invariants per row (evaluation.tier1), report in evaluation/reports/
Tier 2  the deterministic engine against the 37 worked samples (evaluation.tier2)
Tier 3  LLM judge, one verdict per case, written to evaluation/evaluation.md (evaluation.tier3)
Usage   token and cost report written to evaluation/usage_report.md (evaluation.usage_report)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]


def step(*args: str) -> int:
    print("$ python -m", " ".join(args), flush=True)
    return subprocess.call([sys.executable, "-m", *args], cwd=CODE_DIR)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a generated output.csv.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--agent-run", default="repro", help="runs/<id> that produced the CSV")
    parser.add_argument("--judge-run", default=None, help="default: judge_<agent-run>")
    parser.add_argument("--skip-judge", action="store_true", help="tiers 1 and 2 only (no model calls)")
    args = parser.parse_args()
    csv = os.path.relpath(args.csv.resolve(), CODE_DIR)
    judge_run = args.judge_run or f"judge_{args.agent_run}"
    status = step("evaluation.tier1", csv, "--run-dir", f"runs/{args.agent_run}",
                  "--report", f"evaluation/reports/tier1_{args.agent_run}.md")
    status |= step("evaluation.tier2")
    if not args.skip_judge:
        status |= step("evaluation.tier3", csv, "--agent-run", args.agent_run, "--run-id", judge_run)
        status |= step("evaluation.usage_report", "--agent-run", args.agent_run, "--judge-run", judge_run)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
