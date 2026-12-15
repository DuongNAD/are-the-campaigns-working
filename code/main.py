"""Reproduce output.csv: run the campaign agent over every scored request.

Run from code/ (the folder that holds this file), with dataset/ and .env beside code/:

    python main.py

Same as: python -m agent.runner --run-id repro --workers 3 --max-attempts 12 --timeout 180
         --retry-errors --output ../output.csv

Each case is checkpointed under runs/<run-id>/cases, so an interrupted run resumes where it
stopped; --run-id full_v1 rebuilds the submitted CSV from the submitted checkpoints without
model calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))

from agent.runner import run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate output.csv for the scored requests.")
    parser.add_argument("--run-id", default="repro", help="checkpoint folder under runs/")
    parser.add_argument("--output", type=Path, default=CODE_DIR.parent / "output.csv")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--sample", action="store_true", help="run the 37 worked samples instead")
    args = parser.parse_args()
    summary = run(args.run_id, sample=args.sample, workers=args.workers, output=args.output,
                  retry_errors=True, max_attempts=12, timeout=180)
    print(json.dumps({k: v for k, v in summary.items() if k != "flags"}, indent=1))
    return 0 if not summary.get("fallback") else 1


if __name__ == "__main__":
    raise SystemExit(main())
