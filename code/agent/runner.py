"""Run the agent over many cases: parallel workers, a checkpoint per case_id, traces, CSV.

Layout of a run folder (code/runs/<run_id>/):
- cases/<case_id>.json   checkpoint: output row, flags, step and token counts
- traces/<case_id>.json  full trace (tool calls, arguments, model steps)
- output.csv             rows in request order, written by the program
- summary.json           counts, flags and token totals

A rerun with the same run_id skips cases that already have a checkpoint. Model responses
are also cached by the router, so an identical rerun replays without new API calls.

Run from code/:  python -m agent.runner --sample --run-id sample_v1 [--workers 6] [--cases case_01 case_02]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.loop import run_case  # noqa: E402
from data.store import DataStore  # noqa: E402
from llm.router import LLMRouter  # noqa: E402

OUTPUT_COLUMNS = ["case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
                  "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale"]
RUNS_DIR = CODE_DIR / "runs"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def api_failed(record: dict) -> bool:
    """A fallback caused by the model API (rate limit, timeout), not by the gate rejecting the plan."""
    return not record.get("accepted") and any(str(f).startswith("error:") for f in record.get("flags", []))


def run(run_id: str, *, sample: bool, cases: list[str] | None = None, workers: int = 6,
        output: Path | None = None, retry_errors: bool = False, max_attempts: int = 4,
        timeout: float = 60) -> dict:
    store = DataStore()
    requests = store.requests(sample=sample)
    order = [c for c in requests if not cases or c in cases]
    folder = RUNS_DIR / run_id
    router = LLMRouter.for_role("agent", timeout=timeout, max_attempts=max_attempts, run_id=run_id)
    lock = threading.Lock()
    done = {"count": 0}

    def work(case_id: str) -> None:
        checkpoint = folder / "cases" / f"{case_id}.json"
        if checkpoint.is_file():
            if not (retry_errors and api_failed(json.loads(checkpoint.read_text(encoding="utf-8")))):
                return
        result = run_case(store, requests[case_id], router, run_id=run_id)
        write_json(folder / "traces" / f"{case_id}.json", result.trace)
        write_json(checkpoint, {**result.summary(), "row": result.row})
        with lock:
            done["count"] += 1
            print(f"[{done['count']}] {case_id}: {'accepted' if result.accepted else 'FALLBACK'} "
                  f"steps={result.steps} in={result.prompt_tokens} out={result.output_tokens} "
                  f"{result.seconds}s {'; '.join(result.flags)}", flush=True)

    started = time.time()
    with ThreadPoolExecutor(max(1, workers)) as pool:
        list(pool.map(work, order))

    records = [json.loads((folder / "cases" / f"{c}.json").read_text(encoding="utf-8")) for c in order]
    target = output or folder / "output.csv"
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({k: record["row"][k] for k in OUTPUT_COLUMNS})
    n = len(records)
    summary = {
        "run_id": run_id, "cases": n, "sample": sample,
        "accepted": sum(r["accepted"] for r in records),
        "fallback": [r["case_id"] for r in records if not r["accepted"]],
        "flags": {r["case_id"]: r["flags"] for r in records if r["flags"]},
        "model_calls": sum(r["model_calls"] for r in records),
        "prompt_tokens": sum(r["prompt_tokens"] for r in records),
        "output_tokens": sum(r["output_tokens"] for r in records),
        "avg_model_calls": round(sum(r["model_calls"] for r in records) / n, 2) if n else 0,
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in records) / n) if n else 0,
        "avg_output_tokens": round(sum(r["output_tokens"] for r in records) / n) if n else 0,
        "wall_seconds_this_invocation": round(time.time() - started, 1),
        "output_csv": str(target),
    }
    write_json(folder / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the agent over the sample or scored requests.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sample", action="store_true", help="use sample_marketing_requests.csv")
    parser.add_argument("--cases", nargs="*")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, help="CSV path (default: the run folder)")
    parser.add_argument("--retry-errors", action="store_true",
                        help="rerun cases whose checkpoint fell back because a model call failed")
    parser.add_argument("--max-attempts", type=int, default=4, help="router attempts per model call")
    parser.add_argument("--timeout", type=float, default=60, help="seconds per model call")
    args = parser.parse_args()
    summary = run(args.run_id, sample=args.sample, cases=args.cases, workers=args.workers, output=args.output,
                  retry_errors=args.retry_errors, max_attempts=args.max_attempts,
                  timeout=args.timeout)
    print(json.dumps({k: v for k, v in summary.items() if k != "flags"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
