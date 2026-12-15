"""Build code.zip from a clean submission-stage/ folder (SUBMISSION.md, "Code ZIP").

Run from the repository root:  .venv\\Scripts\\python scripts\\pack_code.py

What goes in (solution files directly at the root of code.zip):
- the code/ tree: agent, engine, data, checks, llm, media, evaluation (with evaluation.md, usage_report.md,
  reports/), tests, creative_cards, main.py, README.md, requirements.txt, pytest.ini, .env.example
- runs/full_v1/cases and runs/full_v1/traces (+ summary.json): the 500 scored agent checkpoints and traces
  behind output.csv; runs/judge_full_v1/cases: the 500 tier 3 verdicts; runs/usage.jsonl: the usage log

What stays out: .cache/, .pytest_cache/, __pycache__/, superseded checkpoints, partial rerun CSVs, sample
and probe runs, .env, dataset/, .git/, the generated output.csv.

Checks: every staged and extracted file is scanned for secret-shaped strings (API keys, private keys) and
the build stops if one is found; the archive must be under 50 MB, pass a CRC test, extract to a fresh
folder with the same file list, and contain the README, entry point and dependency file.
"""

from __future__ import annotations

import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
STAGE = ROOT / "submission-stage"
ZIP = ROOT / "code.zip"
LIMIT = 50 * 1024 * 1024

TOP_FILES = ["main.py", "README.md", "requirements.txt", "pytest.ini", ".env.example"]
TOP_DIRS = ["agent", "engine", "data", "checks", "llm", "media", "evaluation", "tests", "creative_cards"]
RUN_PARTS = ["runs/full_v1/cases", "runs/full_v1/traces", "runs/full_v1/summary.json",
             "runs/judge_full_v1/cases", "runs/usage.jsonl"]
SKIP_NAMES = {"__pycache__", ".pytest_cache", ".cache", ".env"}
SKIP_SUFFIXES = {".pyc", ".pyo"}
REQUIRED = ["README.md", "main.py", "requirements.txt", ".env.example", "evaluation/evaluation.md",
            "evaluation/usage_report.md", "agent/runner.py", "llm/router.py"]

SECRET = re.compile(
    r"AIza[0-9A-Za-z_\-]{30,}"            # Google API key
    r"|nvapi-[0-9A-Za-z_\-]{20,}"         # NVIDIA API key
    r"|sk-[A-Za-z0-9_\-]{20,}"            # OpenAI-style key
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:API_KEY|TOKEN|SECRET)_?\d*[ \t]*=[ \t]*['\"]?[A-Za-z0-9_\-]{16,}")


def copy_item(rel: str) -> None:
    src, dst = CODE / rel, STAGE / rel
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return
    for path in src.rglob("*"):
        parts = set(path.relative_to(CODE).parts)
        if path.is_dir() or parts & SKIP_NAMES or path.suffix in SKIP_SUFFIXES:
            continue
        target = STAGE / path.relative_to(CODE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def scan(folder: Path) -> list[str]:
    """Files holding a secret-shaped string (names only; the match itself is never printed)."""
    hits = []
    for path in folder.rglob("*"):
        if path.is_file():
            text = path.read_bytes().decode("utf-8", errors="ignore")
            if SECRET.search(text):
                hits.append(str(path.relative_to(folder)))
    return hits


def main() -> int:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir()
    for rel in TOP_FILES + TOP_DIRS + RUN_PARTS:
        copy_item(rel)
    staged = sorted(p.relative_to(STAGE).as_posix() for p in STAGE.rglob("*") if p.is_file())
    traces = [p for p in staged if p.startswith("runs/full_v1/traces/")]
    checkpoints = [p for p in staged if p.startswith("runs/full_v1/cases/")]
    verdicts = [p for p in staged if p.startswith("runs/judge_full_v1/cases/")]
    print(f"staged {len(staged)} files: {len(traces)} traces, {len(checkpoints)} checkpoints, "
          f"{len(verdicts)} judge verdicts")
    hits = scan(STAGE)
    if hits:
        print("STOP: secret-shaped strings in", hits)
        return 1
    missing = [r for r in REQUIRED if r not in staged]
    if missing or len(traces) != 500 or len(checkpoints) != 500:
        print("STOP: missing", missing, len(traces), len(checkpoints))
        return 1

    if ZIP.exists():
        ZIP.replace(ZIP.with_name("code.prev.zip"))
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for rel in staged:
            archive.write(STAGE / rel, rel)
    size = ZIP.stat().st_size
    with zipfile.ZipFile(ZIP) as archive:
        bad = archive.testzip()
        names = sorted(archive.namelist())
        with tempfile.TemporaryDirectory(prefix="codezip_check_") as tmp:
            archive.extractall(tmp)
            extracted = sorted(p.relative_to(tmp).as_posix() for p in Path(tmp).rglob("*") if p.is_file())
            hits = scan(Path(tmp))
    roots = sorted({n.split("/")[0] for n in names})
    print(f"code.zip {size / 1e6:.2f} MB ({'under' if size < LIMIT else 'OVER'} 50 MB), {len(names)} entries, "
          f"CRC {'ok' if bad is None else 'BAD ' + bad}")
    print("root entries:", roots)
    print("extracted == staged:", extracted == staged, "| secrets after extract:", hits or 0)
    forbidden = [n for n in names if any(s in n.split("/") for s in SKIP_NAMES | {"dataset", ".git", ".venv",
                                                                                 "superseded"})
                 or n.endswith((".zip", ".pyc"))]
    print("forbidden entries:", forbidden or 0)
    ok = size < LIMIT and bad is None and extracted == staged and not hits and not forbidden
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
