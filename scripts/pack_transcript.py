"""Build agent-trace.zip and chat_transcript.zip (agent_trace_instructions.md, SUBMISSION.md).

Run from the repository root, after closing the Claude Code session so its last lines are written:

    .venv\\Scripts\\python scripts\\pack_transcript.py [--project-dir PATH]

Steps:
1. Find this checkout's Claude Code project folder: %USERPROFILE%\\.claude\\projects\\<checkout path with every
   character other than letters and digits replaced by "-">.
2. Stage every non-empty session <id>.jsonl and its <id>/ folder (subagents, tool results) under
   agent-trace/claude-code/, keeping the folder relationships. App state (memory/, bridge-pointer.json) is left out.
3. Redact while copying: API keys (Google, NVIDIA, OpenAI/Anthropic style), bearer tokens, private keys,
   authorization and cookie values, and e-mail addresses become [REDACTED:<kind>]. Values are never printed;
   only counts per kind and file. Every staged .jsonl line must still parse as JSON.
4. Zip agent-trace/ into agent-trace.zip, then log.txt + agent-trace.zip into chat_transcript.zip (exactly
   these two entries at the root), check both with a CRC test, list them, and check they are under 50 MB.
   log.txt itself is append-only: it is scanned and a warning is printed, but it is never rewritten here.
5. Hosted browser chats (agent_trace_instructions.md, "Other tools and hosted chats"): readable exports saved as
   .md or .txt under agent-trace/gemini-web/ or agent-trace/claude-web/ are kept across runs, redacted in place
   with the same patterns and zipped beside claude-code/. Other files there (screenshots) are left out of the
   zip and listed, since images cannot be scanned for personal data.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "agent-trace"
TOOL_DIR = STAGE / "claude-code"
TRACE_ZIP = ROOT / "agent-trace.zip"
OUTER_ZIP = ROOT / "chat_transcript.zip"
LIMIT = 50 * 1024 * 1024
SKIP = {"memory", "bridge-pointer.json"}
TEXT_SUFFIXES = {".jsonl", ".json", ".txt", ".md", ".log", ".record"}   # *.jsonl.record: subagent call log
WEB_DIRS = ("gemini-web", "claude-web")   # readable exports of hosted browser chats, placed by the participant
WEB_SUFFIXES = {".md", ".txt"}

PATTERNS = [
    ("google-api-key", re.compile(r"AIza[0-9A-Za-z_\-]{30,}")),
    ("nvidia-api-key", re.compile(r"nvapi-[0-9A-Za-z_\-]{20,}")),
    ("anthropic-api-key", re.compile(r"sk-ant-[0-9A-Za-z_\-]{20,}")),
    ("openai-style-key", re.compile(r"\bsk-[0-9A-Za-z_\-]{20,}")),
    # group 1, when present, is a prefix that is kept; only the value after it is replaced
    ("bearer-token", re.compile(r"(?i)(bearer )(?!\[REDACTED)[0-9A-Za-z._\-]{20,}")),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("auth-header", re.compile(r'(?i)("(?:authorization|x-api-key|api-key|cookie)": ")(?!\[REDACTED)[^"\\]{8,}')),
    ("key-assignment", re.compile(r"(API_KEY_\d+=)(?!\[REDACTED)[0-9A-Za-z_\-]{16,}")),
    # an address may follow a JSON escape such as \n: never start inside the escape, but do start after it
    ("email", re.compile(r"(?:(?<=\\[ntr])|(?<![\w.+\-\\]))[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
                         r"\.[A-Za-z]{2,}\b")),
]
LOOSE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
EMAIL_KEEP = {"noreply@anthropic.com"}   # public commit-attribution address, not personal data


def project_dir() -> Path:
    encoded = re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))
    return Path(os.environ.get("USERPROFILE") or Path.home()) / ".claude" / "projects" / encoded


def redact(text: str, counts: Counter) -> str:
    for kind, pattern in PATTERNS:
        def swap(match: re.Match, kind: str = kind) -> str:
            if kind == "email" and match.group(0).lower() in EMAIL_KEEP:
                return match.group(0)
            counts[kind] += 1
            prefix = match.group(1) if pattern.groups else ""
            return f"{prefix}[REDACTED:{kind}]"
        text = pattern.sub(swap, text)
    return text


def stage(source: Path) -> dict[str, Counter]:
    if TOOL_DIR.exists():
        shutil.rmtree(TOOL_DIR)   # only the copied Claude Code traces; the web-chat exports stay
    TOOL_DIR.mkdir(parents=True)
    report: dict[str, Counter] = {}
    sessions = sorted(p for p in source.glob("*.jsonl") if p.stat().st_size > 0)
    files = []
    for session in sessions:
        files.append(session)
        folder = source / session.stem
        if folder.is_dir():
            files += sorted(p for p in folder.rglob("*") if p.is_file())
    for path in files:
        rel = path.relative_to(source)
        if rel.parts[0] in SKIP:
            continue
        target = TOOL_DIR / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in TEXT_SUFFIXES:
            counts: Counter = Counter()
            text = redact(path.read_text(encoding="utf-8", errors="replace"), counts)
            target.write_text(text, encoding="utf-8", newline="")
            if counts:
                report[rel.as_posix()] = counts
            if path.name.endswith((".jsonl", ".jsonl.record")):
                for number, line in enumerate(text.splitlines(), 1):
                    if line.strip():
                        json.loads(line)   # redaction must keep every record valid JSON
        else:
            shutil.copy2(path, target)
            print(f"  copied as is (not text, inspect by hand): {rel.as_posix()}")
    print(f"staged {len(sessions)} session files and {len(files) - len(sessions)} associated files "
          f"from {source.name}")
    return report


def stage_web() -> dict[str, Counter]:
    """Redact the participant's hosted-chat exports in place; they are the staged copies."""
    report: dict[str, Counter] = {}
    for name in WEB_DIRS:
        folder = STAGE / name
        if not folder.is_dir():
            continue
        found = 0
        for path in sorted(folder.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(STAGE).as_posix()
            if path.suffix.lower() not in WEB_SUFFIXES:
                print(f"  left out of the zip (only .md/.txt exports are included): {rel}")
                continue
            found += 1
            counts: Counter = Counter()
            text = path.read_text(encoding="utf-8", errors="replace")
            clean = redact(text, counts)
            if clean != text:
                path.write_text(clean, encoding="utf-8", newline="")
                report[rel] = counts
        print(f"staged {found} readable export(s) from agent-trace/{name}/")
    return report


def included(path: Path) -> bool:
    """What goes into agent-trace.zip: the Claude Code traces and the .md/.txt web-chat exports."""
    parts = path.relative_to(STAGE).parts
    if parts[0] == TOOL_DIR.name:
        return True
    return parts[0] in WEB_DIRS and path.suffix.lower() in WEB_SUFFIXES


def zip_folder(folder: Path, target: Path) -> None:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and included(path):
                archive.write(path, path.relative_to(folder.parent).as_posix())


def check(target: Path) -> list[str]:
    with zipfile.ZipFile(target) as archive:
        bad = archive.testzip()
        names = archive.namelist()
    size = target.stat().st_size
    print(f"{target.name}: {size / 1e6:.2f} MB ({'under' if size < LIMIT else 'OVER'} 50 MB), {len(names)} entries, "
          f"CRC {'ok' if bad is None else 'BAD ' + bad}")
    if bad is not None or size >= LIMIT:
        raise SystemExit(1)
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage, redact and zip the Claude Code traces.")
    parser.add_argument("--project-dir", type=Path, default=None)
    args = parser.parse_args()
    source = args.project_dir or project_dir()
    if not source.is_dir():
        print("no Claude Code project folder at", source)
        return 1

    report = stage(source)
    report.update(stage_web())
    totals = Counter()
    for rel, counts in sorted(report.items()):
        totals.update(counts)
        print(f"  redacted in {rel}: " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())))
    print("redactions:", dict(totals) or "none")
    leftover = []
    for p in STAGE.rglob("*"):
        if p.is_file() and included(p) and p.suffix in TEXT_SUFFIXES:
            text = p.read_text(encoding="utf-8")
            plain = re.sub(r"\\[ntr]", " ", text)   # "\n@pytest.fixture" is not an address
            loose = [m for m in LOOSE_EMAIL.findall(plain) if m.lower() not in EMAIL_KEEP]
            if redact(text, Counter()) != text or loose:
                leftover.append(p.relative_to(STAGE).as_posix())
    if leftover:
        print("STOP: still sensitive after redaction:", leftover)
        return 1

    log = ROOT / "log.txt"
    log_counts: Counter = Counter()
    redact(log.read_text(encoding="utf-8"), log_counts)
    print("log.txt scan:", dict(log_counts) or "clean",
          "(warning only; log.txt is append-only and is not rewritten)" if log_counts else "")

    for old in (TRACE_ZIP, OUTER_ZIP):
        if old.exists():
            old.unlink()
    zip_folder(STAGE, TRACE_ZIP)
    names = check(TRACE_ZIP)
    print("  tools in agent-trace.zip:", sorted({n.split("/")[1] for n in names}))
    with zipfile.ZipFile(OUTER_ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.write(log, "log.txt")
        archive.write(TRACE_ZIP, "agent-trace.zip")
    names = check(OUTER_ZIP)
    print("  chat_transcript.zip root:", names)
    if sorted(names) != ["agent-trace.zip", "log.txt"]:
        print("STOP: chat_transcript.zip must hold exactly log.txt and agent-trace.zip")
        return 1
    with zipfile.ZipFile(OUTER_ZIP) as outer, outer.open("agent-trace.zip") as inner_file:
        import io
        inner = zipfile.ZipFile(io.BytesIO(inner_file.read()))
        print("  inner agent-trace.zip opens:", inner.testzip() is None, f"({len(inner.namelist())} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
