"""Tier 1 evaluator: clean on the published sample answers, and catches deliberate breakage."""

import csv
import json

import pytest

from data.store import DATASET_DIR
from evaluation.tier1 import HEADER, evaluate


@pytest.fixture(scope="module")
def rows():
    with open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(tmp_path, rows, header=HEADER):
    path = tmp_path / "out.csv"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_published_samples_have_no_errors(tmp_path, rows):
    report = evaluate(write(tmp_path, rows), sample=True)
    assert report["file_errors"] == [] and report["cases_with_errors"] == 0


def errors_for(tmp_path, rows, case_id):
    return evaluate(write(tmp_path, rows), sample=True)["cases"][case_id]["errors"]


def test_money_and_evidence_breakage_is_caught(tmp_path, rows):
    broken = [dict(r) for r in rows]
    first = broken[0]                                   # case_01
    first["unallocated_budget_usd"] = "16"
    refs = json.loads(first["evidence_refs_json"])
    refs.append({"source_id": "outcome-report_999999", "detail": "made up"})
    first["evidence_refs_json"] = json.dumps(refs)
    errors = errors_for(tmp_path, broken, "case_01")
    assert any("budget is 180" in e for e in errors)
    assert any("outcome-report_999999 does not exist" in e for e in errors)


def test_ineligible_scope_and_bad_comparison_are_caught(tmp_path, rows):
    broken = [dict(r) for r in rows]
    first = broken[0]
    first["comparisons_json"] = json.dumps([{"status": "analyzed", "comparison_id": "ab-test_01",
                                             "arms": ["arm_01", "arm_77"], "finding": "x"}])
    alloc = json.loads(first["allocations_json"])
    alloc[0]["scope"]["scope_id"] = "scope_1"
    first["allocations_json"] = json.dumps(alloc)
    errors = errors_for(tmp_path, broken, "case_01")
    assert any("not eligible" in e for e in errors)
    assert any("not the recorded arms" in e for e in errors)


def test_file_level_errors(tmp_path, rows):
    report = evaluate(write(tmp_path, rows[1:] + rows[:1] + rows[:1]), sample=True)
    assert any("appears 2 times" in e for e in report["file_errors"])
    report = evaluate(write(tmp_path, rows[1:]), sample=True)
    assert any("have no row" in e for e in report["file_errors"])
    report = evaluate(write(tmp_path, rows, header=HEADER[:-1]), sample=True)
    assert any("header" in e for e in report["file_errors"])
