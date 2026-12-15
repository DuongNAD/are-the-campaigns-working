"""Shared fixtures: a tiny synthetic dataset with the real table schemas.

The worked samples never exercise several rules (deliveries or reports after as_of, several
reports per delivery, pooled deliveries, future or superseded ad limits). These fixtures
build small cases that do, in a temporary folder, so the real dataset is never touched.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from data.store import DATASET_DIR, REQUEST_FIELDS, TABLES

SCHEMAS: dict[str, str] = {}


def _schemas() -> dict[str, str]:
    if not SCHEMAS:
        for table in TABLES:
            uri = (DATASET_DIR / f"{table}.sqlite").resolve().as_uri() + "?mode=ro"
            con = sqlite3.connect(uri, uri=True)
            SCHEMAS[table] = con.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0]
            con.close()
    return SCHEMAS


def build_dataset(root: Path, rows: dict[str, list[dict]], requests: list[dict]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for table, sql in _schemas().items():
        con = sqlite3.connect(root / f"{table}.sqlite")
        con.execute(sql)
        for row in rows.get(table, []):
            cols = list(row)
            con.execute(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                        [row[c] for c in cols])
        con.commit()
        con.close()
    with open(root / "marketing_requests.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REQUEST_FIELDS)
        writer.writeheader()
        for request in requests:
            writer.writerow({f: request.get(f, "") for f in REQUEST_FIELDS})
    (root / "campaign_briefs").mkdir(exist_ok=True)
    return root


def request_row(**overrides) -> dict:
    row = {
        "case_id": "case_t1", "campaign_id": "campaign_t", "question": "Test question.",
        "as_of": "2026-03-10", "decision_deadline": "2026-03-12", "budget_usd": "100",
        "objective": "cost_per_outcome", "success_event": "order", "outcome_value_usd": "",
        "incentive_cost_usd": "", "secondary_metric": "return_rate", "secondary_operator": "<=",
        "secondary_limit_pct": "10",
    }
    row.update(overrides)
    return row


def scope(scope_id, eligible=1, cap=100.0, case_id="case_t1"):
    return {"scope_id": scope_id, "case_id": case_id, "country": "US", "region": "R",
            "audience": "A", "platform": "P", "channel": "C", "eligible": eligible, "max_spend_usd": cap}


def delivery(delivery_id, scope_id, ad_id, date="2026-03-01", spend=50.0):
    return {"delivery_id": delivery_id, "scope_id": scope_id, "ad_id": ad_id, "delivery_date": date,
            "impressions": 1000, "clicks": 50, "spend_usd": spend}


def outcome(report_id, delivery_id, count, reported_on="2026-03-05", event="order", stage="outcome",
            settles_on=None):
    return {"report_id": report_id, "delivery_id": delivery_id, "event": event, "stage": stage,
            "count": count, "reported_on": reported_on, "settles_on": settles_on}


def secondary(report_id, delivery_id, numerator, denominator, reported_on="2026-03-05",
              metric="return_rate", settles_on=None):
    return {"report_id": report_id, "delivery_id": delivery_id, "metric": metric,
            "numerator": numerator, "denominator": denominator, "window_days": 7,
            "reported_on": reported_on, "settles_on": settles_on}


def ad_limit(limit_id, scope_id, ad_id, max_spend, effective_on="2026-03-01", reported_on="2026-03-01",
             reason="Test limit."):
    return {"limit_id": limit_id, "scope_id": scope_id, "ad_id": ad_id, "max_spend_usd": max_spend,
            "effective_on": effective_on, "reported_on": reported_on, "reason": reason}


@pytest.fixture
def make_store(tmp_path):
    from data.store import DataStore

    def _make(rows: dict[str, list[dict]], requests: list[dict] | None = None) -> DataStore:
        root = build_dataset(tmp_path / "dataset", rows, requests or [request_row()])
        return DataStore(root)

    return _make
