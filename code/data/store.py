"""Read-only access to the challenge dataset, with the `as_of` cutoff built into every query.

Hard rules from docs/KE-HOACH.md, section 3 and 7, enforced here so no caller can skip them:

- Deliveries: `delivery_date <= as_of`.
- Outcome and secondary reports: `reported_on <= as_of`; per delivery and event/metric,
  only the latest report by the cutoff counts (a later reconciliation replaces an older one).
- Ad limits: `reported_on <= as_of AND effective_on <= as_of`; when a (scope, ad) pair has
  several such rows, the latest by (effective_on, reported_on) wins. Not MIN: a signed
  version may raise or lower a provisional one.
- A/B tests and video segments: `reported_on <= as_of`.

The SQLite files are opened with `mode=ro`, so the dataset cannot be modified from here.
Text columns (`reason`, `measurement_definition`, ad copy, briefs) are returned as data.
"""

from __future__ import annotations

import csv
import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DATASET_DIR = Path(__file__).resolve().parents[2] / "dataset"

TABLES = (
    "ab_tests",
    "ad_limits",
    "ads",
    "case_scopes",
    "delivery_report",
    "outcome_reports",
    "secondary_reports",
    "video_segment_metrics",
)

REQUEST_FIELDS = (
    "case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd", "objective",
    "success_event", "outcome_value_usd", "incentive_cost_usd", "secondary_metric",
    "secondary_operator", "secondary_limit_pct",
)

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _number(text: str) -> float | None:
    text = (text or "").strip()
    return float(text) if text else None


@dataclass(frozen=True)
class Request:
    """One row of marketing_requests.csv (or the sample file), typed."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float

    @classmethod
    def from_row(cls, row: dict[str, str]) -> "Request":
        missing = [f for f in REQUEST_FIELDS if f not in row]
        if missing:
            raise ValueError(f"request row is missing columns {missing}")
        if not _ISO_DATE.match(row["as_of"]):
            raise ValueError(f"{row['case_id']}: as_of {row['as_of']!r} is not YYYY-MM-DD")
        return cls(
            case_id=row["case_id"],
            campaign_id=row["campaign_id"],
            question=row["question"],
            as_of=row["as_of"],
            decision_deadline=row["decision_deadline"],
            budget_usd=float(row["budget_usd"]),
            objective=row["objective"],
            success_event=row["success_event"],
            outcome_value_usd=_number(row["outcome_value_usd"]),
            incentive_cost_usd=_number(row["incentive_cost_usd"]),
            secondary_metric=row["secondary_metric"],
            secondary_operator=row["secondary_operator"],
            secondary_limit_pct=float(row["secondary_limit_pct"]),
        )


def load_requests(path: str | Path) -> dict[str, Request]:
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [Request.from_row(row) for row in csv.DictReader(handle)]
    by_id = {r.case_id: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"{path}: duplicate case_id values")
    return by_id


class DataStore:
    """Query helpers over the eight SQLite tables. One connection per thread."""

    def __init__(self, dataset_dir: str | Path = DATASET_DIR):
        self.dataset_dir = Path(dataset_dir)
        missing = [t for t in TABLES if not (self.dataset_dir / f"{t}.sqlite").is_file()]
        if missing:
            raise FileNotFoundError(f"missing tables in {self.dataset_dir}: {missing}")
        self._local = threading.local()
        self._briefs: dict[str, str] | None = None

    # ------------------------------------------------------------------ connection
    @property
    def db(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            # uri=True on the main connection makes ATTACH honour "file:...?mode=ro".
            con = sqlite3.connect("file::memory:", uri=True)
            con.row_factory = sqlite3.Row
            for table in TABLES:
                uri = (self.dataset_dir / f"{table}.sqlite").resolve().as_uri() + "?mode=ro"
                con.execute("ATTACH DATABASE ? AS " + table, (uri,))
            self._local.con = con
        return con

    def _rows(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        return [dict(row) for row in self.db.execute(sql, params)]

    @staticmethod
    def _check_date(as_of: str) -> None:
        if not _ISO_DATE.match(as_of or ""):
            raise ValueError(f"as_of {as_of!r} is not YYYY-MM-DD")

    @staticmethod
    def _marks(values: list | tuple) -> str:
        return ",".join("?" * len(values))

    # ------------------------------------------------------------------ requests and briefs
    def requests(self, sample: bool = False) -> dict[str, Request]:
        name = "sample_marketing_requests.csv" if sample else "marketing_requests.csv"
        return load_requests(self.dataset_dir / name)

    def brief(self, campaign_id: str) -> tuple[str, str] | None:
        """(file name, markdown) of the brief whose `Campaign ID` line names this campaign."""
        if self._briefs is None:
            briefs: dict[str, str] = {}
            for path in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
                text = path.read_text(encoding="utf-8")
                for found in re.findall(r"campaign_\d+", text.split("\n## ", 1)[0]):
                    briefs.setdefault(found, path.name)
            self._briefs = briefs
        name = self._briefs.get(campaign_id)
        if name is None:
            return None
        return name, (self.dataset_dir / "campaign_briefs" / name).read_text(encoding="utf-8")

    # ------------------------------------------------------------------ scopes and ads
    def scopes(self, case_id: str) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM case_scopes.case_scopes WHERE case_id = ? ORDER BY scope_id", (case_id,))

    def scope(self, scope_id: str) -> dict[str, Any] | None:
        rows = self._rows("SELECT * FROM case_scopes.case_scopes WHERE scope_id = ?", (scope_id,))
        return rows[0] if rows else None

    def ads(self, ad_ids: list[str] | tuple[str, ...]) -> dict[str, dict[str, Any]]:
        if not ad_ids:
            return {}
        rows = self._rows(
            f"SELECT * FROM ads.ads WHERE ad_id IN ({self._marks(ad_ids)})", list(ad_ids))
        return {row["ad_id"]: row for row in rows}

    # ------------------------------------------------------------------ deliveries and reports
    def deliveries(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Deliveries in these scopes that ran by the cutoff."""
        self._check_date(as_of)
        if not scope_ids:
            return []
        return self._rows(
            f"""SELECT * FROM delivery_report.delivery_report
                WHERE scope_id IN ({self._marks(scope_ids)}) AND delivery_date <= ?
                ORDER BY delivery_id""",
            [*scope_ids, as_of])

    def latest_outcomes(self, delivery_ids: list[str], event: str, as_of: str, stage: str = "outcome",
                        skip_report_ids: set[str] | None = None) -> dict[str, dict[str, Any]]:
        """Latest report per delivery for this event and stage, published by the cutoff.

        skip_report_ids: reports the case rules set aside with a quote (for example an
        operational export that does not count the qualifying outcome).
        """
        self._check_date(as_of)
        if not delivery_ids:
            return {}
        rows = self._rows(
            f"""SELECT * FROM outcome_reports.outcome_reports
                WHERE delivery_id IN ({self._marks(delivery_ids)})
                  AND event = ? AND stage = ? AND reported_on <= ?
                ORDER BY delivery_id, reported_on, report_id""",
            [*delivery_ids, event, stage, as_of])
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:  # ordered ascending, so the last row per delivery is the latest
            if skip_report_ids and row["report_id"] in skip_report_ids:
                continue
            latest[row["delivery_id"]] = row
        return latest

    def latest_secondaries(self, delivery_ids: list[str], metric: str,
                           as_of: str) -> dict[str, dict[str, Any]]:
        """Latest secondary report per delivery for this metric, published by the cutoff."""
        self._check_date(as_of)
        if not delivery_ids:
            return {}
        rows = self._rows(
            f"""SELECT * FROM secondary_reports.secondary_reports
                WHERE delivery_id IN ({self._marks(delivery_ids)})
                  AND metric = ? AND reported_on <= ?
                ORDER BY delivery_id, reported_on, report_id""",
            [*delivery_ids, metric, as_of])
        latest: dict[str, dict[str, Any]] = {}
        for row in rows:
            latest[row["delivery_id"]] = row
        return latest

    def other_secondaries(self, delivery_ids: list[str], metric: str,
                          as_of: str) -> list[dict[str, Any]]:
        """Latest secondary report per (delivery, metric) for every metric other than this one,
        published by the cutoff (audits a question names besides the request's secondary limit)."""
        self._check_date(as_of)
        if not delivery_ids:
            return []
        rows = self._rows(
            f"""SELECT * FROM secondary_reports.secondary_reports
                WHERE delivery_id IN ({self._marks(delivery_ids)})
                  AND metric <> ? AND reported_on <= ?
                ORDER BY delivery_id, metric, reported_on, report_id""",
            [*delivery_ids, metric, as_of])
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            latest[(row["delivery_id"], row["metric"])] = row
        return list(latest.values())

    def outcome_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Every outcome or funnel report for these deliveries published by the cutoff."""
        self._check_date(as_of)
        if not delivery_ids:
            return []
        return self._rows(
            f"""SELECT * FROM outcome_reports.outcome_reports
                WHERE delivery_id IN ({self._marks(delivery_ids)}) AND reported_on <= ?
                ORDER BY delivery_id, reported_on, report_id""",
            [*delivery_ids, as_of])

    def ad_limits(self, scope_ids: list[str], as_of: str) -> dict[tuple[str, str], dict[str, Any]]:
        """Ad limit in force at the cutoff for each (scope_id, ad_id) pair.

        Both reported_on and effective_on must be on or before as_of; among those, the latest
        by (effective_on, reported_on) applies.
        """
        self._check_date(as_of)
        if not scope_ids:
            return {}
        rows = self._rows(
            f"""SELECT * FROM ad_limits.ad_limits
                WHERE scope_id IN ({self._marks(scope_ids)})
                  AND reported_on <= ? AND effective_on <= ?
                ORDER BY scope_id, ad_id, effective_on, reported_on, limit_id""",
            [*scope_ids, as_of, as_of])
        in_force: dict[tuple[str, str], dict[str, Any]] = {}
        for row in rows:
            in_force[(row["scope_id"], row["ad_id"])] = row
        return in_force

    def ab_tests(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        """Every arm row of any comparison that touches these deliveries, reported by the cutoff."""
        self._check_date(as_of)
        if not delivery_ids:
            return []
        return self._rows(
            f"""SELECT * FROM ab_tests.ab_tests
                WHERE comparison_id IN (
                    SELECT comparison_id FROM ab_tests.ab_tests
                    WHERE delivery_id IN ({self._marks(delivery_ids)}))
                  AND reported_on <= ?
                ORDER BY comparison_id, arm_id, delivery_id""",
            [*delivery_ids, as_of])

    def video_segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        self._check_date(as_of)
        if not delivery_ids:
            return []
        return self._rows(
            f"""SELECT * FROM video_segment_metrics.video_segment_metrics
                WHERE delivery_id IN ({self._marks(delivery_ids)}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms, segment_report_id""",
            [*delivery_ids, as_of])

    # ------------------------------------------------------------------ evidence checks
    def source_date(self, source_id: str) -> tuple[bool, str | None]:
        """(exists, date) for an evidence ID. The date is the one the cutoff applies to.

        Used by the gate: every cited source must exist and be dated on or before as_of.
        IDs without a publication date (case, scope, ad) return (exists, None).
        """
        lookups = (
            ("outcome-report_", "SELECT reported_on FROM outcome_reports.outcome_reports WHERE report_id = ?"),
            ("secondary-report_", "SELECT reported_on FROM secondary_reports.secondary_reports WHERE report_id = ?"),
            ("ad-limit_", "SELECT max(reported_on, effective_on) FROM ad_limits.ad_limits WHERE limit_id = ?"),
            ("ab-test_", "SELECT max(reported_on) FROM ab_tests.ab_tests WHERE comparison_id = ? HAVING count(*) > 0"),
            ("arm_", "SELECT max(reported_on) FROM ab_tests.ab_tests WHERE arm_id = ? HAVING count(*) > 0"),
            ("video-segment_", "SELECT reported_on FROM video_segment_metrics.video_segment_metrics WHERE segment_report_id = ?"),
            ("delivery_", "SELECT delivery_date FROM delivery_report.delivery_report WHERE delivery_id = ?"),
            ("scope_", "SELECT NULL FROM case_scopes.case_scopes WHERE scope_id = ?"),
            ("ad_", "SELECT NULL FROM ads.ads WHERE ad_id = ?"),
        )
        for prefix, sql in lookups:
            if source_id.startswith(prefix):
                row = self.db.execute(sql, (source_id,)).fetchone()
                return (row is not None, row[0] if row is not None else None)
        return (False, None)
