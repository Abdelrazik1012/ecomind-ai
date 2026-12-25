"""SQLite persistence for EcoMind AI.

One table, ``reports``, stores everything needed to reproduce an interaction:
the question, the answer, the mode used to produce it, the activity inputs, the
calculated footprint, the retrieved sources and a UTC timestamp.

The module opens a short-lived connection per operation instead of keeping a
global one. That keeps it safe to use from FastAPI (which may handle requests on
several threads) and from Streamlit (which reruns the script) without any extra
locking.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    id                TEXT PRIMARY KEY,
    created_at        TEXT NOT NULL,
    question          TEXT NOT NULL,
    answer            TEXT NOT NULL,
    mode              TEXT NOT NULL,
    model             TEXT,
    electricity_kwh   REAL NOT NULL DEFAULT 0,
    car_km            REAL NOT NULL DEFAULT 0,
    waste_kg          REAL NOT NULL DEFAULT 0,
    electricity_kg    REAL NOT NULL DEFAULT 0,
    transport_kg      REAL NOT NULL DEFAULT 0,
    waste_co2e_kg     REAL NOT NULL DEFAULT 0,
    total_kg          REAL NOT NULL DEFAULT 0,
    highest_category  TEXT,
    sources_json      TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_reports_created_at
    ON reports (created_at DESC);
"""


@dataclass
class ReportRecord:
    """A stored interaction, in the shape the API and the UI consume."""

    id: str
    created_at: str
    question: str
    answer: str
    mode: str
    model: str | None = None
    electricity_kwh: float = 0.0
    car_km: float = 0.0
    waste_kg: float = 0.0
    electricity_kg: float = 0.0
    transport_kg: float = 0.0
    waste_co2e_kg: float = 0.0
    total_kg: float = 0.0
    highest_category: str | None = None
    sources: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialise for JSON responses."""
        return {
            "id": self.id,
            "created_at": self.created_at,
            "question": self.question,
            "answer": self.answer,
            "mode": self.mode,
            "model": self.model,
            "inputs": {
                "electricity_kwh": self.electricity_kwh,
                "car_km": self.car_km,
                "waste_kg": self.waste_kg,
            },
            "footprint": {
                "electricity_kg": self.electricity_kg,
                "transport_kg": self.transport_kg,
                "waste_co2e_kg": self.waste_co2e_kg,
                "total_kg": self.total_kg,
                "highest_category": self.highest_category,
            },
            "sources": self.sources,
        }


class ReportDatabase:
    """Thin, explicit data-access layer around SQLite."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    # -- connection handling ------------------------------------------------
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the database file, its directory and the schema if missing."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    # -- writes -------------------------------------------------------------
    def save_report(self, record: ReportRecord) -> str:
        """Insert a report and return its id."""
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO reports (
                    id, created_at, question, answer, mode, model,
                    electricity_kwh, car_km, waste_kg,
                    electricity_kg, transport_kg, waste_co2e_kg, total_kg,
                    highest_category, sources_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.created_at,
                    record.question,
                    record.answer,
                    record.mode,
                    record.model,
                    record.electricity_kwh,
                    record.car_km,
                    record.waste_kg,
                    record.electricity_kg,
                    record.transport_kg,
                    record.waste_co2e_kg,
                    record.total_kg,
                    record.highest_category,
                    json.dumps(record.sources, ensure_ascii=False),
                ),
            )
        return record.id

    # -- reads --------------------------------------------------------------
    def list_reports(self, limit: int = 10) -> list[ReportRecord]:
        """Most recent reports first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM reports ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def get_report(self, report_id: str) -> ReportRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM reports WHERE id = ?", (report_id,)
            ).fetchone()
        return self._row_to_record(row) if row else None

    def count_reports(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS n FROM reports").fetchone()
        return int(row["n"]) if row else 0

    def clear(self) -> None:
        """Delete every report. Used by the tests and by a UI reset button."""
        with self._connect() as connection:
            connection.execute("DELETE FROM reports")

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ReportRecord:
        try:
            sources = json.loads(row["sources_json"] or "[]")
        except json.JSONDecodeError:
            sources = []
        return ReportRecord(
            id=row["id"],
            created_at=row["created_at"],
            question=row["question"],
            answer=row["answer"],
            mode=row["mode"],
            model=row["model"],
            electricity_kwh=row["electricity_kwh"],
            car_km=row["car_km"],
            waste_kg=row["waste_kg"],
            electricity_kg=row["electricity_kg"],
            transport_kg=row["transport_kg"],
            waste_co2e_kg=row["waste_co2e_kg"],
            total_kg=row["total_kg"],
            highest_category=row["highest_category"],
            sources=sources if isinstance(sources, list) else [],
        )


def new_report_id() -> str:
    """Generate a unique, collision-safe report identifier."""
    return uuid.uuid4().hex


def utc_now_iso() -> str:
    """Current UTC time as an ISO-8601 string with a ``Z``-style offset."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
