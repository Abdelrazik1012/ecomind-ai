"""Tests for the SQLite persistence layer."""

from __future__ import annotations

from pathlib import Path

from app.database import ReportDatabase, ReportRecord, new_report_id, utc_now_iso


def make_record(**overrides) -> ReportRecord:
    base = ReportRecord(
        id=new_report_id(),
        created_at=utc_now_iso(),
        question="How can I save water?",
        answer="Shorten your showers.",
        mode="demo",
        model=None,
        electricity_kwh=100.0,
        car_km=50.0,
        waste_kg=10.0,
        electricity_kg=45.0,
        transport_kg=9.6,
        waste_co2e_kg=5.8,
        total_kg=60.4,
        highest_category="Electricity",
        sources=[
            {"document": "water.md", "heading": "Showers and baths", "score": 0.31}
        ],
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


def test_initialize_creates_the_database_file(tmp_path: Path):
    path = tmp_path / "nested" / "reports.db"
    db = ReportDatabase(path)
    db.initialize()
    assert path.exists()


def test_initialize_is_idempotent(database: ReportDatabase):
    database.initialize()
    database.initialize()
    assert database.count_reports() == 0


def test_save_and_get_roundtrip(database: ReportDatabase):
    record = make_record()
    assert database.save_report(record) == record.id

    loaded = database.get_report(record.id)
    assert loaded is not None
    assert loaded.question == record.question
    assert loaded.answer == record.answer
    assert loaded.total_kg == record.total_kg
    assert loaded.sources == record.sources
    assert loaded.highest_category == "Electricity"


def test_list_returns_newest_first(database: ReportDatabase):
    older = make_record(created_at="2026-01-01T10:00:00+00:00", question="older")
    newer = make_record(created_at="2026-02-01T10:00:00+00:00", question="newer")
    database.save_report(older)
    database.save_report(newer)

    listed = database.list_reports(10)
    assert [record.question for record in listed] == ["newer", "older"]


def test_list_respects_limit(database: ReportDatabase):
    for index in range(5):
        database.save_report(make_record(question=f"q{index}"))
    assert len(database.list_reports(2)) == 2


def test_count_and_clear(database: ReportDatabase):
    database.save_report(make_record())
    database.save_report(make_record())
    assert database.count_reports() == 2
    database.clear()
    assert database.count_reports() == 0


def test_get_unknown_report_returns_none(database: ReportDatabase):
    assert database.get_report("does-not-exist") is None


def test_to_dict_shape_matches_the_api(database: ReportDatabase):
    record = make_record()
    payload = record.to_dict()
    assert set(payload) == {
        "id",
        "created_at",
        "question",
        "answer",
        "mode",
        "model",
        "inputs",
        "footprint",
        "sources",
    }
    assert payload["footprint"]["total_kg"] == record.total_kg
    assert payload["footprint"]["waste_co2e_kg"] == record.waste_co2e_kg


def test_report_ids_are_unique():
    assert len({new_report_id() for _ in range(50)}) == 50
