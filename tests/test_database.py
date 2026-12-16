"""Unit tests for SQLite scan_history persistence layer."""

from __future__ import annotations

from pathlib import Path

import database


def test_init_and_crud_scan_history(tmp_path: Path) -> None:
    db_file = tmp_path / "test_history.db"
    database.init_db(db_file)

    rec1 = database.create_scan_record(
        filename="ai_portrait.png",
        filepath="/static/uploads/scan_1.png",
        fft_image_path="/static/eval/fft_1.png",
        prediction="AI-Generated",
        confidence=93.45,
        decision_score=-1.8421,
        processing_time_ms=42.7,
        db_path=db_file,
    )
    rec2 = database.create_scan_record(
        filename="real_street.jpg",
        filepath="/static/uploads/scan_2.jpg",
        fft_image_path="/static/eval/fft_2.png",
        prediction="Real",
        confidence=88.10,
        decision_score=1.2134,
        processing_time_ms=35.3,
        db_path=db_file,
    )

    assert rec1["id"] == 1
    assert rec2["id"] == 2
    assert rec1["decision_score"] == -1.8421

    # Ordered newest first
    all_rows = database.list_scan_records(db_path=db_file)
    assert [r["id"] for r in all_rows] == [2, 1]

    # Filter by prediction category
    ai_only = database.list_scan_records(prediction="AI-Generated", db_path=db_file)
    assert len(ai_only) == 1
    assert ai_only[0]["filename"] == "ai_portrait.png"

    # Search by filename substring (parameterized, case-insensitive)
    searched = database.list_scan_records(search="STREET", db_path=db_file)
    assert len(searched) == 1
    assert searched[0]["id"] == 2

    # Summary statistics
    summary = database.get_history_summary(db_path=db_file)
    assert summary["total"] == 2
    assert summary["ai_count"] == 1
    assert summary["real_count"] == 1
    assert summary["avg_processing_time_ms"] == 39.0

    # Delete & verify removal
    deleted = database.delete_scan_record(1, db_path=db_file)
    assert deleted is not None
    assert deleted["id"] == 1
    assert database.get_scan_record(1, db_path=db_file) is None
    assert database.delete_scan_record(999, db_path=db_file) is None


def test_search_handles_sql_injection_payload_safely(tmp_path: Path) -> None:
    db_file = tmp_path / "sqli_test.db"
    database.init_db(db_file)
    database.create_scan_record(
        filename="safe.png",
        filepath="/static/uploads/s.png",
        fft_image_path="/static/eval/f.png",
        prediction="Real",
        confidence=90.0,
        decision_score=1.5,
        processing_time_ms=20.0,
        db_path=db_file,
    )

    rows = database.list_scan_records(search="' OR '1'='1", db_path=db_file)
    assert rows == []
    assert len(database.list_scan_records(db_path=db_file)) == 1


def test_search_escapes_like_wildcards(tmp_path: Path) -> None:
    db_file = tmp_path / "like_escape.db"
    database.init_db(db_file)
    database.create_scan_record(
        filename="photo_alpha.png",
        filepath="/static/uploads/1.png",
        fft_image_path="/static/eval/f1.png",
        prediction="Real",
        confidence=91.0,
        decision_score=1.2,
        processing_time_ms=15.0,
        db_path=db_file,
    )
    database.create_scan_record(
        filename="photoXalpha.png",
        filepath="/static/uploads/2.png",
        fft_image_path="/static/eval/f2.png",
        prediction="AI-Generated",
        confidence=89.0,
        decision_score=-1.1,
        processing_time_ms=16.0,
        db_path=db_file,
    )

    # Literal underscore should only match photo_alpha.png, not photoXalpha.png
    underscore_matches = database.list_scan_records(search="photo_alpha", db_path=db_file)
    assert [r["filename"] for r in underscore_matches] == ["photo_alpha.png"]
    assert database.list_scan_records(search="%", db_path=db_file) == []
