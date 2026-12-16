"""SQLite persistence layer for SVM image scan history."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "scan_history.db"

CREATE_SCAN_HISTORY_SQL = """
CREATE TABLE IF NOT EXISTS scan_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    filepath TEXT NOT NULL,
    fft_image_path TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL,
    decision_score REAL NOT NULL,
    processing_time_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);
"""

CREATE_CREATED_AT_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_scan_history_created_at
ON scan_history (created_at DESC);
"""

CREATE_PREDICTION_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_scan_history_prediction
ON scan_history (prediction);
"""


@contextmanager
def _get_connection(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> Generator[sqlite3.Connection, None, None]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "filename": str(row["filename"]),
        "filepath": str(row["filepath"]),
        "fft_image_path": str(row["fft_image_path"]),
        "prediction": str(row["prediction"]),
        "confidence": float(row["confidence"]),
        "decision_score": float(row["decision_score"]),
        "processing_time_ms": float(row["processing_time_ms"]),
        "created_at": str(row["created_at"]),
    }


def init_db(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> Path:
    """Initialize SQLite database and create the scan_history table if missing."""
    path = Path(db_path)
    with _get_connection(path) as conn:
        conn.execute(CREATE_SCAN_HISTORY_SQL)
        conn.execute(CREATE_CREATED_AT_INDEX_SQL)
        conn.execute(CREATE_PREDICTION_INDEX_SQL)
    return path


def create_scan_record(
    *,
    filename: str,
    filepath: str,
    fft_image_path: str,
    prediction: str,
    confidence: float,
    decision_score: float,
    processing_time_ms: float,
    created_at: Optional[str] = None,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """Insert a new scan result into scan_history and return the stored record."""
    timestamp = created_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_history (
                filename,
                filepath,
                fft_image_path,
                prediction,
                confidence,
                decision_score,
                processing_time_ms,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                filepath,
                fft_image_path,
                prediction,
                round(float(confidence), 2),
                round(float(decision_score), 6),
                round(float(processing_time_ms), 2),
                timestamp,
            ),
        )
        new_id = int(cursor.lastrowid)
        row = conn.execute("SELECT * FROM scan_history WHERE id = ?", (new_id,)).fetchone()
        if row is None:
            raise RuntimeError("Failed to fetch newly inserted scan_history record.")
        return _row_to_dict(row)


def list_scan_records(
    *,
    prediction: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = 200,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> List[Dict[str, Any]]:
    """List scan history records ordered newest first with optional category and filename filters."""
    safe_limit = max(1, min(int(limit), 500))
    clauses: List[str] = []
    params: List[Any] = []

    if prediction and prediction.strip() and prediction.strip().lower() != "all":
        clauses.append("prediction = ?")
        params.append(prediction.strip())

    if search and search.strip():
        escaped = (
            search.strip()
            .lower()
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        clauses.append("LOWER(filename) LIKE ? ESCAPE '\\'")
        params.append(f"%{escaped}%")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"""
        SELECT * FROM scan_history
        {where_sql}
        ORDER BY id DESC
        LIMIT ?
    """
    params.append(safe_limit)

    with _get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_scan_record(
    scan_id: int,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Retrieve a single scan_history record by its ID."""
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM scan_history WHERE id = ?", (int(scan_id),)).fetchone()
    return _row_to_dict(row) if row is not None else None


def delete_scan_record(
    scan_id: int,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
) -> Optional[Dict[str, Any]]:
    """Delete a scan_history record by ID and return the deleted record if it existed."""
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM scan_history WHERE id = ?", (int(scan_id),)).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM scan_history WHERE id = ?", (int(scan_id),))
    return _row_to_dict(row)


def get_history_summary(db_path: Union[str, Path] = DEFAULT_DB_PATH) -> Dict[str, Any]:
    """Compute aggregate counts and averages across scan_history."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN prediction = 'AI-Generated' THEN 1 ELSE 0 END) AS ai_count,
                SUM(CASE WHEN prediction = 'Real' THEN 1 ELSE 0 END) AS real_count,
                AVG(confidence) AS avg_confidence,
                AVG(processing_time_ms) AS avg_processing_time_ms
            FROM scan_history
            """
        ).fetchone()
    if row is None:
        return {
            "total": 0,
            "ai_count": 0,
            "real_count": 0,
            "avg_confidence": 0.0,
            "avg_processing_time_ms": 0.0,
        }
    return {
        "total": int(row["total"] or 0),
        "ai_count": int(row["ai_count"] or 0),
        "real_count": int(row["real_count"] or 0),
        "avg_confidence": round(float(row["avg_confidence"] or 0.0), 2),
        "avg_processing_time_ms": round(float(row["avg_processing_time_ms"] or 0.0), 2),
    }
