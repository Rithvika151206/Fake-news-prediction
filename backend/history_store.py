"""SQLite-backed persistence for news detection history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

DB_PATH = Path(__file__).resolve().parent / "history.db"


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the detections table if it does not already exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                snippet TEXT NOT NULL,
                full_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                prob_real REAL NOT NULL,
                prob_fake REAL NOT NULL,
                word_count INTEGER NOT NULL,
                signals_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _make_snippet(text: str, max_len: int = 140) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), text.strip())
    if len(first_line) <= max_len:
        return first_line
    return first_line[: max_len - 3].rstrip() + "..."


def add_record(
    full_text: str,
    prediction: str,
    confidence: float,
    prob_real: float,
    prob_fake: float,
    word_count: int,
    signals: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Insert a new prediction record and return its serialized form."""
    created_at = datetime.now(timezone.utc).isoformat()
    snippet = _make_snippet(full_text)
    signals_json = json.dumps(signals)

    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO detections (
                created_at, snippet, full_text, prediction,
                confidence, prob_real, prob_fake, word_count, signals_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                snippet,
                full_text,
                prediction,
                confidence,
                prob_real,
                prob_fake,
                word_count,
                signals_json,
            ),
        )
        conn.commit()
        record_id = cursor.lastrowid

    return {
        "id": record_id,
        "created_at": created_at,
        "snippet": snippet,
        "full_text": full_text,
        "prediction": prediction,
        "confidence": confidence,
        "prob_real": prob_real,
        "prob_fake": prob_fake,
        "word_count": word_count,
        "signals": signals,
    }


def list_records(limit: int = 50) -> Dict[str, Any]:
    """Return recent detection records along with aggregate counts."""
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, snippet, full_text, prediction,
                   confidence, prob_real, prob_fake, word_count, signals_json
            FROM detections
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

        counts_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN prediction = 'REAL' THEN 1 ELSE 0 END) AS real_count,
                SUM(CASE WHEN prediction = 'FAKE' THEN 1 ELSE 0 END) AS fake_count
            FROM detections
            """
        ).fetchone()

    items = []
    for row in rows:
        try:
            signals = json.loads(row["signals_json"])
        except json.JSONDecodeError:
            signals = []

        items.append(
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "snippet": row["snippet"],
                "full_text": row["full_text"],
                "prediction": row["prediction"],
                "confidence": row["confidence"],
                "prob_real": row["prob_real"],
                "prob_fake": row["prob_fake"],
                "word_count": row["word_count"],
                "signals": signals,
            }
        )

    return {
        "items": items,
        "summary": {
            "total": int(counts_row["total"] or 0),
            "real": int(counts_row["real_count"] or 0),
            "fake": int(counts_row["fake_count"] or 0),
        },
    }


def delete_record(record_id: int) -> bool:
    """Delete a single history entry by id. Returns True if a row was deleted."""
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM detections WHERE id = ?", (record_id,))
        conn.commit()
        return cursor.rowcount > 0


def clear_records() -> int:
    """Delete all history records and return the number of removed rows."""
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM detections")
        conn.commit()
        return int(cursor.rowcount)
