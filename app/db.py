"""SQLite persistence for audit runs."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from app.config import APP_DATA_DIR, ensure_dirs

DB_PATH = APP_DATA_DIR / "audits.db"


def _connect() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_name TEXT NOT NULL,
                n_detections INTEGER NOT NULL,
                olympic_pct REAL NOT NULL,
                competitor_pct REAL NOT NULL,
                unknown_pct REAL NOT NULL,
                oos INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                result_json TEXT NOT NULL,
                annotated_path TEXT,
                report_md_path TEXT
            )
            """
        )
        conn.commit()


def insert_audit(
    *,
    source_type: str,
    source_name: str,
    result: dict[str, Any],
    annotated_path: str | None,
    report_md_path: str | None,
) -> int:
    share = result.get("shelf_share", {})
    with _connect() as conn:
        cur = conn.execute(
            """
            INSERT INTO audits (
                created_at, source_type, source_name, n_detections,
                olympic_pct, competitor_pct, unknown_pct, oos, latency_ms,
                result_json, annotated_path, report_md_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(UTC).isoformat(),
                source_type,
                source_name,
                int(result.get("n_detections", 0)),
                float(share.get("olympic_pct", 0.0)),
                float(share.get("competitor_pct", 0.0)),
                float(share.get("unknown_pct", 0.0)),
                1 if result.get("oos") else 0,
                float(result.get("latency_ms", 0.0)),
                json.dumps(result),
                annotated_path,
                report_md_path,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def list_audits(limit: int = 50) -> list[dict[str, Any]]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, created_at, source_type, source_name, n_detections, "
            "olympic_pct, competitor_pct, unknown_pct, oos, latency_ms, "
            "annotated_path, report_md_path "
            "FROM audits ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_audit(audit_id: int) -> dict[str, Any] | None:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM audits WHERE id = ?", (audit_id,)).fetchone()
    if row is None:
        return None
    data = dict(row)
    data["result"] = json.loads(data.pop("result_json"))
    return data
