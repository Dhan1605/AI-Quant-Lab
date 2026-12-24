"""SQLite persistence for generated research reports."""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "research_history.db"


def database_path() -> Path:
    configured = os.getenv("AI_QUANT_LAB_DB_PATH", "").strip()
    return Path(configured).expanduser() if configured else DEFAULT_DB_PATH


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    db_path = path or database_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(path: Optional[Path] = None) -> None:
    with _connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS research_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                report_type TEXT NOT NULL,
                tickers_json TEXT NOT NULL,
                question TEXT,
                content TEXT NOT NULL,
                created_at_utc TEXT NOT NULL,
                data_timestamp TEXT,
                sources_json TEXT NOT NULL
            )
            """
        )


def save_report(
    title: str,
    report_type: str,
    tickers: List[str],
    content: str,
    question: str = "",
    data_timestamp: str = "",
    sources: Optional[List[str]] = None,
    path: Optional[Path] = None,
) -> int:
    initialize_database(path)
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect(path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO research_reports
            (title, report_type, tickers_json, question, content, created_at_utc, data_timestamp, sources_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                report_type,
                json.dumps(tickers),
                question,
                content,
                created_at,
                data_timestamp,
                json.dumps(sources or []),
            ),
        )
        return int(cursor.lastrowid)


def _row_to_dict(row: sqlite3.Row) -> Dict:
    result = dict(row)
    result["tickers"] = json.loads(result.pop("tickers_json"))
    result["sources"] = json.loads(result.pop("sources_json"))
    return result


def list_reports(path: Optional[Path] = None) -> List[Dict]:
    initialize_database(path)
    with _connect(path) as connection:
        rows = connection.execute(
            "SELECT * FROM research_reports ORDER BY created_at_utc DESC, id DESC"
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def get_report(report_id: int, path: Optional[Path] = None) -> Optional[Dict]:
    initialize_database(path)
    with _connect(path) as connection:
        row = connection.execute("SELECT * FROM research_reports WHERE id = ?", (report_id,)).fetchone()
    return _row_to_dict(row) if row else None


def delete_report(report_id: int, path: Optional[Path] = None) -> bool:
    initialize_database(path)
    with _connect(path) as connection:
        cursor = connection.execute("DELETE FROM research_reports WHERE id = ?", (report_id,))
    return cursor.rowcount > 0
