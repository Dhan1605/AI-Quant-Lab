"""SQLite persistence for Phase 3 model metadata and predictions."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from app.database import database_path


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    selected = path or database_path()
    selected.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(selected))
    connection.row_factory = sqlite3.Row
    return connection


def initialize_ml_tables(path: Optional[Path] = None) -> None:
    with _connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ml_model_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                feature_version TEXT NOT NULL,
                feature_config_json TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                train_start TEXT,
                train_end TEXT,
                test_start TEXT,
                test_end TEXT,
                training_rows INTEGER NOT NULL,
                trained_at_utc TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS ml_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT NOT NULL,
                model_run_id INTEGER,
                model_name TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                prediction_date TEXT NOT NULL,
                latest_market_data_date TEXT NOT NULL,
                probability_positive REAL NOT NULL,
                probability_non_positive REAL NOT NULL,
                predicted_class INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL,
                FOREIGN KEY(model_run_id) REFERENCES ml_model_runs(id)
            )
            """
        )


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    try:
        if value != value:
            return None
    except Exception:
        pass
    return value


def save_model_run(
    ticker: str,
    model_name: str,
    model_version: str,
    horizon: int,
    feature_version: str,
    feature_config: Dict,
    metrics: Dict,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
    training_rows: int,
    trained_at_utc: str,
    path: Optional[Path] = None,
) -> int:
    initialize_ml_tables(path)
    with _connect(path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO ml_model_runs
            (ticker, model_name, model_version, horizon, feature_version,
             feature_config_json, metrics_json, train_start, train_end,
             test_start, test_end, training_rows, trained_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker, model_name, model_version, horizon, feature_version,
                json.dumps(_json_safe(feature_config), sort_keys=True),
                json.dumps(_json_safe(metrics), sort_keys=True),
                train_start, train_end, test_start, test_end,
                training_rows, trained_at_utc,
            ),
        )
        return int(cursor.lastrowid)


def save_prediction(
    ticker: str,
    model_run_id: Optional[int],
    prediction: Dict,
    path: Optional[Path] = None,
) -> int:
    initialize_ml_tables(path)
    with _connect(path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO ml_predictions
            (ticker, model_run_id, model_name, horizon, prediction_date,
             latest_market_data_date, probability_positive,
             probability_non_positive, predicted_class, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticker, model_run_id, prediction["model"], prediction["horizon"],
                prediction["prediction_date"], prediction["latest_market_data_date"],
                prediction["probability_positive"], prediction["probability_non_positive"],
                prediction["prediction"], datetime.now(timezone.utc).isoformat(),
            ),
        )
        return int(cursor.lastrowid)


def list_predictions(ticker: Optional[str] = None, path: Optional[Path] = None) -> List[Dict]:
    initialize_ml_tables(path)
    query = "SELECT * FROM ml_predictions"
    parameters = ()
    if ticker:
        query += " WHERE ticker = ?"
        parameters = (ticker,)
    query += " ORDER BY created_at_utc DESC, id DESC"
    with _connect(path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [dict(row) for row in rows]
