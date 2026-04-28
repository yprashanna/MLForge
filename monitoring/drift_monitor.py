"""
Production drift monitor — stores reference data in SQLite and compares
incoming production batches against it.

The reference dataset is the training data distribution. As new predictions
come in, we compare them to catch distribution shift before it tanks model perf.
"""
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import SQLITE_DB_PATH
from pipeline.drift_detector import detect_drift, summarize_drift

logger = logging.getLogger(__name__)


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist yet. Idempotent."""
    conn = _get_conn()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS reference_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            feature_name TEXT NOT NULL,
            values_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS drift_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            checked_at TEXT NOT NULL,
            n_features_checked INTEGER,
            n_features_drifted INTEGER,
            overall_drift INTEGER,
            results_json TEXT
        );

        CREATE TABLE IF NOT EXISTS prediction_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT NOT NULL,
            input_json TEXT NOT NULL,
            prediction INTEGER,
            probability REAL
        );
    """)
    conn.commit()
    conn.close()
    logger.debug("DB tables initialized")


def store_reference_data(df: pd.DataFrame):
    """
    Save the reference (training) distribution to SQLite.
    Only stores numeric columns for now — categorical drift is a TODO.
    # TODO: add categorical drift using chi-squared test
    """
    init_db()
    conn = _get_conn()
    ts = datetime.utcnow().isoformat()

    num_cols = df.select_dtypes(include="number").columns.tolist()
    for col in num_cols:
        vals = df[col].dropna().tolist()
        conn.execute(
            "INSERT INTO reference_data (created_at, feature_name, values_json) VALUES (?,?,?)",
            (ts, col, json.dumps(vals))
        )

    conn.commit()
    conn.close()
    logger.info(f"Stored reference data for {len(num_cols)} numeric features")


def load_reference_data() -> Optional[pd.DataFrame]:
    """Load the most recent reference data from SQLite."""
    init_db()
    conn = _get_conn()

    # get the most recent batch of reference data
    rows = conn.execute(
        """
        SELECT feature_name, values_json FROM reference_data
        WHERE created_at = (SELECT MAX(created_at) FROM reference_data)
        """
    ).fetchall()
    conn.close()

    if not rows:
        return None

    data = {}
    max_len = 0
    for row in rows:
        vals = json.loads(row["values_json"])
        data[row["feature_name"]] = vals
        max_len = max(max_len, len(vals))

    # pad shorter arrays — numpy doesn't like ragged arrays
    for k in data:
        if len(data[k]) < max_len:
            data[k] = data[k] + [float("nan")] * (max_len - len(data[k]))

    return pd.DataFrame(data)


def run_drift_check(production_df: pd.DataFrame) -> dict:
    """
    Compare production_df against stored reference data.
    Saves results to SQLite and returns a summary dict.
    """
    init_db()
    ref_df = load_reference_data()

    if ref_df is None:
        logger.warning("No reference data in DB — store training data first")
        return {"error": "No reference data stored yet"}

    drift_results, overall_drift = detect_drift(ref_df, production_df)

    # persist to SQLite for historical tracking
    conn = _get_conn()
    results_json = json.dumps([
        {
            "feature": r.feature,
            "ks_stat": r.ks_statistic,
            "ks_pval": r.ks_pvalue,
            "psi": r.psi,
            "drift": r.drift_detected,
        }
        for r in drift_results
    ])

    conn.execute(
        """INSERT INTO drift_checks
           (checked_at, n_features_checked, n_features_drifted, overall_drift, results_json)
           VALUES (?,?,?,?,?)""",
        (
            datetime.utcnow().isoformat(),
            len(drift_results),
            sum(r.drift_detected for r in drift_results),
            int(overall_drift),
            results_json,
        )
    )
    conn.commit()
    conn.close()

    summary_df = summarize_drift(drift_results)

    return {
        "overall_drift": overall_drift,
        "n_features_checked": len(drift_results),
        "n_features_drifted": sum(r.drift_detected for r in drift_results),
        "results": drift_results,
        "summary_df": summary_df,
    }


def log_prediction(input_data: dict, prediction: int, probability: float):
    """Log individual predictions — useful for tracking production distribution over time."""
    init_db()
    conn = _get_conn()
    conn.execute(
        "INSERT INTO prediction_log (logged_at, input_json, prediction, probability) VALUES (?,?,?,?)",
        (datetime.utcnow().isoformat(), json.dumps(input_data), prediction, probability)
    )
    conn.commit()
    conn.close()


def get_recent_drift_checks(n: int = 10) -> list[dict]:
    """Fetch the N most recent drift check results."""
    init_db()
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM drift_checks ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_prediction_volume_by_day() -> pd.DataFrame:
    """Daily prediction counts — for the monitoring dashboard."""
    init_db()
    conn = _get_conn()
    rows = conn.execute(
        """
        SELECT date(logged_at) as day, COUNT(*) as count,
               AVG(probability) as avg_prob
        FROM prediction_log
        GROUP BY day ORDER BY day DESC LIMIT 30
        """
    ).fetchall()
    conn.close()
    return pd.DataFrame([dict(r) for r in rows])
