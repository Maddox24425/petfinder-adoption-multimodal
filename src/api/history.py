from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import uuid

import pymysql


CREATE_TABLE_SQL_SQLITE = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    species TEXT NOT NULL,
    age_months REAL NOT NULL,
    breed_name TEXT NOT NULL,
    state_name TEXT NOT NULL,
    fee REAL NOT NULL,
    has_image INTEGER NOT NULL,
    predicted_tier INTEGER NOT NULL,
    predicted_label TEXT NOT NULL,
    expected_score REAL NOT NULL,
    predictive_entropy REAL NOT NULL,
    epistemic_mi REAL NOT NULL,
    low_confidence_flag INTEGER NOT NULL,
    latency_ms REAL NOT NULL
)
"""

CREATE_TABLE_SQL_MYSQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id VARCHAR(36) PRIMARY KEY,
    created_at VARCHAR(40) NOT NULL,
    species VARCHAR(16) NOT NULL,
    age_months DOUBLE NOT NULL,
    breed_name VARCHAR(128) NOT NULL,
    state_name VARCHAR(128) NOT NULL,
    fee DOUBLE NOT NULL,
    has_image TINYINT(1) NOT NULL,
    predicted_tier INT NOT NULL,
    predicted_label VARCHAR(64) NOT NULL,
    expected_score DOUBLE NOT NULL,
    predictive_entropy DOUBLE NOT NULL,
    epistemic_mi DOUBLE NOT NULL,
    low_confidence_flag TINYINT(1) NOT NULL,
    latency_ms DOUBLE NOT NULL,
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

SELECT_COLUMNS = (
    "id, created_at, species, age_months, breed_name, state_name, fee, "
    "has_image, predicted_tier, predicted_label, expected_score, "
    "predictive_entropy, epistemic_mi, low_confidence_flag, latency_ms"
)


class PredictionHistoryStore:
    """Stores recent inference runs in MySQL when enabled, with automatic SQLite fallback."""

    def __init__(self, sqlite_path: Path):
        self.sqlite_path = Path(sqlite_path)
        self.backend_name = "sqlite"
        self._mysql_kwargs: dict | None = None

        requested = os.getenv("HISTORY_BACKEND", "auto").strip().lower()
        if requested in ("mysql", "auto") and os.getenv("MYSQL_HOST"):
            if self._try_init_mysql():
                self.backend_name = "mysql"
                return
            if requested == "mysql":
                print("Warning: MYSQL history requested but unreachable; falling back to SQLite.")

        self._init_sqlite()

    def _try_init_mysql(self) -> bool:
        kwargs = {
            "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
            "port": int(os.getenv("MYSQL_PORT", "3306")),
            "user": os.getenv("MYSQL_USER", "petfinder_user"),
            "password": os.getenv("MYSQL_PASSWORD", "petfinder_pass"),
            "database": os.getenv("MYSQL_DATABASE", "petfinder"),
            "connect_timeout": 2,
            "autocommit": True,
            "cursorclass": pymysql.cursors.DictCursor,
        }
        try:
            conn = pymysql.connect(**kwargs)
            try:
                with conn.cursor() as cur:
                    cur.execute(CREATE_TABLE_SQL_MYSQL)
            finally:
                conn.close()
            self._mysql_kwargs = kwargs
            return True
        except Exception:
            return False

    def _init_sqlite(self) -> None:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(CREATE_TABLE_SQL_SQLITE)
            conn.commit()

    def record(self, payload: dict, result: dict) -> tuple[str, str]:
        pred_id = uuid.uuid4().hex[:12]
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        species = "Dog" if int(payload.get("Type", 1)) == 1 else "Cat"
        unc = result["uncertainty"]

        values = (
            pred_id,
            now_iso,
            species,
            float(payload.get("Age", 0)),
            str(payload.get("Breed1Name", "Unknown"))[:120],
            str(payload.get("StateName", "Unknown"))[:120],
            float(payload.get("Fee", 0)),
            1 if result["has_image"] else 0,
            int(result["predicted_tier"]),
            str(result["predicted_label"]),
            float(result["expected_score"]),
            float(unc["predictive_entropy"]),
            float(unc["epistemic_mi"]),
            1 if unc["low_confidence_flag"] else 0,
            float(result["latency_ms"]),
        )

        if self.backend_name == "mysql" and self._mysql_kwargs is not None:
            sql = f"INSERT INTO prediction_history ({SELECT_COLUMNS}) VALUES ({', '.join(['%s'] * 15)})"
            try:
                conn = pymysql.connect(**self._mysql_kwargs)
                try:
                    with conn.cursor() as cur:
                        cur.execute(sql, values)
                finally:
                    conn.close()
                return pred_id, now_iso
            except Exception:
                # Never break live inference if MySQL restarts; persist to SQLite instead.
                self._init_sqlite()
                self.backend_name = "sqlite"

        sql = f"INSERT INTO prediction_history ({SELECT_COLUMNS}) VALUES ({', '.join(['?'] * 15)})"
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute(sql, values)
            conn.commit()
        return pred_id, now_iso

    def list_recent(self, limit: int = 25) -> list[dict]:
        safe_limit = max(1, min(int(limit), 100))
        if self.backend_name == "mysql" and self._mysql_kwargs is not None:
            sql = f"SELECT {SELECT_COLUMNS} FROM prediction_history ORDER BY created_at DESC LIMIT %s"
            try:
                conn = pymysql.connect(**self._mysql_kwargs)
                try:
                    with conn.cursor() as cur:
                        cur.execute(sql, (safe_limit,))
                        rows = cur.fetchall()
                finally:
                    conn.close()
                return [self._format_row(r) for r in rows]
            except Exception:
                self._init_sqlite()
                self.backend_name = "sqlite"

        sql = f"SELECT {SELECT_COLUMNS} FROM prediction_history ORDER BY created_at DESC LIMIT ?"
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(sql, (safe_limit,)).fetchall()
        return [self._format_row(dict(r)) for r in rows]

    def clear(self) -> None:
        if self.backend_name == "mysql" and self._mysql_kwargs is not None:
            try:
                conn = pymysql.connect(**self._mysql_kwargs)
                try:
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM prediction_history")
                finally:
                    conn.close()
                return
            except Exception:
                pass
        with sqlite3.connect(self.sqlite_path) as conn:
            conn.execute("DELETE FROM prediction_history")
            conn.commit()

    @staticmethod
    def _format_row(row: dict) -> dict:
        return {
            "id": str(row["id"]),
            "created_at": str(row["created_at"]),
            "species": str(row["species"]),
            "age_months": float(row["age_months"]),
            "breed_name": str(row["breed_name"]),
            "state_name": str(row["state_name"]),
            "fee": float(row["fee"]),
            "has_image": bool(row["has_image"]),
            "predicted_tier": int(row["predicted_tier"]),
            "predicted_label": str(row["predicted_label"]),
            "expected_score": round(float(row["expected_score"]), 4),
            "predictive_entropy": round(float(row["predictive_entropy"]), 4),
            "epistemic_mi": round(float(row["epistemic_mi"]), 4),
            "low_confidence_flag": bool(row["low_confidence_flag"]),
            "latency_ms": round(float(row["latency_ms"]), 1),
        }
