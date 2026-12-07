"""SQLite audit trail: every question, answer, source pages and flag is stored."""
import os
import sqlite3
from contextlib import closing
from datetime import datetime

import pandas as pd

from src.config import DB_PATH


def _connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with closing(_connect()) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                document TEXT,
                action TEXT,
                question TEXT,
                answer TEXT,
                source_pages TEXT,
                confidence REAL,
                flagged INTEGER,
                flag_reason TEXT
            )"""
        )
        conn.commit()


def log_interaction(document, action, question, answer, pages=None,
                    confidence=None, flagged=False, flag_reason=""):
    with closing(_connect()) as conn:
        conn.execute(
            """INSERT INTO audit_log
               (timestamp, document, action, question, answer, source_pages,
                confidence, flagged, flag_reason)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                datetime.now().isoformat(timespec="seconds"),
                document,
                action,
                question,
                answer,
                ", ".join(str(p) for p in (pages or [])),
                confidence,
                int(flagged),
                flag_reason,
            ),
        )
        conn.commit()


def fetch_logs(limit: int = 200) -> pd.DataFrame:
    with closing(_connect()) as conn:
        return pd.read_sql_query(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", conn, params=(limit,)
        )
