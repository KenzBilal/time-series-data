"""
Analysis store — SQLite persistence for every opinion produced.

One row per analysis. The JSON-ish columns (rationale, indicators, signals,
metrics, forecast) are stored as TEXT and decoded back to Python objects on
read, so callers always see the same shapes they wrote.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import config
from src.utils import ensure_dirs

_JSON_COLUMNS = ("rationale", "indicators", "signals", "metrics", "forecast")
_ALLOWED_COLUMNS = (
    "symbol", "instrument_key", "name", "created_at", "verdict",
    "confidence", "score", "summary", *_JSON_COLUMNS,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol         TEXT    NOT NULL,
    instrument_key TEXT    NOT NULL,
    name           TEXT,
    created_at     TEXT    NOT NULL,
    verdict        TEXT    NOT NULL,
    confidence     INTEGER NOT NULL,
    score          REAL    NOT NULL,
    summary        TEXT,
    rationale      TEXT,
    indicators     TEXT,
    signals        TEXT,
    metrics        TEXT,
    forecast       TEXT
);
CREATE INDEX IF NOT EXISTS idx_analyses_symbol_time ON analyses (symbol, created_at);
"""


def _connect() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(config.ANALYSES_DB, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db() -> None:
    """Create the table and index if absent. Safe to call repeatedly."""
    with _connect() as conn:
        conn.executescript(_SCHEMA)


def save_analysis(record: dict) -> int:
    """Insert one analysis and return its id."""
    values = {k: v for k, v in record.items() if k in _ALLOWED_COLUMNS}
    values.setdefault("created_at", datetime.now().isoformat(timespec="seconds"))
    for col in _JSON_COLUMNS:
        if col in values:
            v = values.get(col)
            values[col] = None if v is None else json.dumps(v, default=str)

    cols = ", ".join(values)
    placeholders = ", ".join("?" for _ in values)
    with _connect() as conn:
        cur = conn.execute(
            f"INSERT INTO analyses ({cols}) VALUES ({placeholders})",
            tuple(values.values()),
        )
        return int(cur.lastrowid)


def _row_to_dict(row: sqlite3.Row) -> dict:
    out = dict(row)
    for col in _JSON_COLUMNS:
        raw = out.get(col)
        if raw is None:
            out[col] = None
        else:
            try:
                out[col] = json.loads(raw)
            except (TypeError, ValueError):
                out[col] = None
    return out


def list_analyses(limit: int = 50) -> list[dict]:
    """Newest-first list of stored analyses."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (max(1, int(limit)),)
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_analysis(analysis_id: int) -> dict | None:
    """One analysis by id, or None."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (int(analysis_id),)).fetchone()
    return _row_to_dict(row) if row else None


def count_analyses() -> int:
    with _connect() as conn:
        return int(conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0])


def delete_analysis(analysis_id: int) -> bool:
    with _connect() as conn:
        cur = conn.execute("DELETE FROM analyses WHERE id = ?", (int(analysis_id),))
        return cur.rowcount > 0
