"""SQLite persistence for trade events, pending orders, stream lifecycle, and vision costs."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class EventStore:
    """Thread-safe SQLite storage for events and vision API usage."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    instrument TEXT,
                    side TEXT,
                    size TEXT,
                    confidence REAL,
                    frame_path TEXT,
                    provider TEXT,
                    cost REAL NOT NULL DEFAULT 0.0,
                    details TEXT
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_stream_ts ON events (stream_id, ts);"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vision_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    stream_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    cost REAL NOT NULL DEFAULT 0.0,
                    panel_visible INTEGER,
                    fallback_mode INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    error TEXT
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vision_stream_ts ON vision_calls (stream_id, ts);"
            )
            self._conn.commit()

    def record_event(
        self,
        *,
        stream_id: str,
        kind: str,
        instrument: str | None = None,
        side: str | None = None,
        size: str | None = None,
        confidence: float | None = None,
        frame_path: str | None = None,
        provider: str | None = None,
        cost: float = 0.0,
        details: dict[str, Any] | str | None = None,
        ts: str | None = None,
    ) -> int:
        ts_val = ts or utc_now_iso()
        details_str: str | None
        if isinstance(details, dict):
            details_str = json.dumps(details, ensure_ascii=False)
        else:
            details_str = details

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO events (
                    ts, stream_id, kind, instrument, side, size,
                    confidence, frame_path, provider, cost, details
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_val,
                    stream_id,
                    kind,
                    instrument,
                    side,
                    size,
                    confidence,
                    frame_path,
                    provider,
                    float(cost),
                    details_str,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def record_vision_call(
        self,
        *,
        stream_id: str,
        provider: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost: float = 0.0,
        panel_visible: bool | None = None,
        fallback_mode: bool = False,
        latency_ms: float = 0.0,
        error: str | None = None,
        ts: str | None = None,
    ) -> int:
        ts_val = ts or utc_now_iso()
        panel_int = None if panel_visible is None else int(bool(panel_visible))
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO vision_calls (
                    ts, stream_id, provider, model, input_tokens, output_tokens,
                    cost, panel_visible, fallback_mode, latency_ms, error
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts_val,
                    stream_id,
                    provider,
                    model,
                    int(input_tokens),
                    int(output_tokens),
                    float(cost),
                    panel_int,
                    int(bool(fallback_mode)),
                    float(latency_ms),
                    error,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid or 0)

    def stream_call_count(self, stream_id: str, provider: str | None = None) -> int:
        """Count a stream's vision calls, optionally for one provider only."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM vision_calls "
                "WHERE stream_id = ? AND (? IS NULL OR provider = ?)",
                (stream_id, provider, provider),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def stream_cost(self, stream_id: str) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost), 0.0) AS total FROM vision_calls WHERE stream_id = ?",
                (stream_id,),
            ).fetchone()
            return float(row["total"]) if row else 0.0

    def recent_events(
        self, stream_id: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._lock:
            if stream_id:
                rows = self._conn.execute(
                    "SELECT * FROM events WHERE stream_id = ? ORDER BY id DESC LIMIT ?",
                    (stream_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
