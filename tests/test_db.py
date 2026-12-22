"""Tests for SQLite EventStore schema and cost tracking."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from app.db import EventStore


def test_events_table_has_required_columns(tmp_path: Path) -> None:
    db_file = tmp_path / "test.db"
    store = EventStore(db_file)
    try:
        store.record_event(
            stream_id="vid123",
            kind="ENTRY",
            instrument="BTCUSDT",
            side="LONG",
            size="0.5",
            confidence=0.96,
            frame_path="data/frames/alerts/a.jpg",
            provider="gemini",
            cost=0.0004,
            details={"evidence": "Positions row"},
        )
        store.record_vision_call(
            stream_id="vid123",
            provider="gemini",
            model="gemini-3.5-flash-lite",
            input_tokens=500,
            output_tokens=100,
            cost=0.0004,
            panel_visible=True,
        )
        assert store.stream_call_count("vid123") == 1
        assert abs(store.stream_cost("vid123") - 0.0004) < 1e-9

        rows = store.recent_events("vid123")
        assert len(rows) == 1
        assert rows[0]["kind"] == "ENTRY"
        assert rows[0]["instrument"] == "BTCUSDT"
    finally:
        store.close()

    with sqlite3.connect(db_file) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(events)").fetchall()]
    for required in (
        "ts",
        "stream_id",
        "kind",
        "instrument",
        "side",
        "size",
        "confidence",
        "frame_path",
        "provider",
        "cost",
    ):
        assert required in cols
