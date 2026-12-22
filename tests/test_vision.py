"""Tests for Gemini & Anthropic vision providers, shared schema, and budget caps."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import VisionConfig
from app.db import EventStore
from app.vision import (
    AnthropicVisionProvider,
    GeminiVisionProvider,
    PositionItem,
    VisionAnalyzer,
    VisionBudgetExceeded,
    VisionBudgetGuard,
    VisionResult,
)


def test_vision_budget_guard_minute_and_stream_caps() -> None:
    now = [100.0]
    guard = VisionBudgetGuard(max_per_minute=2, max_per_stream=3, clock=lambda: now[0])

    assert guard.try_acquire("s1")[0] is True
    assert guard.try_acquire("s1")[0] is True
    ok, reason = guard.try_acquire("s1")
    assert ok is False and "per_minute" in reason

    # Advance 61s -> minute window resets, 3rd stream call allowed, 4th hits stream cap
    now[0] += 61.0
    assert guard.try_acquire("s1")[0] is True
    ok2, reason2 = guard.try_acquire("s1")
    assert ok2 is False and "per_stream" in reason2


def test_gemini_and_anthropic_parsers_use_shared_schema() -> None:
    expected = VisionResult(
        panel_visible=True,
        positions=[PositionItem(instrument="BTCUSDT", side="LONG", size="0.5")],
        confidence=0.95,
        evidence="Positions row BTCUSDT",
    )

    # Gemini parsed response
    gem_resp = SimpleNamespace(parsed=expected, text="")
    assert GeminiVisionProvider._parse_response(gem_resp) == expected

    # Gemini fallback raw JSON with fences
    gem_raw = SimpleNamespace(parsed=None, text=f"```json\n{expected.model_dump_json()}\n```")
    assert GeminiVisionProvider._parse_response(gem_raw) == expected

    # Anthropic tool_use response
    ant_resp = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="tool_use",
                name="record_positions",
                input=expected.model_dump(),
            )
        ]
    )
    assert AnthropicVisionProvider._parse_response(ant_resp) == expected


@pytest.mark.asyncio
async def test_vision_analyzer_logs_cost_and_enforces_db_stream_cap(tmp_path) -> None:
    class FakeProvider:
        name = "gemini"
        model_name = "gemini-3.5-flash-lite"

        async def analyze(self, *, crop_jpeg, full_jpeg, fallback_mode):
            from app.vision import VisionCallOutput

            return VisionCallOutput(
                result=VisionResult(panel_visible=True, positions=[], confidence=0.9),
                provider=self.name,
                model=self.model_name,
                input_tokens=1000,
                output_tokens=200,
                cost_usd=0.00018,
                latency_ms=120.0,
            )

    store = EventStore(tmp_path / "db.sqlite")
    try:
        cfg = VisionConfig(max_calls_per_minute=10, max_calls_per_stream=2)
        analyzer = VisionAnalyzer(FakeProvider(), config=cfg, store=store)
        await analyzer.inspect_frame(stream_id="s1", crop_jpeg=b"a", full_jpeg=b"b")
        await analyzer.inspect_frame(stream_id="s1", crop_jpeg=b"a", full_jpeg=b"b")
        with pytest.raises(VisionBudgetExceeded):
            await analyzer.inspect_frame(stream_id="s1", crop_jpeg=b"a", full_jpeg=b"b")

        assert store.stream_call_count("s1") == 2
        assert abs(store.stream_cost("s1") - 0.00036) < 1e-9
    finally:
        store.close()
