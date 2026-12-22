"""Tests for the Claude double-check: parsing, verdicts, and what reaches the user."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import numpy as np
import pytest

from app.config import DoubleCheckConfig, load_config
from app.db import EventStore
from app.double_check import CheckVerdict, ClaudePlanProvider, DoubleChecker, judge
from app.gate import GateDecision
from app.notify import format_trade_alert
from app.pipeline import StreamProcessor
from app.state import TradeSignal, TradeStateMachine, normalize_instrument
from app.vision import PositionItem, VisionCallOutput, VisionError, VisionResult

ALIASES = {"GOLD": "XAUUSD", "BTC": "BTCUSD", "BTCUSDT": "BTCUSD"}
FLAT = VisionResult(panel_visible=True, account_has_open_positions=False)
HIDDEN = VisionResult(panel_visible=False)


def _open(inst: str, side: str, size: str | None = "10") -> VisionResult:
    return VisionResult(
        panel_visible=True,
        account_has_open_positions=True,
        positions=[PositionItem(instrument=inst, side=side, size=size)],
        confidence=0.9,
    )


def _signal(kind: str, side: str = "SHORT", inst: str = "XAUUSD") -> TradeSignal:
    return TradeSignal(
        kind=kind, instrument=inst, side=side, size="10", confidence=1.0, should_alert=True
    )


@pytest.mark.parametrize(
    ("kind", "reading", "expected"),
    [
        ("ENTRY", _open("XAU/USD", "SHORT"), "confirmed"),
        ("ENTRY", _open("GOLD", "SHORT"), "confirmed"),
        ("ENTRY", _open("XAUUSD", "LONG"), "unclear"),
        ("ENTRY", _open("BTC", "SHORT"), "unclear"),
        ("ENTRY", FLAT, "rejected"),
        ("ENTRY", HIDDEN, "unclear"),
        ("EXIT", FLAT, "confirmed"),
        ("EXIT", _open("XAUUSD", "SHORT"), "rejected"),
        ("EXIT", _open("BTC", "SHORT"), "unclear"),
        ("EXIT", HIDDEN, "unclear"),
    ],
)
def test_judge(kind: str, reading: VisionResult, expected: str) -> None:
    assert judge(_signal(kind), reading, ALIASES).outcome == expected


def _events(*, structured=None, is_error=False, limit=None) -> str:
    lines = [{"type": "system"}]
    if limit is not None:
        lines.append({"type": "rate_limit_event", "rate_limit_info": limit})
    lines.append(
        {
            "type": "result",
            "is_error": is_error,
            "result": "Not logged in" if is_error else "",
            "structured_output": structured,
            "usage": {"input_tokens": 6, "cache_read_input_tokens": 100, "output_tokens": 20},
        }
    )
    return "\n".join(json.dumps(line) for line in lines)


@pytest.mark.parametrize(
    ("limit", "paused"),
    [
        ({"status": "allowed", "isUsingOverage": False, "resetsAt": 5000}, False),
        ({"status": "allowed_warning", "isUsingOverage": False, "resetsAt": 5000}, True),
        ({"status": "allowed", "isUsingOverage": True, "resetsAt": 5000}, True),
        ({"status": "rejected"}, True),
    ],
)
def test_provider_pauses_before_extra_usage(limit: dict, paused: bool) -> None:
    now = [1000.0]
    provider = ClaudePlanProvider(DoubleCheckConfig(), clock=lambda: now[0])
    provider._parse_output(_events(structured=FLAT.model_dump(), limit=limit))
    assert provider.is_paused is paused
    now[0] = 5001.0
    assert provider.is_paused is False


def test_provider_rejects_errors_and_unreadable_answers() -> None:
    provider = ClaudePlanProvider(DoubleCheckConfig())
    for bad in ("", _events(is_error=True), _events(structured=None)):
        with pytest.raises(VisionError):
            provider._parse_output(bad)


def _fake_claude(tmp_path: Path, body: str) -> str:
    path = tmp_path / "claude"
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.mark.asyncio
async def test_api_key_never_reaches_claude(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must-not-leak")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "must-not-leak")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "plan-token")
    (tmp_path / "out.txt").write_text(_events(structured=FLAT.model_dump()), encoding="utf-8")
    fake = _fake_claude(
        tmp_path, f'cat > /dev/null; env > "{tmp_path}/env.txt"; cat "{tmp_path}/out.txt"'
    )
    provider = ClaudePlanProvider(DoubleCheckConfig(claude_bin=fake))
    output = await provider.analyze(crop_jpeg=None, full_jpeg=b"jpg", fallback_mode=True)

    seen = (tmp_path / "env.txt").read_text(encoding="utf-8")
    assert "must-not-leak" not in seen
    assert "CLAUDE_CODE_OAUTH_TOKEN=plan-token" in seen
    assert output.result == FLAT
    assert (output.input_tokens, output.output_tokens, output.cost_usd) == (106, 20, 0.0)


@pytest.mark.asyncio
async def test_missing_or_slow_claude_raises_vision_error(tmp_path: Path) -> None:
    missing = ClaudePlanProvider(DoubleCheckConfig(claude_bin=str(tmp_path / "nope")))
    slow = ClaudePlanProvider(
        DoubleCheckConfig(claude_bin=_fake_claude(tmp_path, "exec sleep 30"), timeout_seconds=0.3)
    )
    for provider in (missing, slow):
        with pytest.raises(VisionError):
            await provider.analyze(crop_jpeg=None, full_jpeg=b"jpg", fallback_mode=True)


class FakeReader:
    """Plays back queued readings; an exception in the queue is raised."""

    def __init__(self, name: str, readings: list) -> None:
        self.name = self.model_name = name
        self.readings = list(readings)
        self.calls = 0
        self.is_paused = False

    async def analyze(self, *, crop_jpeg, full_jpeg, fallback_mode):
        self.calls += 1
        reading = self.readings.pop(0)
        if isinstance(reading, Exception):
            raise reading
        return VisionCallOutput(reading, self.name, self.name, 1, 1, 0.0, 1.0)


class OpenGate:
    """Lets every frame through to the vision step."""

    def evaluate(self, frame, ts, **_):
        return GateDecision(
            should_call_vision=True,
            reason="test",
            panel_visible=None,
            fallback_mode=True,
            changed_ratio=1.0,
            anchor_score=None,
            full_jpeg=b"jpg",
        )


class Outbox:
    def __init__(self) -> None:
        self.sent = []

    async def send(self, alert) -> None:
        self.sent.append(alert)


async def _run(base_config, first_reads: list, claude_reads: list, *, paused: bool = False):
    from app.vision import VisionAnalyzer

    base_config.state.instrument_aliases = ALIASES
    store = EventStore(base_config.db_file)
    claude = FakeReader("claude-plan", claude_reads)
    claude.is_paused = paused
    outbox = Outbox()
    state = TradeStateMachine(base_config.state)
    processor = StreamProcessor(
        stream_id="s1",
        stream_title="Test",
        config=base_config,
        gate=OpenGate(),
        analyzer=VisionAnalyzer(
            FakeReader("gemini", first_reads), config=base_config.vision, store=store
        ),
        state=state,
        store=store,
        notifier=outbox,
        double_checker=DoubleChecker(claude, config=base_config, store=store),
    )
    try:
        for i in range(len(first_reads)):
            await processor.process_frame(np.zeros((72, 128, 3), np.uint8), i * 2.0)
        events = list(reversed(store.recent_events("s1")))
    finally:
        store.close()
    return outbox.sent, state, events, claude


@pytest.mark.asyncio
async def test_confirmed_entry_is_sent_with_corrected_size(base_config) -> None:
    sent, state, _, claude = await _run(
        base_config, [_open("BTC", "SHORT", "60")] * 2, [_open("BTCUSDT", "SHORT", "40")]
    )
    assert claude.calls == 1
    assert [a.title for a in sent] == ["TRADE ENTRY: SHORT BTCUSD"]
    assert "Size 40" in sent[0].body
    assert "confirmed by Claude, size corrected from 60" in sent[0].body
    assert state.active_positions["BTCUSD"].size == "40"


@pytest.mark.asyncio
async def test_rejected_entry_is_logged_not_sent_and_can_fire_later(base_config) -> None:
    short = _open("XAUUSD", "SHORT")
    sent, state, events, _ = await _run(base_config, [short] * 4, [FLAT, short])
    assert [e["kind"] for e in events] == ["REJECTED_ENTRY", "ENTRY"]
    assert events[0]["frame_path"]
    assert len(sent) == 1
    assert state.has_open_trades


@pytest.mark.asyncio
async def test_rejected_exit_keeps_the_trade_open(base_config) -> None:
    short = _open("XAUUSD", "SHORT")
    sent, state, events, _ = await _run(
        base_config, [short] * 2 + [FLAT] * 3, [short, short]
    )
    assert [e["kind"] for e in events] == ["ENTRY", "REJECTED_EXIT"]
    assert len(sent) == 1
    assert state.active_positions["XAUUSD"].side == "SHORT"


@pytest.mark.asyncio
async def test_direction_conflict_is_sent_as_unsure(base_config) -> None:
    sent, *_ = await _run(
        base_config, [_open("XAUUSD", "SHORT")] * 2, [_open("XAUUSD", "LONG")]
    )
    assert sent[0].title.startswith("[unsure] TRADE ENTRY: SHORT")
    assert "Claude reads LONG, not SHORT" in sent[0].body


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [True, False])
async def test_alert_still_goes_out_when_claude_is_unavailable(base_config, paused) -> None:
    sent, _, _, claude = await _run(
        base_config, [_open("XAUUSD", "SHORT")] * 2, [VisionError("boom")], paused=paused
    )
    assert len(sent) == 1
    assert "Not double-checked" in sent[0].body
    assert claude.calls == (0 if paused else 1)


@pytest.mark.asyncio
async def test_check_cap_per_stream(base_config) -> None:
    base_config.vision.double_check.max_checks_per_stream = 1
    short = _open("XAUUSD", "SHORT")
    sent, _, _, claude = await _run(base_config, [short] * 2 + [FLAT] * 3, [short])
    assert claude.calls == 1
    assert "check limit" in sent[1].body


def test_undo_flip_restores_previous_side(base_config) -> None:
    state = TradeStateMachine(base_config.state)
    for side in ("LONG", "LONG", "SHORT", "SHORT"):
        signals = state.process(_open("XAUUSD", side))
    assert signals[0].kind == "FLIP"
    state.undo(signals[0])
    assert state.active_positions["XAUUSD"].side == "LONG"


def test_btc_names_do_not_cause_false_entries_or_exits() -> None:
    config = load_config(load_env=False)
    state = TradeStateMachine(config.state)
    kinds = []
    for name in ("BTC", "BTCUSDT", "BTC/USD", "BTC", "BTCUSDT", "BTCUSDT", "BTCUSDT", "BTC"):
        kinds += [s.kind for s in state.process(_open(name, "SHORT", "20"))]
    assert kinds == ["ENTRY"]
    assert normalize_instrument("BTC/USDT", config.state.instrument_aliases) == "BTCUSD"


def test_alert_without_a_check_is_unchanged() -> None:
    plain = format_trade_alert(_signal("ENTRY"))
    assert "ouble-check" not in plain.body
    marked = format_trade_alert(_signal("ENTRY"), verdict=CheckVerdict("confirmed", "confirmed by Claude"))
    assert "Double-check: confirmed by Claude" in marked.body
