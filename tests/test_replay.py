"""End-to-end replay, synthetic fixture generation, and CLI tools tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from app.config import GateConfig, PanelAnchorConfig, StateConfig
from app.db import EventStore
from app.notify import AlertDispatcher
from app.replay import format_report, replay_frames
from app.vision import PositionItem, VisionCallOutput, VisionResult
from tests.fixtures.synthetic import (
    ANCHOR_BOX_NORM,
    CROP_BOX_NORM,
    make_drawing_tool_frame,
    make_hidden_webcam_frame,
    make_idle_frame,
    make_trade_frame,
    materialize_fixtures,
)
from tools.crop_picker import main as crop_picker_main


class FakeSequentialVisionProvider:
    """Deterministic vision provider classifying our synthetic test frames."""

    def __init__(self, name: str = "gemini", model_name: str = "gemini-test") -> None:
        self.name = name
        self.model_name = model_name
        self._plans: list[VisionResult] = []

    def queue(self, result: VisionResult) -> None:
        self._plans.append(result)

    async def analyze(self, *, crop_jpeg, full_jpeg, fallback_mode):
        res = self._plans.pop(0)
        return VisionCallOutput(
            result=res,
            provider=self.name,
            model=self.model_name,
            input_tokens=400,
            output_tokens=80,
            cost_usd=0.0001,
            latency_ms=42.0,
        )


@pytest.mark.asyncio
async def test_end_to_end_replay_catches_trades_ignores_drawings_and_hidden_frames(
    base_config, tmp_path: Path
) -> None:
    fixtures = materialize_fixtures(tmp_path / "fixtures")
    base_config.gate = GateConfig(
        crop_box=CROP_BOX_NORM,
        panel_anchor=PanelAnchorConfig(
            enabled=True,
            template_path=str(fixtures["panel_anchor"]),
            search_box=ANCHOR_BOX_NORM,
            match_threshold=0.80,
        ),
        in_trade_min_vision_interval_seconds=0.0,
        hidden_fallback_interval_seconds=10.0,
    )
    base_config.state = StateConfig(entry_confirmations=2, exit_confirmations=3)

    idle = make_idle_frame()
    drawing = make_drawing_tool_frame()
    btc_long_1 = make_trade_frame([("BTCUSDT", "LONG", "0.5", "+10.00 USD")])
    btc_long_2 = make_trade_frame([("BTCUSDT", "LONG", "0.5", "+25.00 USD")])
    hidden = make_hidden_webcam_frame(variant=0)
    btc_short_1 = make_trade_frame([("BTCUSDT", "SHORT", "0.5", "+5.00 USD")])
    btc_short_2 = make_trade_frame([("BTCUSDT", "SHORT", "0.5", "+18.00 USD")])
    # Even identical static idle frames after trade closes MUST confirm the 3-frame EXIT!
    idle_exit_1 = make_idle_frame()
    idle_exit_2 = make_idle_frame()
    idle_exit_3 = make_idle_frame()

    sequence = [
        (0.0, idle),          # Call 1: flat
        (2.0, drawing),       # Dropped at gate (chart-only change!)
        (4.0, btc_long_1),    # Call 2: 1st positive
        (6.0, btc_long_2),    # Call 3: 2nd positive -> ENTRY BTCUSDT LONG
        (8.0, hidden),        # Dropped by anchor (unknown) -> MUST NOT EXIT
        (10.0, hidden),       # Dropped by anchor
        (12.0, btc_short_1),  # Call 4: 1st flip check
        (14.0, btc_short_2),  # Call 5: 2nd flip check -> FLIP BTCUSDT SHORT
        (16.0, idle_exit_1),  # Call 6: miss 1
        (18.0, idle_exit_2),  # Call 7: miss 2
        (20.0, idle_exit_3),  # Call 8: miss 3 -> EXIT BTCUSDT SHORT
    ]

    prov = FakeSequentialVisionProvider()
    prov.queue(VisionResult(panel_visible=True, positions=[]))
    prov.queue(VisionResult(panel_visible=True, positions=[PositionItem(instrument="BTCUSDT", side="LONG", size="0.5")]))
    prov.queue(VisionResult(panel_visible=True, positions=[PositionItem(instrument="BTCUSDT", side="LONG", size="0.5")]))
    prov.queue(VisionResult(panel_visible=True, positions=[PositionItem(instrument="BTCUSDT", side="SHORT", size="0.5")]))
    prov.queue(VisionResult(panel_visible=True, positions=[PositionItem(instrument="BTCUSDT", side="SHORT", size="0.5")]))
    prov.queue(VisionResult(panel_visible=True, positions=[]))
    prov.queue(VisionResult(panel_visible=True, positions=[]))
    # Even if model marks collapsed drawer panel_visible=False when account_has_open_positions=False,
    # calibrated anchor (panel_visible=True) ensures miss 3 still triggers EXIT.
    prov.queue(VisionResult(panel_visible=False, account_has_open_positions=False, positions=[]))

    store = EventStore(base_config.db_file)
    base_config.secrets.dry_run = True
    notifier = AlertDispatcher(base_config)
    try:
        report = await replay_frames(
            sequence,
            config=base_config,
            stream_id="synthetic_stream",
            provider=prov,
            store=store,
            notifier=notifier,
            save_alert_frames=True,
        )
        events = store.recent_events("synthetic_stream")
    finally:
        await notifier.aclose()
        store.close()

    assert report.frames_processed == 11
    # Drawing and 2 hidden frames were dropped for free by gate + anchor
    assert report.vision_calls == 8
    assert [(ts, s.kind, s.instrument, s.side) for ts, s in report.signals] == [
        (6.0, "ENTRY", "BTCUSDT", "LONG"),
        (14.0, "FLIP", "BTCUSDT", "SHORT"),
        (20.0, "EXIT", "BTCUSDT", "SHORT"),
    ]
    assert len(events) == 3
    summary = format_report([report])
    assert "ENTRY" in summary and "FLIP" in summary and "EXIT" in summary


def test_crop_picker_cli_non_interactive_updates_yaml(tmp_path: Path) -> None:
    fixtures = materialize_fixtures(tmp_path / "fixtures")
    cfg_src = Path(__file__).resolve().parent.parent / "config.yaml"
    cfg_dst = tmp_path / "config.yaml"
    cfg_dst.write_text(cfg_src.read_text(encoding="utf-8"), encoding="utf-8")

    rc = crop_picker_main(
        [
            str(fixtures["idle"]),
            "--config",
            str(cfg_dst),
            "--box",
            "0,468,1280,252",
            "--anchor-box",
            "24,478,156,34",
        ]
    )
    assert rc == 0
    assert (tmp_path / "data" / "panel_anchor.png").exists()
