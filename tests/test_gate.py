"""Tests for OpenCV crop gate, template anchor visibility, and 10s fallback."""

from __future__ import annotations

from pathlib import Path

import cv2

from app.config import GateConfig, PanelAnchorConfig
from app.gate import FrameGate
from tests.fixtures.synthetic import (
    ANCHOR_BOX_NORM,
    CROP_BOX_NORM,
    extract_anchor_template,
    make_drawing_tool_frame,
    make_hidden_webcam_frame,
    make_idle_frame,
    make_trade_frame,
)


def _calibrated_gate(tmp_path: Path) -> FrameGate:
    idle = make_idle_frame()
    tpl_path = tmp_path / "panel_anchor.png"
    cv2.imwrite(str(tpl_path), extract_anchor_template(idle))
    cfg = GateConfig(
        crop_box=CROP_BOX_NORM,
        panel_anchor=PanelAnchorConfig(
            enabled=True,
            template_path=str(tpl_path),
            search_box=ANCHOR_BOX_NORM,
            match_threshold=0.80,
        ),
        hidden_fallback_interval_seconds=10.0,
        in_trade_min_vision_interval_seconds=4.0,
    )
    return FrameGate(cfg, project_root=tmp_path)


def test_gate_drops_unchanged_and_ignores_chart_only_drawing_change(tmp_path: Path) -> None:
    gate = _calibrated_gate(tmp_path)
    idle = make_idle_frame()
    drawing = make_drawing_tool_frame()
    trade = make_trade_frame([("BTCUSDT", "LONG", "0.5", "+10.0")])

    # Frame 0: initial visible frame triggers vision
    d0 = gate.evaluate(idle, 0.0)
    assert d0.should_call_vision is True
    assert d0.panel_visible is True
    assert d0.crop_jpeg is not None and d0.full_jpeg is not None

    # Frame 1: exact same frame dropped
    d1 = gate.evaluate(idle, 2.0)
    assert d1.should_call_vision is False
    assert d1.reason == "unchanged_crop"

    # Frame 2: drawing tool drawn ONLY on chart (outside crop_box!) is dropped for free!
    d2 = gate.evaluate(drawing, 4.0)
    assert d2.should_call_vision is False
    assert d2.reason == "unchanged_crop"

    # Frame 3: real trade opens inside Positions panel -> gate fires!
    d3 = gate.evaluate(trade, 6.0)
    assert d3.should_call_vision is True
    assert d3.reason == "crop_changed"


def test_gate_anchor_detects_hidden_panel_and_uses_10s_fallback(tmp_path: Path) -> None:
    gate = _calibrated_gate(tmp_path)
    idle = make_idle_frame()
    cam0 = make_hidden_webcam_frame(variant=0)
    cam1 = make_hidden_webcam_frame(variant=1)
    cam2 = make_hidden_webcam_frame(variant=2)

    assert gate.evaluate(idle, 0.0).should_call_vision is True

    # Panel disappears -> anchor catches it for FREE (no vision call just to discover hidden)
    d_hide0 = gate.evaluate(cam0, 2.0)
    assert d_hide0.panel_visible is False
    assert d_hide0.should_call_vision is False
    assert d_hide0.reason == "panel_hidden_skipped"

    # Before 10s elapsed, changed webcam frames are still skipped
    d_hide4 = gate.evaluate(cam1, 6.0)
    assert d_hide4.should_call_vision is False

    # Unchanged hidden frame at >= 10s is still skipped (saves API cost on static webcam/slide)
    d_static = gate.evaluate(cam0, 12.0)
    assert d_static.should_call_vision is False

    # At >= 10s after hiding, a changed full frame triggers full-frame fallback (crop_jpeg=None)
    d_fallback = gate.evaluate(cam2, 12.5)
    assert d_fallback.should_call_vision is True
    assert d_fallback.fallback_mode is True
    assert d_fallback.panel_visible is False
    assert d_fallback.crop_jpeg is None
    assert d_fallback.full_jpeg is not None

    # Panel returns -> triggers immediate check
    d_back = gate.evaluate(idle, 14.0)
    assert d_back.should_call_vision is True
    assert d_back.panel_visible is True
    assert d_back.reason == "panel_returned"


def test_in_trade_throttle_reduces_pnl_tick_calls(tmp_path: Path) -> None:
    gate = _calibrated_gate(tmp_path)
    t1 = make_trade_frame([("BTCUSDT", "LONG", "0.5", "+10.00 USD")])
    t2 = make_trade_frame([("BTCUSDT", "LONG", "0.5", "+1,255.75 USD (OPEN)")])
    t3 = make_trade_frame([("BTCUSDT", "LONG", "0.5", "+2,842.00 USD (OPEN)")])

    assert gate.evaluate(t1, 0.0, in_trade=True).should_call_vision is True
    # 2s later while in_trade -> throttled (< 4.0s)
    d_throt = gate.evaluate(t2, 2.0, in_trade=True)
    assert d_throt.should_call_vision is False
    assert d_throt.reason == "in_trade_throttle"
    # 4s later -> allowed
    assert gate.evaluate(t3, 4.0, in_trade=True).should_call_vision is True
