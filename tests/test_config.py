"""Tests for YAML + env configuration loading, IST active hours, and crop updates."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app.config import (
    ActiveHoursConfig,
    ConfigError,
    load_config,
    update_gate_boxes_in_yaml,
    validate_runtime_secrets,
)


def test_default_config_loads() -> None:
    cfg = load_config(load_env=False)
    assert cfg.stream.channel_id == "UC9zh516XCUhN1EVIdblTXXQ"
    assert cfg.stream.live_url == "https://www.youtube.com/channel/UC9zh516XCUhN1EVIdblTXXQ/live"
    assert cfg.vision.provider == "gemini"
    assert cfg.vision.anthropic_model == "claude-haiku-5-5"
    assert cfg.state.alert_on_exit is True
    assert cfg.state.alert_on_pending_orders is False


def test_active_hours_ist_and_overnight() -> None:
    ist = ZoneInfo("Asia/Kolkata")
    ah = ActiveHoursConfig(
        enabled=True,
        timezone="Asia/Kolkata",
        days=["mon", "fri"],
        windows=["21:00-01:30"],
    )
    # Monday 22:00 IST -> inside Mon 21:00-01:30
    assert ah.is_active(datetime(2026, 11, 23, 22, 0, tzinfo=ist)) is True
    # Tuesday 01:00 IST -> continuation of Monday night window
    assert ah.is_active(datetime(2026, 11, 24, 1, 0, tzinfo=ist)) is True
    # Tuesday 02:00 IST -> outside
    assert ah.is_active(datetime(2026, 11, 24, 2, 0, tzinfo=ist)) is False
    # Wednesday 22:00 IST -> not in days
    assert ah.is_active(datetime(2026, 11, 25, 22, 0, tzinfo=ist)) is False
    # Naive datetime assumed UTC: 16:00 UTC = 21:30 IST (Friday)
    assert ah.is_active(datetime(2026, 11, 27, 16, 0)) is True


def test_active_hours_disabled_allows_always() -> None:
    ah = ActiveHoursConfig(enabled=False, days=[], windows=[])
    assert ah.is_active(datetime(2026, 11, 25, 3, 0, tzinfo=timezone.utc)) is True


def test_validate_runtime_secrets_checks_provider(base_config) -> None:
    base_config.secrets.dry_run = True
    base_config.vision.provider = "gemini"
    base_config.secrets.gemini_api_key = ""
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        validate_runtime_secrets(base_config, require_vision=True, require_alerts=False)

    base_config.vision.provider = "anthropic"
    base_config.secrets.anthropic_api_key = ""
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        validate_runtime_secrets(base_config, require_vision=True, require_alerts=False)


def test_update_gate_boxes_in_yaml_preserves_and_reloads(tmp_path: Path) -> None:
    src = Path(__file__).resolve().parent.parent / "config.yaml"
    copy_path = tmp_path / "config.yaml"
    copy_path.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    update_gate_boxes_in_yaml(
        copy_path,
        crop_box=[0.05, 0.6, 0.9, 0.35],
        anchor_enabled=True,
        anchor_template_path="data/panel_anchor.png",
        anchor_search_box=[0.02, 0.66, 0.12, 0.05],
    )
    reloaded = load_config(copy_path, load_env=False)
    assert reloaded.gate.crop_box == [0.05, 0.6, 0.9, 0.35]
    assert reloaded.gate.panel_anchor.enabled is True
    assert reloaded.gate.panel_anchor.search_box == [0.02, 0.66, 0.12, 0.05]
