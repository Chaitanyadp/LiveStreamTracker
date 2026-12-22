"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import AppConfig, load_config


@pytest.fixture
def base_config(tmp_path: Path) -> AppConfig:
    cfg = load_config(load_env=False)
    cfg.project_root = tmp_path
    cfg.storage.db_path = str(tmp_path / "trade_alert.db")
    cfg.storage.frames_dir = str(tmp_path / "frames")
    cfg.storage.log_path = str(tmp_path / "bot.log")
    return cfg
