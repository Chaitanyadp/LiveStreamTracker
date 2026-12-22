"""YAML + environment configuration loading and validation."""

from __future__ import annotations

import os
import re
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALID_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
DAY_TO_INT = {name: idx for idx, name in enumerate(VALID_DAYS)}
VALID_BACKENDS = ("telegram", "ntfy", "pushover")


class ConfigError(RuntimeError):
    """Raised when configuration or required secrets are invalid."""


def _parse_hhmm(value: str) -> int:
    """Return minutes since midnight [0..1440]. Accepts '24:00'."""
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", value.strip())
    if not match:
        raise ValueError(f"Invalid HH:MM time: {value!r}")
    hour, minute = int(match.group(1)), int(match.group(2))
    if hour == 24 and minute == 0:
        return 24 * 60
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Time out of range: {value!r}")
    return hour * 60 + minute


class ActiveHoursConfig(BaseModel):
    enabled: bool = False
    timezone: str = "Asia/Kolkata"
    days: list[str] = Field(default_factory=lambda: list(VALID_DAYS))
    windows: list[str] = Field(default_factory=lambda: ["00:00-23:59"])

    @field_validator("timezone")
    @classmethod
    def _validate_tz(cls, value: str) -> str:
        ZoneInfo(value)
        return value

    @field_validator("days")
    @classmethod
    def _validate_days(cls, value: list[str]) -> list[str]:
        normalized: list[str] = []
        for item in value:
            key = item.strip().lower()[:3]
            if key not in DAY_TO_INT:
                raise ValueError(f"Invalid weekday {item!r}; expected one of {VALID_DAYS}")
            normalized.append(key)
        return normalized

    @field_validator("windows")
    @classmethod
    def _validate_windows(cls, value: list[str]) -> list[str]:
        for win in value:
            if "-" not in win:
                raise ValueError(f"Window {win!r} must be HH:MM-HH:MM")
            start_s, end_s = win.split("-", 1)
            _parse_hhmm(start_s)
            _parse_hhmm(end_s)
        return value

    def is_active(self, now: datetime | None = None) -> bool:
        """Return True if polling is allowed at `now` (defaults to current time)."""
        if not self.enabled:
            return True
        if not self.days or not self.windows:
            return False

        tz = ZoneInfo(self.timezone)
        if now is None:
            local_dt = datetime.now(tz)
        elif now.tzinfo is None:
            local_dt = now.replace(tzinfo=timezone.utc).astimezone(tz)
        else:
            local_dt = now.astimezone(tz)

        minute_now = local_dt.hour * 60 + local_dt.minute
        today_wd = local_dt.weekday()
        yesterday_wd = (today_wd - 1) % 7
        allowed_wds = {DAY_TO_INT[d] for d in self.days}

        for win in self.windows:
            start_s, end_s = win.split("-", 1)
            start_m = _parse_hhmm(start_s)
            end_m = _parse_hhmm(end_s)
            if start_m <= end_m:
                if today_wd in allowed_wds and (
                    start_m <= minute_now < end_m
                    or (end_m == 1439 and minute_now == 1439)
                    or (end_m == 1440 and minute_now <= 1439)
                ):
                    return True
            else:
                # Overnight window (e.g. 21:00-02:00)
                if today_wd in allowed_wds and minute_now >= start_m:
                    return True
                if yesterday_wd in allowed_wds and minute_now < end_m:
                    return True
        return False


class StreamConfig(BaseModel):
    name: str = "The Trade Room (Mayank Raj)"
    channel_id: str = "UC9zh516XCUhN1EVIdblTXXQ"
    live_url: str = "https://www.youtube.com/channel/UC9zh516XCUhN1EVIdblTXXQ/live"
    poll_interval_seconds: int = Field(default=180, ge=10)
    http_timeout_seconds: float = Field(default=15.0, gt=0)
    active_hours: ActiveHoursConfig = Field(default_factory=ActiveHoursConfig)


class CaptureConfig(BaseModel):
    frame_interval_seconds: float = Field(default=2.0, gt=0)
    width: int = Field(default=1280, ge=320)
    height: int = Field(default=720, ge=180)
    save_all_frames: bool = False
    max_saved_frames: int = Field(default=5000, ge=10)
    ytdlp_bin: str = "yt-dlp"
    ffmpeg_bin: str = "ffmpeg"
    ytdlp_failure_alert_threshold: int = Field(default=2, ge=1)
    ytdlp_failure_alert_cooldown_seconds: int = Field(default=1800, ge=60)


class PanelAnchorConfig(BaseModel):
    enabled: bool = False
    template_path: str = "data/panel_anchor.png"
    search_box: list[float] | None = None
    match_threshold: float = Field(default=0.78, ge=0.1, le=1.0)

    @field_validator("search_box")
    @classmethod
    def _validate_search_box(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if len(value) != 4 or value[2] <= 0 or value[3] <= 0:
            raise ValueError("search_box must be [x, y, w, h] with w > 0 and h > 0")
        return [float(x) for x in value]


class GateConfig(BaseModel):
    crop_box: list[float] = Field(default_factory=lambda: [0.0, 0.65, 1.0, 0.35])
    panel_anchor: PanelAnchorConfig = Field(default_factory=PanelAnchorConfig)
    pixel_delta_threshold: int = Field(default=18, ge=1, le=255)
    min_changed_ratio: float = Field(default=0.0015, ge=0.0, le=1.0)
    full_frame_max_width: int = Field(default=768, ge=160)
    hidden_fallback_interval_seconds: float = Field(default=10.0, gt=0)
    hidden_min_changed_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    in_trade_min_vision_interval_seconds: float = Field(default=6.0, ge=0.0)

    @field_validator("crop_box")
    @classmethod
    def _validate_crop_box(cls, value: list[float]) -> list[float]:
        if len(value) != 4 or value[2] <= 0 or value[3] <= 0:
            raise ValueError("crop_box must be [x, y, w, h] with w > 0 and h > 0")
        return [float(x) for x in value]


class ProviderPricing(BaseModel):
    input_per_1m: float = Field(default=0.10, ge=0.0)
    output_per_1m: float = Field(default=0.40, ge=0.0)


class VisionPricingConfig(BaseModel):
    gemini: ProviderPricing = Field(
        default_factory=lambda: ProviderPricing(input_per_1m=0.10, output_per_1m=0.40)
    )
    anthropic: ProviderPricing = Field(
        default_factory=lambda: ProviderPricing(input_per_1m=1.00, output_per_1m=5.00)
    )


class DoubleCheckConfig(BaseModel):
    """Second opinion from Claude (plan login, no API key) before an alert is sent."""

    enabled: bool = False
    claude_bin: str = "claude"
    model: str = "claude-haiku-5-5"
    effort: Literal["low", "medium", "high"] = "medium"
    timeout_seconds: float = Field(default=45.0, gt=0)
    max_checks_per_stream: int = Field(default=40, ge=1)


class VisionConfig(BaseModel):
    provider: Literal["gemini", "anthropic"] = "gemini"
    gemini_model: str = "gemini-3.5-flash-lite"
    anthropic_model: str = "claude-haiku-5-5"
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_retries: int = Field(default=3, ge=1)
    max_calls_per_minute: int = Field(default=12, ge=1)
    max_calls_per_stream: int = Field(default=600, ge=1)
    pricing: VisionPricingConfig = Field(default_factory=VisionPricingConfig)
    double_check: DoubleCheckConfig = Field(default_factory=DoubleCheckConfig)


class StateConfig(BaseModel):
    entry_confirmations: int = Field(default=2, ge=1)
    exit_confirmations: int = Field(default=3, ge=1)
    alert_on_exit: bool = True
    alert_on_pending_orders: bool = False
    alert_on_size_change: bool = False
    fallback_can_confirm_entry: bool = True
    instrument_aliases: dict[str, str] = Field(
        default_factory=lambda: {"GOLD": "XAUUSD"}
    )


class AlertsConfig(BaseModel):
    shadow_tag: bool = False
    ping_stream_lifecycle: bool = True


class StorageConfig(BaseModel):
    db_path: str = "data/trade_alert.db"
    frames_dir: str = "data/frames"
    log_path: str = "data/bot.log"


class SecretsConfig(BaseModel):
    gemini_api_key: str = ""
    anthropic_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    alert_backends: tuple[str, ...] = ("telegram",)
    ntfy_server: str = "https://ntfy.sh"
    ntfy_topic: str = ""
    ntfy_token: str = ""
    ntfy_priority: int = 5
    pushover_token: str = ""
    pushover_user_key: str = ""
    pushover_priority: int = 1
    pushover_retry: int = 60
    pushover_expire: int = 600
    pushover_sound: str = "siren"
    ytdlp_cookies_file: str = ""
    dry_run: bool = False
    shadow_tag: bool = False
    log_level: str = "INFO"


class AppConfig(BaseModel):
    project_root: Path = PROJECT_ROOT
    config_path: Path = PROJECT_ROOT / "config.yaml"
    stream: StreamConfig = Field(default_factory=StreamConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    state: StateConfig = Field(default_factory=StateConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    secrets: SecretsConfig = Field(default_factory=SecretsConfig)

    @model_validator(mode="after")
    def _sync_shadow_tag(self) -> "AppConfig":
        if self.secrets.shadow_tag:
            self.alerts.shadow_tag = True
        return self

    def resolve_path(self, raw: str | Path) -> Path:
        path = Path(raw)
        return path if path.is_absolute() else self.project_root / path

    @property
    def db_file(self) -> Path:
        return self.resolve_path(self.storage.db_path)

    @property
    def frames_path(self) -> Path:
        return self.resolve_path(self.storage.frames_dir)

    @property
    def log_file(self) -> Path:
        return self.resolve_path(self.storage.log_path)

    @property
    def cookies_file(self) -> Path | None:
        raw = self.secrets.ytdlp_cookies_file.strip()
        if not raw:
            return None
        return self.resolve_path(raw)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = (os.getenv(name) or "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be a boolean, got {raw!r}")


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_backends(raw: str) -> tuple[str, ...]:
    items = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not items:
        return ("telegram",)
    unknown = [item for item in items if item not in VALID_BACKENDS]
    if unknown:
        raise ConfigError(
            f"Unsupported ALERT_BACKENDS {unknown}; valid options: {VALID_BACKENDS}"
        )
    return tuple(dict.fromkeys(items))


def load_secrets() -> SecretsConfig:
    return SecretsConfig(
        gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip(),
        anthropic_api_key=(os.getenv("ANTHROPIC_API_KEY") or "").strip(),
        telegram_bot_token=(os.getenv("TELEGRAM_BOT_TOKEN") or "").strip(),
        telegram_chat_id=(os.getenv("TELEGRAM_CHAT_ID") or os.getenv("ALERT_CHAT_ID") or "").strip(),
        alert_backends=_parse_backends(os.getenv("ALERT_BACKENDS") or "telegram"),
        ntfy_server=(os.getenv("NTFY_SERVER") or "https://ntfy.sh").strip().rstrip("/"),
        ntfy_topic=(os.getenv("NTFY_TOPIC") or "").strip(),
        ntfy_token=(os.getenv("NTFY_TOKEN") or "").strip(),
        ntfy_priority=_env_int("NTFY_PRIORITY", 5),
        pushover_token=(os.getenv("PUSHOVER_TOKEN") or "").strip(),
        pushover_user_key=(os.getenv("PUSHOVER_USER_KEY") or "").strip(),
        pushover_priority=_env_int("PUSHOVER_PRIORITY", 1),
        pushover_retry=_env_int("PUSHOVER_RETRY", 60),
        pushover_expire=_env_int("PUSHOVER_EXPIRE", 600),
        pushover_sound=(os.getenv("PUSHOVER_SOUND") or "siren").strip(),
        ytdlp_cookies_file=(os.getenv("YTDLP_COOKIES_FILE") or "").strip(),
        dry_run=_env_bool("DRY_RUN", False),
        shadow_tag=_env_bool("SHADOW_TAG", False),
        log_level=(os.getenv("LOG_LEVEL") or "INFO").strip().upper(),
    )


def load_config(
    config_path: Path | str | None = None,
    env_path: Path | str | None = None,
    *,
    load_env: bool = True,
) -> AppConfig:
    """Load YAML config and environment variables into an AppConfig instance."""
    resolved_config = Path(config_path) if config_path else PROJECT_ROOT / "config.yaml"
    if not resolved_config.is_absolute():
        resolved_config = PROJECT_ROOT / resolved_config

    if load_env:
        resolved_env = Path(env_path) if env_path else resolved_config.parent / ".env"
        if resolved_env.exists():
            load_dotenv(resolved_env, override=False)

    raw_data: dict = {}
    if resolved_config.exists():
        loaded = yaml.safe_load(resolved_config.read_text(encoding="utf-8"))
        if loaded is not None:
            if not isinstance(loaded, dict):
                raise ConfigError(f"{resolved_config} must contain a YAML mapping")
            raw_data = loaded

    raw_data["project_root"] = resolved_config.parent.resolve()
    raw_data["config_path"] = resolved_config.resolve()
    raw_data["secrets"] = load_secrets()
    try:
        return AppConfig.model_validate(raw_data)
    except Exception as exc:
        raise ConfigError(f"Invalid configuration: {exc}") from exc


def validate_runtime_secrets(config: AppConfig, *, require_vision: bool = True, require_alerts: bool = True) -> None:
    """Check that credentials needed for the selected runtime mode are present."""
    if require_vision:
        if config.vision.provider == "gemini" and not config.secrets.gemini_api_key:
            raise ConfigError("GEMINI_API_KEY is required when vision.provider=gemini")
        if config.vision.provider == "anthropic" and not config.secrets.anthropic_api_key:
            raise ConfigError("ANTHROPIC_API_KEY is required when vision.provider=anthropic")

    if require_alerts and not config.secrets.dry_run:
        backends = config.secrets.alert_backends
        if "telegram" in backends:
            if not config.secrets.telegram_bot_token:
                raise ConfigError("TELEGRAM_BOT_TOKEN is required for telegram alerts")
            if not config.secrets.telegram_chat_id:
                raise ConfigError("TELEGRAM_CHAT_ID is required for telegram alerts")
        if "ntfy" in backends and not config.secrets.ntfy_topic:
            raise ConfigError("NTFY_TOPIC is required when ntfy alert backend is enabled")
        if "pushover" in backends and (
            not config.secrets.pushover_token or not config.secrets.pushover_user_key
        ):
            raise ConfigError("PUSHOVER_TOKEN and PUSHOVER_USER_KEY are required for pushover backend")


def update_gate_boxes_in_yaml(
    config_path: Path,
    *,
    crop_box: list[float],
    anchor_enabled: bool | None = None,
    anchor_template_path: str | None = None,
    anchor_search_box: list[float] | None = None,
) -> None:
    """Update gate.crop_box and gate.panel_anchor in config.yaml cleanly."""
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    gate = data.setdefault("gate", {})
    gate["crop_box"] = [round(float(x), 4) for x in crop_box]

    anchor = gate.setdefault("panel_anchor", {})
    if anchor_enabled is not None:
        anchor["enabled"] = bool(anchor_enabled)
    if anchor_template_path is not None:
        anchor["template_path"] = anchor_template_path
    if anchor_search_box is not None:
        anchor["search_box"] = [round(float(x), 4) for x in anchor_search_box]

    text = config_path.read_text(encoding="utf-8")
    crop_line = f"  crop_box: {[round(float(x), 4) for x in crop_box]}"
    updated, count = re.subn(r"^  crop_box:\s*\[.*\]", crop_line, text, count=1, flags=re.MULTILINE)
    if count == 1 and anchor_enabled is not None:
        updated = re.sub(
            r"(^  panel_anchor:\n(?:\s+.*\n)*?\s+enabled:\s*)(true|false)",
            rf"\g<1>{str(bool(anchor_enabled)).lower()}",
            updated,
            count=1,
            flags=re.MULTILINE,
        )
    if count == 1 and anchor_template_path is not None:
        updated = re.sub(
            r"(^  panel_anchor:\n(?:\s+.*\n)*?\s+template_path:\s*).*",
            rf'\g<1>"{anchor_template_path}"',
            updated,
            count=1,
            flags=re.MULTILINE,
        )
    if count == 1 and anchor_search_box is not None:
        box_str = str([round(float(x), 4) for x in anchor_search_box])
        updated = re.sub(
            r"(^  panel_anchor:\n(?:\s+.*\n)*?\s+search_box:\s*).*",
            rf"\g<1>{box_str}",
            updated,
            count=1,
            flags=re.MULTILINE,
        )

    if count == 1:
        config_path.write_text(updated, encoding="utf-8")
    else:
        config_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
