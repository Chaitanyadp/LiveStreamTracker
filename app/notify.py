"""Pluggable alert delivery: Telegram sendPhoto/sendMessage (default), ntfy, Pushover."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Protocol

import httpx

from .config import AppConfig, SecretsConfig
from .double_check import CheckVerdict
from .state import TradeSignal

log = logging.getLogger(__name__)

REQUEST_TIMEOUT = 20.0
TELEGRAM_CAPTION_CHARS = 1024
TELEGRAM_TEXT_CHARS = 4096
PUSHOVER_TITLE_CHARS = 250
PUSHOVER_MESSAGE_CHARS = 1024
NTFY_HEADER_CHARS = 800

_ASCII_SUBSTITUTIONS = {
    "·": "-",
    "—": "-",
    "–": "-",
    "…": "...",
    "→": "->",
    "≈": "~",
    "’": "'",
    "“": '"',
    "”": '"',
}


def _clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _header_safe(text: str, limit: int = NTFY_HEADER_CHARS) -> str:
    for source, replacement in _ASCII_SUBSTITUTIONS.items():
        text = text.replace(source, replacement)
    text = text.replace("\r", " ").replace("\n", "\\n")
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[ \t]{2,}", " ", text)
    return _clip(text, limit)


@dataclass(frozen=True)
class AlertMessage:
    title: str
    body: str
    image: bytes | None = None
    tags: str = "chart_with_upwards_trend"


@dataclass
class AlertResult:
    delivered: bool = False
    backends_delivered: list[str] | None = None


class NotifierBackend(Protocol):
    name: str

    async def send(self, alert: AlertMessage) -> bool: ...


class TelegramNotifier:
    """Sends alerts via Telegram Bot API (sendPhoto when image is present)."""

    name = "telegram"

    def __init__(self, secrets: SecretsConfig, http: httpx.AsyncClient) -> None:
        self._http = http
        self._token = secrets.telegram_bot_token
        self._chat_id = secrets.telegram_chat_id

    async def send(self, alert: AlertMessage) -> bool:
        if not self._token or not self._chat_id:
            log.error("Telegram bot token or chat ID is missing")
            return False

        base = f"https://api.telegram.org/bot{self._token}"
        full_text = f"{alert.title}\n\n{alert.body}".strip()
        try:
            if alert.image:
                response = await self._http.post(
                    f"{base}/sendPhoto",
                    data={
                        "chat_id": self._chat_id,
                        "caption": _clip(full_text, TELEGRAM_CAPTION_CHARS),
                    },
                    files={"photo": ("frame.jpg", alert.image, "image/jpeg")},
                )
            else:
                response = await self._http.post(
                    f"{base}/sendMessage",
                    data={
                        "chat_id": self._chat_id,
                        "text": _clip(full_text, TELEGRAM_TEXT_CHARS),
                    },
                )
        except httpx.HTTPError:
            log.exception("Telegram Bot API request failed")
            return False

        if response.status_code == 200:
            log.info("Telegram alert sent: %s", alert.title)
            return True

        if response.status_code == 403:
            log.error(
                "Telegram rejected message (HTTP 403): open the bot chat and send /start once."
            )
        else:
            log.error(
                "Telegram API error (HTTP %s): %s",
                response.status_code,
                response.text[:400],
            )
        return False


class NtfyNotifier:
    """Optional ntfy notifier (supports iOS critical alerts at priority=5)."""

    name = "ntfy"

    def __init__(self, secrets: SecretsConfig, http: httpx.AsyncClient) -> None:
        self._http = http
        self._url = f"{secrets.ntfy_server}/{secrets.ntfy_topic}"
        self._priority = secrets.ntfy_priority
        self._token = secrets.ntfy_token

    async def send(self, alert: AlertMessage) -> bool:
        if not self._url.rsplit("/", 1)[-1]:
            log.error("NTFY_TOPIC is missing")
            return False

        headers = {
            "Title": _header_safe(alert.title, 200),
            "Priority": str(self._priority),
            "Tags": alert.tags,
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        try:
            if alert.image:
                headers["Filename"] = "frame.jpg"
                headers["Message"] = _header_safe(alert.body)
                response = await self._http.put(
                    self._url, content=alert.image, headers=headers
                )
            else:
                response = await self._http.post(
                    self._url, content=alert.body.encode("utf-8"), headers=headers
                )
        except httpx.HTTPError:
            log.exception("ntfy request failed")
            return False

        if response.status_code == 200:
            log.info("ntfy alert sent: %s", alert.title)
            return True
        log.error("ntfy error (HTTP %s): %s", response.status_code, response.text[:300])
        return False


class PushoverNotifier:
    """Optional Pushover notifier."""

    name = "pushover"
    URL = "https://api.pushover.net/1/messages.json"

    def __init__(self, secrets: SecretsConfig, http: httpx.AsyncClient) -> None:
        self._http = http
        self._secrets = secrets

    async def send(self, alert: AlertMessage) -> bool:
        s = self._secrets
        if not s.pushover_token or not s.pushover_user_key:
            log.error("PUSHOVER_TOKEN or PUSHOVER_USER_KEY is missing")
            return False

        data = {
            "token": s.pushover_token,
            "user": s.pushover_user_key,
            "title": _clip(alert.title, PUSHOVER_TITLE_CHARS),
            "message": _clip(alert.body, PUSHOVER_MESSAGE_CHARS) or alert.title,
            "priority": str(s.pushover_priority),
            "sound": s.pushover_sound,
        }
        if s.pushover_priority == 2:
            data["retry"] = str(s.pushover_retry)
            data["expire"] = str(s.pushover_expire)

        files = (
            {"attachment": ("frame.jpg", alert.image, "image/jpeg")}
            if alert.image
            else None
        )
        try:
            response = await self._http.post(self.URL, data=data, files=files)
        except httpx.HTTPError:
            log.exception("Pushover request failed")
            return False

        if response.status_code == 200:
            log.info("Pushover alert sent: %s", data["title"])
            return True
        log.error(
            "Pushover error (HTTP %s): %s", response.status_code, response.text[:300]
        )
        return False


_BACKEND_MAP = {
    "telegram": TelegramNotifier,
    "ntfy": NtfyNotifier,
    "pushover": PushoverNotifier,
}


def format_trade_alert(
    signal: TradeSignal,
    *,
    stream_title: str = "",
    shadow_tag: bool = False,
    image: bytes | None = None,
    verdict: CheckVerdict | None = None,
) -> AlertMessage:
    prefix = "[test] " if shadow_tag else ""
    if verdict is not None and verdict.outcome == "unclear":
        prefix += "[unsure] "
    size_part = f" · Size {signal.size}" if signal.size else ""

    if signal.kind == "ENTRY":
        title = f"{prefix}TRADE ENTRY: {signal.side} {signal.instrument}"
        tags = "rotating_light"
    elif signal.kind == "EXIT":
        title = f"{prefix}TRADE EXIT: {signal.side} {signal.instrument}"
        tags = "checkered_flag"
    elif signal.kind == "FLIP":
        prev = f"{signal.prev_side} -> " if signal.prev_side else ""
        title = f"{prefix}TRADE FLIP: {signal.instrument} ({prev}{signal.side})"
        tags = "arrows_counterclockwise"
    elif signal.kind == "SIZE_CHANGE":
        title = f"{prefix}SIZE CHANGE: {signal.side} {signal.instrument}"
        tags = "pencil2"
    else:
        title = f"{prefix}PENDING ORDER: {signal.side} {signal.instrument}"
        tags = "hourglass"

    lines = [f"{signal.instrument} · {signal.side}{size_part}"]
    if verdict is not None:
        label = "Not double-checked" if verdict.outcome == "unavailable" else "Double-check"
        lines.append(f"{label}: {verdict.note}")
    if signal.prev_size and signal.kind == "SIZE_CHANGE":
        lines.append(f"Size: {signal.prev_size} -> {signal.size}")
    if signal.price:
        lines.append(f"Order price: {signal.price} ({signal.order_type or 'ORDER'})")
    lines.append(f"Confidence: {signal.confidence:.0%}")
    if signal.evidence:
        lines.append(f"Evidence: {signal.evidence}")
    if stream_title:
        lines.append(f"Stream: {stream_title}")

    return AlertMessage(
        title=title,
        body="\n".join(lines),
        image=image,
        tags=tags,
    )


class AlertDispatcher:
    """Fans alerts out across configured backends."""

    def __init__(
        self,
        config: AppConfig,
        *,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self._cfg = config
        self._owns_http = http is None
        self._http = http or httpx.AsyncClient(timeout=REQUEST_TIMEOUT)
        self._backends: list[NotifierBackend] = [
            _BACKEND_MAP[name](config.secrets, self._http)
            for name in config.secrets.alert_backends
            if name in _BACKEND_MAP
        ]

    @property
    def backend_names(self) -> list[str]:
        return [b.name for b in self._backends]

    async def send(self, alert: AlertMessage) -> AlertResult:
        if self._cfg.secrets.dry_run:
            log.info("DRY_RUN: would send alert %r", alert.title)
            return AlertResult(delivered=False, backends_delivered=[])

        delivered_to: list[str] = []
        for backend in self._backends:
            try:
                ok = await backend.send(alert)
            except Exception:
                log.exception("Notifier backend %s crashed", backend.name)
                continue
            if ok:
                delivered_to.append(backend.name)

        return AlertResult(
            delivered=bool(delivered_to),
            backends_delivered=delivered_to,
        )

    async def send_text(self, title: str, body: str) -> AlertResult:
        prefix = "[test] " if self._cfg.alerts.shadow_tag else ""
        return await self.send(AlertMessage(title=f"{prefix}{title}", body=body))

    async def aclose(self) -> None:
        if self._owns_http:
            await self._http.aclose()
