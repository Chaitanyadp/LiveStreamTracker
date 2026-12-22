"""Tests for pluggable Telegram / ntfy / Pushover alert notifiers."""

from __future__ import annotations

import httpx
import pytest

from app.notify import AlertDispatcher, AlertMessage, format_trade_alert
from app.state import TradeSignal


@pytest.mark.asyncio
async def test_telegram_sendphoto_and_shadow_tag(base_config) -> None:
    captured: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((request.method, str(request.url)))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    base_config.secrets.telegram_bot_token = "123:ABC"
    base_config.secrets.telegram_chat_id = "999999"
    base_config.secrets.alert_backends = ("telegram", "ntfy")
    base_config.secrets.ntfy_topic = "secret-topic"
    base_config.alerts.shadow_tag = True

    sig = TradeSignal(
        kind="ENTRY",
        instrument="BTCUSDT",
        side="LONG",
        size="0.5",
        confidence=0.94,
        should_alert=True,
        evidence="Positions row",
    )
    msg = format_trade_alert(
        sig, stream_title="The Trade Room", shadow_tag=True, image=b"jpegbytes"
    )
    assert msg.title.startswith("[test] TRADE ENTRY: LONG BTCUSDT")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dispatcher = AlertDispatcher(base_config, http=client)
        res = await dispatcher.send(msg)

    assert res.delivered is True
    assert res.backends_delivered == ["telegram", "ntfy"]
    assert captured[0][1].endswith("/bot123:ABC/sendPhoto")
    assert captured[1][1].endswith("/secret-topic")


@pytest.mark.asyncio
async def test_dry_run_skips_http(base_config) -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200)

    base_config.secrets.dry_run = True
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        dispatcher = AlertDispatcher(base_config, http=client)
        res = await dispatcher.send(AlertMessage(title="Hello", body="World"))

    assert res.delivered is False
    assert called is False
