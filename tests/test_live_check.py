"""Tests for plain HTTP /live HTML parsing and yt-dlp invocation."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.live_check import (
    YtDlpError,
    check_channel_live_http,
    extract_stream_url_ytdlp,
    parse_live_html,
)


def test_parse_live_html_active_stream() -> None:
    html = """
    <html><head>
      <link rel="canonical" href="https://www.youtube.com/watch?v=CNI2j6nIG4k">
      <meta name="title" content="Live Crypto &amp; Gold Analysis">
    </head><body>
      <script>var ytInitialPlayerResponse = {"videoDetails":{"videoId":"CNI2j6nIG4k","isLive":true},"microformat":{"playerMicroformatRenderer":{"liveBroadcastDetails":{"isLiveNow":true}}}};</script>
    </body></html>
    """
    res = parse_live_html(html)
    assert res.is_live is True
    assert res.video_id == "CNI2j6nIG4k"
    assert res.watch_url == "https://www.youtube.com/watch?v=CNI2j6nIG4k"
    assert res.title == "Live Crypto & Gold Analysis"


def test_parse_live_html_ignores_upcoming_offline_and_sidebar_live() -> None:
    upcoming = 'var ytInitialPlayerResponse = {"videoDetails":{"videoId":"ABC123456","isUpcoming":true}};'
    assert parse_live_html(upcoming).is_live is False

    offline = 'var ytInitialPlayerResponse = {"playabilityStatus":{"status":"LIVE_STREAM_OFFLINE"},"videoDetails":{"videoId":"ABC123456","isLive":true}};'
    assert parse_live_html(offline).is_live is False

    sidebar_only = (
        'var ytInitialPlayerResponse = {"videoDetails":{"videoId":"TRAILER123","isLive":false}};'
        'var ytInitialData = {"recommended":{"isLive":true,"isLiveNow":true}};'
    )
    assert parse_live_html(sidebar_only).is_live is False


@pytest.mark.asyncio
async def test_check_channel_live_http_uses_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='<link rel="canonical" href="https://www.youtube.com/watch?v=XYZ987654">{"isLiveNow":true}',
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        status = await check_channel_live_http(
            "https://www.youtube.com/channel/UC9zh516XCUhN1EVIdblTXXQ/live", client
        )
    assert status.is_live is True
    assert status.video_id == "XYZ987654"


@pytest.mark.asyncio
async def test_extract_stream_url_ytdlp_parses_json_and_errors() -> None:
    mock_proc = AsyncMock()
    mock_proc.returncode = 0
    mock_proc.communicate.return_value = (
        json.dumps(
            {
                "id": "CNI2j6nIG4k",
                "title": "The Trade Room",
                "url": "https://manifest.example/live.m3u8",
                "webpage_url": "https://www.youtube.com/watch?v=CNI2j6nIG4k",
            }
        ).encode(),
        b"",
    )
    with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
        resolved = await extract_stream_url_ytdlp("https://www.youtube.com/watch?v=CNI2j6nIG4k")
    assert resolved.video_id == "CNI2j6nIG4k"
    assert resolved.stream_url == "https://manifest.example/live.m3u8"

    fail_proc = AsyncMock()
    fail_proc.returncode = 1
    fail_proc.communicate.return_value = (b"", b"ERROR: Sign in to confirm you're not a bot")
    with patch("asyncio.create_subprocess_exec", return_value=fail_proc):
        with pytest.raises(YtDlpError, match="confirm you're not a bot"):
            await extract_stream_url_ytdlp("https://www.youtube.com/watch?v=CNI2j6nIG4k")
