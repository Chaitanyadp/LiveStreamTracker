"""Tests for ffmpeg frame grabber, tools/capture.py, and main supervisor loop."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.frames import iter_frames
from app.live_check import LiveCheckResult
from app.main import run_bot
from tools.capture import grab_frame_at, parse_timestamp


def test_parse_timestamp() -> None:
    assert parse_timestamp("45") == 45.0
    assert parse_timestamp("12:31") == 751.0
    assert parse_timestamp("1:02:10") == 3730.0


@pytest.mark.asyncio
async def test_ffmpeg_iter_frames_and_capture_at_on_local_video(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=4:size=640x360:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(video_path),
        ],
        check=True,
    )

    frames = []
    async for frame in iter_frames(
        str(video_path),
        interval_seconds=1.0,
        width=1280,
        height=720,
        is_network=False,
    ):
        frames.append(frame)

    assert len(frames) >= 3
    assert frames[0].image_bgr.shape == (720, 1280, 3)

    shot = tmp_path / "shot.jpg"
    grab_frame_at(str(video_path), 1.5, shot, width=1280, height=720)
    assert shot.exists() and shot.stat().st_size > 1000


@pytest.mark.asyncio
async def test_run_bot_offline_once_and_ytdlp_error_alert(base_config) -> None:
    base_config.secrets.dry_run = False
    base_config.secrets.telegram_bot_token = "123:TOK"
    base_config.secrets.telegram_chat_id = "42"
    base_config.capture.ytdlp_failure_alert_threshold = 1

    sent_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_urls.append(str(request.url))
        return httpx.Response(200, json={"ok": True})

    # Case 1: channel offline -> yt-dlp is NOT called
    with (
        patch(
            "app.main.check_channel_live_http",
            AsyncMock(return_value=LiveCheckResult(is_live=False, reason="not_live")),
        ),
        patch("app.main.extract_stream_url_ytdlp", AsyncMock()) as mock_ytdlp,
    ):
        await run_bot(base_config, frames_only=True, run_once=True)
        mock_ytdlp.assert_not_called()

    # Case 2: channel live but yt-dlp fails -> alert sent and error logged
    from app.live_check import YtDlpError

    orig_async_client = httpx.AsyncClient
    with (
        patch(
            "app.main.check_channel_live_http",
            AsyncMock(
                return_value=LiveCheckResult(
                    is_live=True,
                    video_id="VID1",
                    watch_url="https://www.youtube.com/watch?v=VID1",
                    title="Live",
                )
            ),
        ),
        patch(
            "app.main.extract_stream_url_ytdlp",
            AsyncMock(side_effect=YtDlpError("Sign in to confirm you're not a bot")),
        ),
        patch(
            "app.main.httpx.AsyncClient",
            side_effect=lambda **kw: orig_async_client(
                transport=httpx.MockTransport(handler), **kw
            ),
        ),
    ):
        await run_bot(base_config, frames_only=True, run_once=True)

    assert any("sendMessage" in u for u in sent_urls)
