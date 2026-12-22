"""Lightweight HTTP /live check and yt-dlp stream URL extraction."""

from __future__ import annotations

import asyncio
import html as html_lib
import json
import logging
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Cookie": "CONSENT=YES+cb.20210328-17-p0.en+FX+678",
}

_CANONICAL_RE = re.compile(
    r'<link[^>]+rel=["\']canonical["\'][^>]+href=["\'](https://www\.youtube\.com/watch\?v=([A-Za-z0-9_-]{6,}))["\']',
    re.IGNORECASE,
)
_VIDEO_ID_RE = re.compile(r'"videoId"\s*:\s*"([A-Za-z0-9_-]{6,})"')
_TITLE_META_RE = re.compile(
    r'<meta[^>]+name=["\']title["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)
_JSON_TITLE_RE = re.compile(r'"title"\s*:\s*"((?:\\.|[^"\\])+)"')


class YtDlpError(RuntimeError):
    """Raised when yt-dlp fails to resolve a live stream URL."""


@dataclass(frozen=True)
class LiveCheckResult:
    is_live: bool
    video_id: str | None = None
    watch_url: str | None = None
    title: str | None = None
    reason: str = ""


@dataclass(frozen=True)
class ResolvedStream:
    video_id: str
    title: str
    stream_url: str
    watch_url: str


_PLAYER_RESP_MARKER_RE = re.compile(r"ytInitialPlayerResponse\s*=\s*\{")


def _extract_player_response(body: str) -> dict | None:
    """Extract ytInitialPlayerResponse JSON object so sidebar cards are ignored."""
    match = _PLAYER_RESP_MARKER_RE.search(body)
    if not match:
        return None
    start = match.end() - 1
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(body[start:])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def parse_live_html(body: str, final_url: str = "") -> LiveCheckResult:
    """Determine whether a YouTube /live HTML response represents an active stream."""
    if not body:
        return LiveCheckResult(is_live=False, reason="empty_response")

    canonical_match = _CANONICAL_RE.search(body)
    video_id = canonical_match.group(2) if canonical_match else None
    watch_url = canonical_match.group(1) if canonical_match else None

    meta_match = _TITLE_META_RE.search(body)
    meta_title = html_lib.unescape(meta_match.group(1)).strip() if meta_match else None

    player = _extract_player_response(body)
    if player is not None:
        vdetails = player.get("videoDetails") or {}
        micro = (player.get("microformat") or {}).get("playerMicroformatRenderer") or {}
        live_details = micro.get("liveBroadcastDetails") or {}
        playability = player.get("playabilityStatus") or {}

        video_id = video_id or vdetails.get("videoId")
        if video_id and not watch_url:
            watch_url = f"https://www.youtube.com/watch?v={video_id}"
        title = (
            vdetails.get("title")
            or (micro.get("title") or {}).get("simpleText")
            or meta_title
        )

        status = str(playability.get("status") or "")
        is_live_now = bool(live_details.get("isLiveNow"))
        is_live = bool(vdetails.get("isLive"))
        is_upcoming = bool(vdetails.get("isUpcoming"))

        if status == "LIVE_STREAM_OFFLINE":
            return LiveCheckResult(
                is_live=False,
                video_id=video_id,
                watch_url=watch_url,
                title=title,
                reason="stream_offline",
            )
        if is_upcoming and not is_live_now:
            return LiveCheckResult(
                is_live=False,
                video_id=video_id,
                watch_url=watch_url,
                title=title,
                reason="scheduled_upcoming",
            )
        if is_live_now or (is_live and not is_upcoming and video_id is not None):
            return LiveCheckResult(
                is_live=True,
                video_id=video_id,
                watch_url=watch_url,
                title=title,
                reason="live_now",
            )
        return LiveCheckResult(
            is_live=False,
            video_id=video_id,
            watch_url=watch_url,
            title=title,
            reason="not_live",
        )

    # Minimal fallback when ytInitialPlayerResponse JSON wrapper is absent
    has_is_live_now = '"isLiveNow":true' in body or '"isLiveNow": true' in body
    is_upcoming = '"isUpcoming":true' in body or '"isUpcoming": true' in body
    is_offline = '"LIVE_STREAM_OFFLINE"' in body

    if not video_id:
        vid_match = _VIDEO_ID_RE.search(body)
        if vid_match:
            video_id = vid_match.group(1)
            watch_url = f"https://www.youtube.com/watch?v={video_id}"

    if not watch_url and "watch?v=" in final_url:
        watch_url = final_url

    title: str | None = None
    meta_match = _TITLE_META_RE.search(body)
    if meta_match:
        title = html_lib.unescape(meta_match.group(1)).strip()
    else:
        title_match = _JSON_TITLE_RE.search(body)
        if title_match:
            try:
                title = json.loads(f'"{title_match.group(1)}"')
            except json.JSONDecodeError:
                title = title_match.group(1)

    if is_offline:
        return LiveCheckResult(
            is_live=False,
            video_id=video_id,
            watch_url=watch_url,
            title=title,
            reason="stream_offline",
        )
    if is_upcoming and not has_is_live_now:
        return LiveCheckResult(
            is_live=False,
            video_id=video_id,
            watch_url=watch_url,
            title=title,
            reason="scheduled_upcoming",
        )
    if has_is_live_now and video_id is not None:
        return LiveCheckResult(
            is_live=True,
            video_id=video_id,
            watch_url=watch_url,
            title=title,
            reason="live_now",
        )

    return LiveCheckResult(
        is_live=False,
        video_id=video_id,
        watch_url=watch_url,
        title=title,
        reason="not_live",
    )


async def check_channel_live_http(
    live_url: str,
    http: httpx.AsyncClient,
    *,
    timeout: float = 15.0,
) -> LiveCheckResult:
    """Poll the YouTube /live page via plain HTTP without invoking yt-dlp."""
    try:
        response = await http.get(
            live_url,
            headers=_BROWSER_HEADERS,
            follow_redirects=True,
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return LiveCheckResult(is_live=False, reason=f"http_error:{exc.__class__.__name__}")

    if response.status_code != 200:
        return LiveCheckResult(is_live=False, reason=f"http_status:{response.status_code}")

    return parse_live_html(response.text, str(response.url))


async def extract_stream_url_ytdlp(
    target_url: str,
    *,
    ytdlp_bin: str = "yt-dlp",
    cookies_file: Path | None = None,
    max_height: int = 720,
    timeout: float = 45.0,
) -> ResolvedStream:
    """Call yt-dlp (only when channel is live) to get the playable stream URL and ID."""
    resolved_bin = shutil.which(ytdlp_bin)
    if resolved_bin is None:
        sibling = Path(sys.executable).parent / ytdlp_bin
        resolved_bin = str(sibling) if sibling.exists() else ytdlp_bin

    fmt = f"bv[height<={max_height}]/b[height<={max_height}]/best"
    cmd = [
        resolved_bin,
        "--no-playlist",
        "--no-warnings",
        "-j",
        "-f",
        fmt,
    ]
    if shutil.which("deno") is None:
        node_path = shutil.which("node")
        if node_path:
            cmd.extend(["--js-runtimes", f"node:{node_path}"])
    if cookies_file is not None and cookies_file.exists():
        cmd.extend(["--cookies", str(cookies_file)])
    cmd.append(target_url)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise YtDlpError(f"yt-dlp binary not found: {ytdlp_bin}") from exc

    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.wait()
        raise YtDlpError(f"yt-dlp timed out after {timeout}s") from exc

    stdout = stdout_b.decode("utf-8", errors="replace").strip()
    stderr = stderr_b.decode("utf-8", errors="replace").strip()

    if proc.returncode != 0:
        snippet = (stderr or stdout or "unknown error")[-400:]
        raise YtDlpError(f"yt-dlp exited with code {proc.returncode}: {snippet}")

    first_line = next((line for line in stdout.splitlines() if line.strip()), "")
    if not first_line:
        raise YtDlpError("yt-dlp returned empty JSON output")

    try:
        info = json.loads(first_line)
    except json.JSONDecodeError as exc:
        raise YtDlpError(f"yt-dlp returned invalid JSON: {first_line[:200]}") from exc

    stream_url = info.get("url") or info.get("manifest_url")
    if not stream_url:
        # Some extractors place the chosen format under requested_formats
        req = info.get("requested_formats") or []
        if req and isinstance(req, list):
            stream_url = req[0].get("url")
    if not stream_url:
        raise YtDlpError("yt-dlp JSON did not include a playable stream URL")

    video_id = str(info.get("id") or "unknown")
    title = str(info.get("title") or "Live Stream")
    watch_url = str(info.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}")
    return ResolvedStream(
        video_id=video_id,
        title=title,
        stream_url=str(stream_url),
        watch_url=watch_url,
    )
