"""ffmpeg frame grabber for live streams and local video files."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

import cv2
import numpy as np

log = logging.getLogger(__name__)


class FrameGrabError(RuntimeError):
    """Raised when ffmpeg fails unexpectedly."""


@dataclass(frozen=True)
class CapturedFrame:
    index: int
    timestamp_sec: float
    captured_at: datetime
    image_bgr: np.ndarray


def build_ffmpeg_command(
    source: str,
    *,
    ffmpeg_bin: str = "ffmpeg",
    interval_seconds: float = 2.0,
    width: int = 1280,
    height: int = 720,
    is_network: bool = True,
) -> list[str]:
    """Construct the ffmpeg command outputting raw BGR24 frames on stdout."""
    fps_expr = f"1/{interval_seconds:g}"
    vf = (
        f"fps={fps_expr},"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
    if is_network:
        cmd.extend(
            [
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_delay_max",
                "5",
            ]
        )
    cmd.extend(
        [
            "-i",
            source,
            "-an",
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
    )
    return cmd


async def iter_frames(
    source: str,
    *,
    ffmpeg_bin: str = "ffmpeg",
    interval_seconds: float = 2.0,
    width: int = 1280,
    height: int = 720,
    is_network: bool | None = None,
) -> AsyncIterator[CapturedFrame]:
    """Yield BGR numpy arrays from an HLS/stream URL or local video via ffmpeg."""
    if is_network is None:
        is_network = source.startswith(("http://", "https://", "rtmp://", "rtsp://"))

    cmd = build_ffmpeg_command(
        source,
        ffmpeg_bin=ffmpeg_bin,
        interval_seconds=interval_seconds,
        width=width,
        height=height,
        is_network=is_network,
    )

    frame_bytes = width * height * 3
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise FrameGrabError(f"ffmpeg binary not found: {ffmpeg_bin}") from exc

    assert proc.stdout is not None
    assert proc.stderr is not None

    index = 0
    try:
        while True:
            try:
                raw = await proc.stdout.readexactly(frame_bytes)
            except asyncio.IncompleteReadError as exc:
                if len(exc.partial) == 0:
                    break
                log.debug("Truncated trailing frame (%d bytes) ignored", len(exc.partial))
                break

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3)).copy()
            yield CapturedFrame(
                index=index,
                timestamp_sec=index * interval_seconds,
                captured_at=datetime.now(timezone.utc),
                image_bgr=frame,
            )
            index += 1
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        else:
            await proc.wait()

        with contextlib.suppress(Exception):
            stderr_b = await asyncio.wait_for(proc.stderr.read(), timeout=1.0)
            stderr = stderr_b.decode("utf-8", errors="replace").strip()
            if proc.returncode not in (0, None, -15) and stderr:
                log.warning("ffmpeg exited (%s): %s", proc.returncode, stderr[-300:])


def save_frame_jpeg(image_bgr: np.ndarray, dest: Path, quality: int = 90) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise FrameGrabError(f"Failed to encode JPEG frame for {dest}")
    dest.write_bytes(encoded.tobytes())
    return dest


def prune_saved_frames(frames_dir: Path, max_files: int) -> int:
    """Keep only the newest `max_files` frames in `frames_dir`."""
    if not frames_dir.exists() or max_files <= 0:
        return 0
    files = sorted(
        (p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".png")),
        key=lambda p: p.stat().st_mtime,
    )
    excess = len(files) - max_files
    if excess <= 0:
        return 0
    for old in files[:excess]:
        with contextlib.suppress(OSError):
            old.unlink()
    return excess
