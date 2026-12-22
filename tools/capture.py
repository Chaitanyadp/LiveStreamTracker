"""Capture frames from a YouTube URL or local video at timestamps or intervals."""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path

from app.config import load_config
from app.frames import iter_frames, save_frame_jpeg
from app.live_check import extract_stream_url_ytdlp


def parse_timestamp(text: str) -> float:
    """Parse '751', '12:31', or '1:02:10' into seconds."""
    parts = text.strip().split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp {text!r}; use ss, mm:ss, or hh:mm:ss") from exc
    if not nums or len(nums) > 3:
        raise ValueError(f"Invalid timestamp {text!r}")
    total = 0.0
    for n in nums:
        total = total * 60.0 + n
    return total


def fmt_ts_slug(seconds: float) -> str:
    sec = int(round(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{s:02d}s"


def grab_frame_at(
    source: str,
    timestamp_sec: float,
    out_file: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    width: int = 1280,
    height: int = 720,
) -> Path:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2"
    )
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{timestamp_sec:.3f}",
        "-i",
        source,
        "-frames:v",
        "1",
        "-vf",
        vf,
        "-q:v",
        "2",
        str(out_file),
    ]
    subprocess.run(cmd, check=True)
    return out_file


async def grab_every(
    source: str,
    interval_sec: float,
    out_dir: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    width: int = 1280,
    height: int = 720,
    limit: int | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    async for frame in iter_frames(
        source,
        ffmpeg_bin=ffmpeg_bin,
        interval_seconds=interval_sec,
        width=width,
        height=height,
    ):
        dest = out_dir / f"frame_{frame.index:05d}_{fmt_ts_slug(frame.timestamp_sec)}.jpg"
        save_frame_jpeg(frame.image_bgr, dest, quality=92)
        saved.append(dest)
        if limit is not None and len(saved) >= limit:
            break
    return saved


async def _run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    source: str = args.source
    if source.startswith(("http://", "https://")):
        print(f"Resolving YouTube stream/video via {config.capture.ytdlp_bin}...")
        resolved = await extract_stream_url_ytdlp(
            source,
            ytdlp_bin=config.capture.ytdlp_bin,
            cookies_file=config.cookies_file,
            max_height=config.capture.height,
        )
        print(f"Resolved: {resolved.title} ({resolved.video_id})")
        source = resolved.stream_url

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.at:
        for raw_ts in args.at:
            sec = parse_timestamp(raw_ts)
            dest = out_dir / f"capture_{fmt_ts_slug(sec)}.jpg"
            grab_frame_at(
                source,
                sec,
                dest,
                ffmpeg_bin=config.capture.ffmpeg_bin,
                width=config.capture.width,
                height=config.capture.height,
            )
            print(f"Saved {dest}")
        return 0

    interval = args.every or 10.0
    saved = await grab_every(
        source,
        interval,
        out_dir,
        ffmpeg_bin=config.capture.ffmpeg_bin,
        width=config.capture.width,
        height=config.capture.height,
        limit=args.limit,
    )
    print(f"Saved {len(saved)} frames to {out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Grab calibration frames from a YouTube URL or local MP4"
    )
    parser.add_argument("source", help="YouTube URL or path to local video file")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--at",
        nargs="+",
        default=None,
        help="Timestamps to capture (e.g. 12:31 18:02 1:02:10)",
    )
    parser.add_argument(
        "--every",
        type=float,
        default=None,
        help="Capture one frame every N seconds (default 10 when --at is omitted)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max frames to save when using --every",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/captures"),
        help="Output directory (default: data/captures)",
    )
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except Exception as exc:
        print(f"Capture failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
