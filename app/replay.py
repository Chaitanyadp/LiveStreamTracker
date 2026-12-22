"""Replay a recorded video or directory of frames and compare vision providers."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2

from .config import AppConfig, ConfigError, load_config
from .db import EventStore
from .frames import iter_frames
from .gate import FrameGate
from .logging_setup import setup_logging
from .notify import AlertDispatcher
from .pipeline import StreamProcessor
from .state import TradeSignal, TradeStateMachine
from .vision import (
    VisionAnalyzer,
    VisionBudgetGuard,
    VisionProvider,
    build_vision_provider,
)

log = logging.getLogger(__name__)


@dataclass
class ReplayReport:
    provider: str
    model: str
    stream_id: str
    frames_processed: int
    vision_calls: int
    total_cost_usd: float
    avg_latency_ms: float
    signals: list[tuple[float, TradeSignal]]


async def replay_frames(
    frames: Iterable[tuple[float, object]],
    *,
    config: AppConfig,
    stream_id: str,
    provider: VisionProvider,
    store: EventStore,
    notifier: AlertDispatcher | None = None,
    save_alert_frames: bool = False,
    wall_rpm_limit: float | None = None,
) -> ReplayReport:
    """Run the Gate -> Vision -> State pipeline across an ordered iterable of (ts_sec, bgr)."""
    gate = FrameGate(config.gate, project_root=config.project_root)
    state = TradeStateMachine(config.state)
    stream_clock = [0.0]
    budget = VisionBudgetGuard(
        max_per_minute=config.vision.max_calls_per_minute,
        max_per_stream=config.vision.max_calls_per_stream,
        clock=lambda: stream_clock[0],
    )
    analyzer = VisionAnalyzer(
        provider, config=config.vision, store=store, budget=budget
    )
    processor = StreamProcessor(
        stream_id=stream_id,
        stream_title=f"Replay: {stream_id}",
        config=config,
        gate=gate,
        analyzer=analyzer,
        state=state,
        store=store,
        notifier=notifier,
        save_alert_frames=save_alert_frames,
    )

    frame_count = 0
    vision_calls = 0
    total_cost = 0.0
    total_latency = 0.0
    collected: list[tuple[float, TradeSignal]] = []
    min_wall_gap = (60.0 / wall_rpm_limit) if wall_rpm_limit and wall_rpm_limit > 0 else 0.0
    last_wall_call = 0.0

    for ts_sec, frame_bgr in frames:
        frame_count += 1
        stream_clock[0] = float(ts_sec)
        outcome = await processor.process_frame(frame_bgr, ts_sec)
        if outcome.vision_output is not None:
            vision_calls += 1
            total_cost += outcome.vision_output.cost_usd
            total_latency += outcome.vision_output.latency_ms
            if min_wall_gap > 0:
                now = time.monotonic()
                wait_for = min_wall_gap - (now - last_wall_call) if last_wall_call else 0.0
                if wait_for > 0:
                    await asyncio.sleep(wait_for)
                last_wall_call = time.monotonic()
        for sig in outcome.signals:
            collected.append((ts_sec, sig))

    avg_lat = (total_latency / vision_calls) if vision_calls else 0.0
    return ReplayReport(
        provider=provider.name,
        model=provider.model_name,
        stream_id=stream_id,
        frames_processed=frame_count,
        vision_calls=vision_calls,
        total_cost_usd=total_cost,
        avg_latency_ms=avg_lat,
        signals=collected,
    )


def load_frames_from_dir(frames_dir: Path, interval_seconds: float) -> list[tuple[float, object]]:
    files = sorted(
        p
        for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
    )
    loaded: list[tuple[float, object]] = []
    for idx, path in enumerate(files):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None:
            loaded.append((idx * interval_seconds, img))
    return loaded


async def load_frames_from_video(
    video_path: Path, config: AppConfig, interval_seconds: float
) -> list[tuple[float, object]]:
    frames: list[tuple[float, object]] = []
    async for captured in iter_frames(
        str(video_path),
        ffmpeg_bin=config.capture.ffmpeg_bin,
        interval_seconds=interval_seconds,
        width=config.capture.width,
        height=config.capture.height,
        is_network=False,
    ):
        frames.append((captured.timestamp_sec, captured.image_bgr))
    return frames


def format_report(reports: list[ReplayReport]) -> str:
    lines = [
        "=== Replay Summary ===",
        f"{'Provider':<12} {'Model':<24} {'Frames':>6} {'Calls':>6} {'Avg ms':>8} {'Cost USD':>10} {'Signals':>8}",
    ]
    for r in reports:
        lines.append(
            f"{r.provider:<12} {r.model:<24} {r.frames_processed:>6} {r.vision_calls:>6} "
            f"{r.avg_latency_ms:>8.1f} ${r.total_cost_usd:>9.5f} {len(r.signals):>8}"
        )
    for r in reports:
        lines.append(f"\n[{r.provider}:{r.model}] Signals:")
        if not r.signals:
            lines.append("  (none)")
        for ts, sig in r.signals:
            alert_tag = "ALERT" if sig.should_alert else "log-only"
            lines.append(
                f"  t={ts:6.1f}s  {sig.kind:<13} {sig.instrument:<10} {sig.side:<6} "
                f"size={sig.size or '-':<8} conf={sig.confidence:.2f} ({alert_tag})"
            )
    return "\n".join(lines)


async def _run_cli(args: argparse.Namespace, config: AppConfig) -> int:
    if args.video is None and args.frames_dir is None:
        raise ConfigError("Pass either --video <path.mp4> or --frames-dir <dir>")

    interval = args.interval or config.capture.frame_interval_seconds
    if args.video is not None:
        frames = await load_frames_from_video(args.video, config, interval)
        default_stream_id = f"replay_{args.video.stem}"
    else:
        frames = load_frames_from_dir(args.frames_dir, interval)
        default_stream_id = f"replay_{args.frames_dir.name}"

    if not frames:
        print("No readable frames found.")
        return 1

    stream_id = args.stream_id or default_stream_id
    providers_to_run = (
        ["gemini", "anthropic"] if args.provider == "both" else [args.provider or config.vision.provider]
    )

    store = EventStore(config.db_file)
    notifier = AlertDispatcher(config) if args.notify else None
    reports: list[ReplayReport] = []

    try:
        for prov_name in providers_to_run:
            prov = build_vision_provider(config, provider_override=prov_name)
            rep = await replay_frames(
                frames,
                config=config,
                stream_id=f"{stream_id}_{prov_name}",
                provider=prov,
                store=store,
                notifier=notifier,
                save_alert_frames=args.save_frames,
                wall_rpm_limit=args.wall_rpm,
            )
            reports.append(rep)
    finally:
        if notifier is not None:
            await notifier.aclose()
        store.close()

    print(format_report(reports))
    if args.json_out is not None:
        payload = [
            {
                "provider": r.provider,
                "model": r.model,
                "stream_id": r.stream_id,
                "frames_processed": r.frames_processed,
                "vision_calls": r.vision_calls,
                "total_cost_usd": r.total_cost_usd,
                "avg_latency_ms": r.avg_latency_ms,
                "signals": [
                    {
                        "t": ts,
                        "kind": s.kind,
                        "instrument": s.instrument,
                        "side": s.side,
                        "size": s.size,
                        "confidence": s.confidence,
                        "should_alert": s.should_alert,
                    }
                    for ts, s in r.signals
                ],
            }
            for r in reports
        ]
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay recorded stream or frames through the detector")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--video", type=Path, default=None, help="Recorded MP4/MKV file")
    parser.add_argument("--frames-dir", type=Path, default=None, help="Directory of PNG/JPG frames")
    parser.add_argument("--stream-id", type=str, default=None, help="Custom stream ID for SQLite logs")
    parser.add_argument("--interval", type=float, default=None, help="Seconds between frames")
    parser.add_argument(
        "--provider",
        choices=["gemini", "anthropic", "both"],
        default=None,
        help="Vision provider to run (or 'both' to compare)",
    )
    parser.add_argument("--notify", action="store_true", help="Send Telegram/configured alerts during replay")
    parser.add_argument("--save-frames", action="store_true", help="Save frames for detected events")
    parser.add_argument(
        "--wall-rpm",
        type=float,
        default=12.0,
        help="Pace live API calls during fast-forward replay (calls/min, 0 to disable)",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Write JSON report to file")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        setup_logging(None, config.secrets.log_level)
        return asyncio.run(_run_cli(args, config))
    except Exception as exc:
        print(f"Replay failed: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
