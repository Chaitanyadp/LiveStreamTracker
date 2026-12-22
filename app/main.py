"""Main async supervisor loop for live YouTube trade detection."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
import time
from pathlib import Path

import httpx

from .config import AppConfig, ConfigError, load_config, validate_runtime_secrets
from .db import EventStore
from .double_check import DoubleChecker, build_double_checker
from .frames import iter_frames, prune_saved_frames, save_frame_jpeg
from .gate import FrameGate
from .live_check import (
    ResolvedStream,
    YtDlpError,
    check_channel_live_http,
    extract_stream_url_ytdlp,
)
from .logging_setup import setup_logging
from .notify import AlertDispatcher
from .pipeline import StreamProcessor
from .state import TradeStateMachine
from .vision import VisionAnalyzer, build_vision_provider

log = logging.getLogger(__name__)


async def _sleep_or_stop(stop_event: asyncio.Event, seconds: float) -> None:
    if seconds <= 0:
        return
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(stop_event.wait(), timeout=seconds)


async def run_bot(
    config: AppConfig,
    *,
    frames_only: bool = False,
    run_once: bool = False,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Poll /live, grab frames while live, and alert on filled trades."""
    validate_runtime_secrets(
        config,
        require_vision=not frames_only,
        require_alerts=not frames_only and not config.secrets.dry_run,
    )

    stop = stop_event or asyncio.Event()
    store = EventStore(config.db_file)
    notifier = AlertDispatcher(config)
    http = httpx.AsyncClient(timeout=config.stream.http_timeout_seconds)

    analyzer: VisionAnalyzer | None = None
    double_checker: DoubleChecker | None = None
    if not frames_only:
        provider = build_vision_provider(config)
        analyzer = VisionAnalyzer(provider, config=config.vision, store=store)
        double_checker = build_double_checker(config, store)

    ytdlp_failures = 0
    last_ytdlp_alert_at = 0.0
    outside_hours_logged = False

    log.info(
        "Bot started: channel=%s frames_only=%s vision=%s double_check=%s backends=%s dry_run=%s",
        config.stream.channel_id,
        frames_only,
        f"{analyzer.provider_name}:{analyzer.model_name}" if analyzer else "disabled",
        config.vision.double_check.model if double_checker else "off",
        ",".join(notifier.backend_names) or "none",
        config.secrets.dry_run,
    )

    try:
        while not stop.is_set():
            if not config.stream.active_hours.is_active():
                if not outside_hours_logged:
                    log.info("Outside configured active_hours (%s); waiting", config.stream.active_hours.timezone)
                    outside_hours_logged = True
                if run_once:
                    break
                await _sleep_or_stop(stop, min(60.0, float(config.stream.poll_interval_seconds)))
                continue

            outside_hours_logged = False
            live_status = await check_channel_live_http(
                config.stream.live_url,
                http,
                timeout=config.stream.http_timeout_seconds,
            )

            if not live_status.is_live:
                log.info("Channel offline (%s)", live_status.reason)
                if run_once:
                    break
                await _sleep_or_stop(stop, float(config.stream.poll_interval_seconds))
                continue

            log.info(
                "LIVE detected via HTTP (%s): video_id=%s title=%r",
                live_status.reason,
                live_status.video_id,
                live_status.title,
            )

            target_url = live_status.watch_url or config.stream.live_url
            try:
                resolved = await extract_stream_url_ytdlp(
                    target_url,
                    ytdlp_bin=config.capture.ytdlp_bin,
                    cookies_file=config.cookies_file,
                    max_height=config.capture.height,
                )
                ytdlp_failures = 0
            except YtDlpError as exc:
                ytdlp_failures += 1
                log.error("yt-dlp extraction failed (%d): %s", ytdlp_failures, exc)
                store.record_event(
                    stream_id=live_status.video_id or "unknown",
                    kind="YTDLP_ERROR",
                    details=str(exc),
                )
                now = time.monotonic()
                if (
                    ytdlp_failures >= config.capture.ytdlp_failure_alert_threshold
                    and (now - last_ytdlp_alert_at)
                    >= config.capture.ytdlp_failure_alert_cooldown_seconds
                ):
                    await notifier.send_text(
                        "yt-dlp extraction failing",
                        f"Channel is live, but yt-dlp failed {ytdlp_failures}x:\n{exc}",
                    )
                    last_ytdlp_alert_at = now
                if run_once:
                    break
                await _sleep_or_stop(stop, float(config.stream.poll_interval_seconds))
                continue

            await _handle_live_stream(
                config=config,
                resolved=resolved,
                http=http,
                store=store,
                notifier=notifier,
                analyzer=analyzer,
                double_checker=double_checker,
                frames_only=frames_only,
                stop=stop,
            )

            if run_once:
                break
            await _sleep_or_stop(stop, float(config.stream.poll_interval_seconds))
    finally:
        await http.aclose()
        await notifier.aclose()
        store.close()


async def _handle_live_stream(
    *,
    config: AppConfig,
    resolved: ResolvedStream,
    http: httpx.AsyncClient,
    store: EventStore,
    notifier: AlertDispatcher,
    analyzer: VisionAnalyzer | None,
    double_checker: DoubleChecker | None,
    frames_only: bool,
    stop: asyncio.Event,
) -> None:
    stream_id = resolved.video_id
    store.record_event(
        stream_id=stream_id,
        kind="STREAM_START",
        details={"title": resolved.title, "watch_url": resolved.watch_url},
    )
    if config.alerts.ping_stream_lifecycle and not frames_only:
        await notifier.send_text(
            f"Stream live: {resolved.title}",
            f"Monitoring {resolved.watch_url}",
        )

    gate = FrameGate(config.gate, project_root=config.project_root)
    state = TradeStateMachine(config.state)
    processor: StreamProcessor | None = None
    if analyzer is not None:
        processor = StreamProcessor(
            stream_id=stream_id,
            stream_title=resolved.title,
            config=config,
            gate=gate,
            analyzer=analyzer,
            state=state,
            store=store,
            notifier=notifier,
            double_checker=double_checker,
        )

    current_resolved = resolved
    stream_start_mono = time.monotonic()

    while not stop.is_set():
        frame_count = 0
        async for frame in iter_frames(
            current_resolved.stream_url,
            ffmpeg_bin=config.capture.ffmpeg_bin,
            interval_seconds=config.capture.frame_interval_seconds,
            width=config.capture.width,
            height=config.capture.height,
            is_network=True,
        ):
            if stop.is_set():
                break
            frame_count += 1
            elapsed = time.monotonic() - stream_start_mono

            if frames_only or config.capture.save_all_frames:
                out_path = (
                    config.frames_path
                    / stream_id
                    / f"frame_{frame.index:06d}.jpg"
                )
                save_frame_jpeg(frame.image_bgr, out_path, quality=85)
                if frame.index % 25 == 0:
                    prune_saved_frames(out_path.parent, config.capture.max_saved_frames)

            if processor is not None:
                outcome = await processor.process_frame(frame.image_bgr, elapsed)
                if outcome.signals:
                    for sig in outcome.signals:
                        log.info(
                            "Signal: %s %s %s (alert=%s)",
                            sig.kind,
                            sig.instrument,
                            sig.side,
                            sig.should_alert,
                        )

        if stop.is_set():
            break

        # ffmpeg ended: verify whether the stream is genuinely over or just hiccupped.
        recheck = await check_channel_live_http(
            config.stream.live_url,
            http,
            timeout=config.stream.http_timeout_seconds,
        )
        if not recheck.is_live:
            log.info("Stream %s ended (%s)", stream_id, recheck.reason)
            break

        log.warning(
            "ffmpeg stream %s ended after %d frames while channel is still live; reconnecting",
            stream_id,
            frame_count,
        )
        await _sleep_or_stop(stop, 5.0)
        if stop.is_set():
            break
        try:
            current_resolved = await extract_stream_url_ytdlp(
                recheck.watch_url or config.stream.live_url,
                ytdlp_bin=config.capture.ytdlp_bin,
                cookies_file=config.cookies_file,
                max_height=config.capture.height,
            )
        except YtDlpError as exc:
            log.error("Reconnect yt-dlp failed: %s", exc)
            break

    total_calls = store.stream_call_count(stream_id)
    total_cost = store.stream_cost(stream_id)
    store.record_event(
        stream_id=stream_id,
        kind="STREAM_END",
        cost=total_cost,
        details={"title": resolved.title, "vision_calls": total_calls},
    )
    if config.alerts.ping_stream_lifecycle and not frames_only:
        await notifier.send_text(
            f"Stream ended: {resolved.title}",
            f"Vision calls: {total_calls} · Estimated cost: ${total_cost:.4f}",
        )


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop_event.set)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The Trade Room YouTube live trade alert bot")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--frames-only",
        action="store_true",
        help="M2 mode: detect live stream and save frames every N seconds without calling vision",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single poll / stream check cycle and exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run vision and state logic without sending alerts",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2

    if args.dry_run:
        config.secrets.dry_run = True

    setup_logging(config.log_file, config.secrets.log_level)

    async def _runner() -> None:
        stop_event = asyncio.Event()
        _install_signal_handlers(stop_event)
        await run_bot(
            config,
            frames_only=args.frames_only,
            run_once=args.once,
            stop_event=stop_event,
        )

    try:
        asyncio.run(_runner())
    except ConfigError as exc:
        log.error("Startup failed: %s", exc)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
