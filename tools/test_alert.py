"""M1 test command: send a photo alert to verify Telegram/notifier delivery."""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from app.config import ConfigError, load_config, validate_runtime_secrets
from app.gate import encode_jpeg_bytes
from app.notify import AlertDispatcher, AlertMessage


def _build_test_card() -> bytes:
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (24, 28, 36)
    cv2.rectangle(img, (20, 20), (620, 340), (60, 180, 110), 2)
    cv2.putText(
        img,
        "Trade Alert Bot - M1 Test",
        (45, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (240, 244, 250),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        datetime.now(timezone.utc).strftime("UTC %Y-%m-%d %H:%M:%S"),
        (45, 175),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (160, 220, 180),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Telegram sendPhoto check OK",
        (45, 240),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (180, 190, 205),
        1,
        cv2.LINE_AA,
    )
    return encode_jpeg_bytes(img, quality=90)


async def _run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.dry_run:
        config.secrets.dry_run = True
    validate_runtime_secrets(config, require_vision=False, require_alerts=not config.secrets.dry_run)

    if args.image:
        image_bytes = args.image.read_bytes()
    else:
        image_bytes = _build_test_card()

    dispatcher = AlertDispatcher(config)
    try:
        result = await dispatcher.send(
            AlertMessage(
                title="Trade Alert Bot — Test Alert",
                body=(
                    f"Backends: {', '.join(dispatcher.backend_names)}\n"
                    f"Channel: {config.stream.live_url}"
                ),
                image=image_bytes,
            )
        )
    finally:
        await dispatcher.aclose()

    if config.secrets.dry_run:
        print("Dry-run test complete (no message sent).")
        return 0
    if result.delivered:
        print(f"Delivered via: {', '.join(result.backends_delivered or [])}")
        return 0
    print("Alert delivery failed. Check logs / .env tokens.", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Send a test photo alert (M1 verification)")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--image", type=Path, default=None, help="Optional image file to send")
    parser.add_argument("--dry-run", action="store_true", help="Do not hit external APIs")
    args = parser.parse_args(argv)
    try:
        return asyncio.run(_run(args))
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
