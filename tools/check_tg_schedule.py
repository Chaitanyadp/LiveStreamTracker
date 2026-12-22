"""Optional helper to inspect Mayank's Telegram channel (@thetraderoomss) for stream hours & links.

Requires `telethon` (not in runtime requirements.txt; install with `pip install telethon`)
and TELEGRAM_API_ID / TELEGRAM_API_HASH in .env. Uses its own `data/tg_schedule.session`
so it never collides with TelegramUserBot's session.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import sys
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

YT_URL_RE = re.compile(r"https?://(?:www\.)?(?:youtube\.com|youtu\.be)/\S+")
IST = ZoneInfo("Asia/Kolkata")


async def _scan(channel: str, limit: int, session_path: Path) -> int:
    try:
        from telethon import TelegramClient
    except ImportError:
        print("Telethon is not installed. Run: pip install telethon", file=sys.stderr)
        return 2

    api_id = int(os.getenv("TELEGRAM_API_ID") or "0")
    api_hash = (os.getenv("TELEGRAM_API_HASH") or "").strip()
    if not api_id or not api_hash:
        print("Set TELEGRAM_API_ID and TELEGRAM_API_HASH in .env first.", file=sys.stderr)
        return 2

    session_path.parent.mkdir(parents=True, exist_ok=True)
    client = TelegramClient(str(session_path), api_id, api_hash)
    await client.start()
    try:
        entity = await client.get_entity(channel)
        day_counts: Counter[str] = Counter()
        hour_counts: Counter[int] = Counter()
        yt_posts: list[tuple[str, str, str]] = []

        async for msg in client.iter_messages(entity, limit=limit):
            text = (msg.message or "").strip()
            dt_ist = msg.date.astimezone(IST)
            urls = YT_URL_RE.findall(text)
            if urls or "live" in text.lower() or "stream" in text.lower():
                day_counts[dt_ist.strftime("%a")] += 1
                hour_counts[dt_ist.hour] += 1
                yt_posts.append(
                    (
                        dt_ist.strftime("%Y-%m-%d %H:%M IST (%a)"),
                        ", ".join(urls) or "(no url)",
                        text.replace("\n", " ")[:120],
                    )
                )

        print(f"Scanned last {limit} messages from {channel}:")
        print("Stream/link weekday distribution (IST):", dict(day_counts.most_common()))
        print("Stream/link hour distribution (IST):   ", dict(sorted(hour_counts.items())))
        print("\nRecent stream/YouTube announcements:")
        for ts_str, urls_str, snippet in yt_posts[:20]:
            print(f"  {ts_str} | {urls_str} | {snippet}")
    finally:
        await client.disconnect()
    return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Inspect Telegram channel for stream hours/links")
    parser.add_argument(
        "--channel",
        default=os.getenv("TELEGRAM_TARGET_CHANNEL", "thetraderoomss"),
        help="Telegram @username or invite/channel ID",
    )
    parser.add_argument("--limit", type=int, default=150, help="Messages to scan")
    parser.add_argument(
        "--session",
        type=Path,
        default=Path("data/tg_schedule.session"),
        help="Dedicated Telethon session path",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_scan(args.channel, args.limit, args.session))


if __name__ == "__main__":
    raise SystemExit(main())
