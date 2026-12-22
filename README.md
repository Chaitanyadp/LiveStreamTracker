# Trade Alert Bot (`LiveStreamTracker`)

Always-on Python bot that monitors **The Trade Room (Mayank Raj)** on YouTube (`UC9zh516XCUhN1EVIdblTXXQ`) and sends a Telegram photo alert when a **filled** position opens, flips, or closes—while ignoring TradingView's long/short drawing tool.

## Pipeline Overview

1. **Active hours & HTTP `/live` check (`app/live_check.py`)**: Checks `https://www.youtube.com/channel/UC9zh516XCUhN1EVIdblTXXQ/live` via plain HTTP every 3 minutes inside IST `active_hours`. Only calls `yt-dlp` once the stream is actually live.
2. **Frame grabber (`app/frames.py`)**: Uses `ffmpeg` to pull one `1280x720` frame every 2 seconds.
3. **Free OpenCV gate (`app/gate.py`)**:
   - Template-matches the calibrated panel anchor (e.g. `"Positions"` tab label) when enabled. If hidden, skips crop vision calls and runs a downscaled full-frame check at most every 10 s when the screen changes.
   - Drops unchanged frames in `crop_box`, saving vision API calls.
4. **Vision check (`app/vision.py`)**: Sends the panel crop + downscaled full frame to **Gemini** (default) or **Anthropic (`claude-haiku-5-5`)** using a shared Pydantic schema (`VisionResult`), bounded by per-minute and per-stream caps.
5. **Per-instrument state machine (`app/state.py`)**:
   - Tracks positions per normalized instrument (`ENTRY` after 2 consecutive positives, `EXIT` after 3 consecutive negatives, single `FLIP` alert on `LONG ↔ SHORT`, optional `SIZE_CHANGE` and `PENDING_ORDER` logging).
   - Hidden/obscured frames set panel state to `unknown` and never fire false `EXIT` alerts.
6. **Notifier & SQLite (`app/notify.py`, `app/db.py`)**: Sends Telegram `sendPhoto` (optional `ntfy` / `pushover` backends) and logs events + token costs to `data/trade_alert.db`.

---

## Local Setup (macOS)

```bash
cd /Users/cpatil/projs/AI/LiveStreamTracker
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Fill in `.env`:
- `GEMINI_API_KEY` (can be copied from `TelegramUserBot/.env`; add `ANTHROPIC_API_KEY` if using/comparing `anthropic`)
- `TELEGRAM_BOT_TOKEN` (create a dedicated bot with `@BotFather`, then open a chat with it and send `/start`)
- `TELEGRAM_CHAT_ID` (your Telegram user/chat ID, e.g. same as `TelegramUserBot`'s `ALERT_CHAT_ID`)

### Optional: iOS Critical Alerts (`ntfy` or `Pushover`)
`ALERT_BACKENDS` defaults to `telegram`. If you want iOS Do-Not-Disturb critical alerts as well, set:
```env
ALERT_BACKENDS=telegram,ntfy
NTFY_TOPIC=your-long-random-topic
NTFY_PRIORITY=5
```
(Or configure `pushover` variables in `.env`.)

---

## Milestone Verification & Calibration

### M1: Test Telegram Delivery
```bash
python -m tools.test_alert
```

### Verify the Channel `/live` URL with `yt-dlp`
```bash
yt-dlp --no-playlist -j "https://www.youtube.com/channel/UC9zh516XCUhN1EVIdblTXXQ/live" | head -c 500
```

### M0/M2: Capture Calibration Screenshots & Pick Crop Box
Grab frames from a past stream URL or local MP4:
```bash
python -m tools.capture "https://www.youtube.com/watch?v=CNI2j6nIG4k" --at 15:00 35:00 1:10:00
# or grab one frame every 30 seconds:
python -m tools.capture path/to/recorded.mp4 --every 30 --limit 20
```
Pick the Positions panel crop box and optional `"Positions"` label anchor interactively (`cv2.selectROI`):
```bash
python -m tools.crop_picker data/captures/capture_00h15m00s.jpg
```
This writes normalized `gate.crop_box` and `gate.panel_anchor` directly into `config.yaml`.

To run M2 live frame logging without vision API calls:
```bash
python -m app.main --frames-only
```

### M3: Replay & Compare Providers (`gemini` vs `anthropic`)
```bash
python -m app.replay --video path/to/stream.mp4 --provider both
# or on captured frames:
python -m app.replay --frames-dir data/captures --provider gemini
```

### Optional: Check Mayank's Telegram Channel (`@thetraderoomss`) for Stream Schedule
```bash
pip install telethon
python -m tools.check_tg_schedule --limit 150
```

---

### Double-Check Alerts with Claude
With `vision.double_check.enabled: true`, Claude looks at the frame again before an entry, flip or exit alert is sent. It runs through Claude Code (`claude -p`) on a Claude plan, so it needs no API key.

- **Setup:** run `claude setup-token` and put the token in `.env` as `CLAUDE_CODE_OAUTH_TOKEN`. On a Mac where Claude Code is already signed in, no token is needed.
- **Agrees:** the alert is sent, with the size corrected if the first read was wrong.
- **Sees no such trade:** the alert is dropped and logged as `REJECTED_ENTRY` or `REJECTED_EXIT`, with its frame saved.
- **Can't tell, or reads the other direction:** the alert is sent with `[unsure]` in the title.
- **Unavailable or near the plan limit:** the alert is sent, marked "Not double-checked".

---

## Running Tests

```bash
pytest -v
```

---

## Docker Deployment (AMD64 & ARM64 / Oracle Free Tier)

The `Dockerfile` installs `ffmpeg`, multi-arch **Deno** (for `yt-dlp-ejs` YouTube extraction), and `opencv-python-headless`. On startup, `entrypoint.sh` updates `yt-dlp[default]`.

```bash
docker compose up -d --build
docker compose logs -f
```

### Cookies for Datacenter IPs
If YouTube prompts *"Sign in to confirm you're not a bot"* on a VPS:
1. Export `cookies.txt` (Netscape format) from a **throwaway Google account** to `./cookies/youtube.txt`.
2. Set `YTDLP_COOKIES_FILE=/app/cookies/youtube.txt` in `.env`.

### Daily Restart Cron (Keeps `yt-dlp` Updated)
On the VPS host (`crontab -e`), restart the container daily outside stream hours (e.g. 04:15 IST = 22:45 UTC):
```cron
45 22 * * * cd /path/to/LiveStreamTracker && docker compose restart trade-alert-bot >> /var/log/trade-alert-cron.log 2>&1
```
