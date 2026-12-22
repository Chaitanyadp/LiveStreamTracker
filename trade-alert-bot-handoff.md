# Handoff: Trade Alert Bot

Attach this file to a new chat and say: "Continue the Trade Alert Bot project from this handoff."

Last updated: 26 Nov 2026

---

## 1. What we're building

A small always-on Python bot that watches a YouTube trading live stream and sends me a **Telegram alert (with a screenshot) only when the streamer actually opens a trade**.

- **Stream:** The Trade Room, by Mayank Raj. Example stream: https://www.youtube.com/live/CNI2j6nIG4k ("Live Crypto & Gold Analysis"). He streams crypto and gold analysis.
- **Hard requirement:** do **not** alert when he only draws the long/short position tool, trend lines, or does chart analysis. Alert **only on a filled position**.
- His YouTube description lists official Telegram groups, but its disclaimers say he gives no buy/sell recommendations. So those groups are unlikely to post his entries, and this bot is needed.
- I'm a full-stack engineer (Python, FastAPI, PostgreSQL, Redis, Celery), so technical depth is fine.

## 2. Status

- **Phase:** planning done, implementation not started.
- **Blocker (M0):** I still need to provide 4–5 screenshots from his stream:
  1. while he is in a trade (positions panel visible),
  2. with only the long/short drawing tool on the chart,
  3. an idle/plain chart,
  4. any other screen layout he switches to (webcam, broker app, etc.).
- **Plan doc (full plan, with milestone status column):** https://claude.ai/artifact/Dn57AcHqGnuSBUuqWyE3kj

## 3. Design decisions so far

### Pipeline (6 stages, one asyncio process)
1. **Live check:** yt-dlp checks the channel's `/live` page every 3 minutes (no API quota).
2. **Frame grabber:** ffmpeg pulls one 720p frame every 2 seconds while live.
3. **Change gate (free, every frame):** crop the broker's positions panel and compare it with the previous frame. Unchanged frames are dropped. The crop box comes from the calibration screenshots.
4. **Vision check (paid, only on change):** send the crop plus a small full frame to Claude Haiku 5.5 (`claude-haiku-5-5`). It returns JSON: `in_position`, `side`, `instrument`, `size`, `confidence`, `evidence`. The prompt tells it explicitly to ignore shaded long/short drawing boxes.
5. **Trade state:** flat → "in trade" after **2 positive checks in a row**; back to flat after **3 negatives**. A frame where the panel isn't visible counts as "unknown" and changes nothing.
6. **Telegram alert:** the bot sends the screenshot with side and instrument. One trade, one alert.

- **Fallback:** if the panel is hidden for long stretches, check the full frame every 10 seconds (costlier, so only when the crop is missing).
- **Phase 2 (optional):** an audio check with faster-whisper for spoken entries ("I'm in", "entry taken"), used to add confidence. Also exit alerts and a daily summary.

### Real trade vs. drawing tool

| On screen | Real trade | Drawing tool only |
| --- | --- | --- |
| Positions / Trade tab | New row with lot size and P&L | No change |
| Chart | Position line with quantity and live P&L label | Shaded green/red target and stop boxes |
| Pop-up | "Order filled" / "Position opened" | None |
| What he says | "I'm in", "entry taken" | "If it breaks here, I'd go long" |

### Tech stack
| Part | Choice |
| --- | --- |
| Runtime | Python 3.12, asyncio (no Celery/Redis needed) |
| Stream access | yt-dlp + ffmpeg |
| Image work | OpenCV, NumPy |
| Vision model | Claude Haiku 5.5 via the Anthropic SDK |
| Alerts | Telegram Bot API via httpx (`sendPhoto`) |
| Storage | SQLite (event log, alert history, model cost) |
| Deploy | Docker Compose, `restart: unless-stopped` |
| Audio (phase 2) | faster-whisper |

### Repo layout
```text
trade-alert/
  config.yaml          # channel, crop box, timings
  .env.example         # TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, ANTHROPIC_API_KEY
  app/
    main.py            # async loop wiring the stages
    live_check.py      # is the channel live?
    frames.py          # ffmpeg frame grabber
    gate.py            # crop + change detection
    vision.py          # Claude call, JSON parsing
    state.py           # flat / in trade logic
    notify.py          # Telegram sender
    replay.py          # run the pipeline on a recorded stream
  tests/fixtures/      # calibration screenshots
  Dockerfile
  docker-compose.yml
```

## 4. Where it runs

- **In Claude:** write the code, tests and prompt, and test detection offline on uploaded screenshots. Claude's workspace has **no internet access**, so it can't reach YouTube, Telegram or the Claude API, and it doesn't keep running between messages. Scheduled tasks run at most hourly, which is too slow.
- **On my machine:** laptop while testing, then a small VPS. One Docker container. I supply three secrets: Telegram bot token, my chat ID, Anthropic API key.

## 5. Milestones (all "Not started")

| # | Milestone | Done when | Who |
| --- | --- | --- | --- |
| M0 | Calibration inputs | 4–5 screenshots in hand | Me |
| M1 | Skeleton + Telegram | A test command puts a photo on my phone | Claude builds; I add the bot token |
| M2 | Live check + frames | Logs "LIVE" and saves a frame every 2 s during a stream | Claude builds; I run it |
| M3 | Detector | Fixture tests pass; replay of 2 past streams catches every trade with zero alerts on drawings | Claude builds; I run the replay |
| M4 | Always on | Runs a full stream unattended in Docker, with a Telegram ping at stream start and end | I deploy |
| M5 | Extras (optional) | Exit alerts, audio check, daily summary | Both |

## 6. Testing plan
1. **Fixture tests (in Claude):** each screenshot labeled "trade" / "no trade"; pytest checks the gate and state logic.
2. **Replay (my machine):** pick 2–3 of his past streams, note the times he entered trades, run `replay.py`, compare.
3. **Pass bar:** every trade caught, zero alerts on drawings, each alert within ~15 s of the entry appearing on screen.
4. **Shadow run:** run live for a few streams with alerts tagged `[test]`; note misses and false alarms; tune the crop and prompt.

## 7. Risks and limits
- **Stream delay:** YouTube live runs roughly 5–30 s behind, plus ~15 s for the bot. Fine for awareness, risky for copying fast trades.
- **Off-screen trading:** if he places orders on a screen viewers don't see, the panel check is blind; only the audio check helps.
- **Layout changes:** a new broker, theme or panel position breaks the crop. One fresh screenshot fixes it; the full-frame fallback covers the gap.
- **yt-dlp breakage:** YouTube changes often break it, so update it weekly in the container.
- **Model cost:** called only on panel changes, with a per-minute cap; measure real cost in replay.
- **YouTube's terms:** they don't allow downloading streams, so keep this personal and don't share frames publicly.

## 8. Open decisions (defaults apply until I decide)
- Alert on pending (limit) orders too, or only filled positions? **Default: filled only.**
- Second alert when the trade closes? **Default: yes, short separate message.**
- Laptop or VPS? **Default: laptop while testing, VPS once reliable.**
- Claude or Gemini for the vision check? **Default: Claude Haiku 5.5.**
- His usual stream days and hours? **Default: check every 3 minutes, all day.**

## 9. Next step
I'll upload the calibration screenshots. Then Claude sets the crop box and builds M1 → M3 (skeleton + Telegram notifier, live check + frame grabber, detector with fixture tests and replay mode).
