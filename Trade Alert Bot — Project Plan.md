# Trade Alert Bot — Project Plan

Nov 25, 2026 · @cpatil

## Goal

Send a Telegram alert, with a screenshot, within about 15 seconds of Mayank Raj's trade appearing on [The Trade Room live stream](https://www.youtube.com/live/CNI2j6nIG4k).

- **Alert on:** a filled position. That means a new row in his broker's positions panel, a position line with lot size and live P&L, or an "order filled" pop-up.
- **Never alert on:** the long/short position drawing tool, trend lines, or chart analysis alone.
- **One trade, one alert.** An optional second alert when the position closes.

## How it works

Six stages run in one loop, and only a filled position confirmed twice reaches your phone.

&#91;embedded content: trade alert pipeline · 6 stages + optional audio\]

Most frames stop at the change gate, so the paid vision check runs only when the positions panel actually changes.

## Telling a real trade from the drawing tool

A drawn long/short box never changes the broker's positions panel, but a filled order always does. So the bot watches the panel first and the chart second.

| What's on screen | Real trade | Drawing tool only |
| --- | --- | --- |
| Positions / Trade tab | New row with lot size and P&L | No change |
| Chart | Position line with quantity and live P&L label | Shaded green and red target and stop boxes |
| Pop-up | "Order filled" or "Position opened" | None |
| What he says | "I'm in", "entry taken" | "If it breaks here, I'd go long" |

Detection runs in three layers, cheapest first:

1. **Change gate (free, every frame).** Crop the positions panel and compare it to the last frame. Unchanged frames are dropped. The crop box comes from your calibration screenshots.
2. **Vision check (paid, only on change).** Send the crop and a small full frame to Claude Haiku. It returns JSON: `in_position`, `side`, `instrument`, `size`, `confidence`, `evidence`. The prompt tells it to ignore shaded long/short boxes.
3. **Trade state.** Flat becomes "in trade" after 2 positive checks in a row, and flat again after 3 negatives. A frame where the panel isn't visible (webcam, another window) counts as unknown and changes nothing.

If he hides the panel for long stretches, a fallback checks the full frame every 10 seconds. It costs more, so it only runs when the crop is missing.

## Where it runs

We write and test the code here in Claude. It runs on your laptop or a small VPS, because it has to stay on for hours.

- **Here in Claude:** writing the code, tests and prompt, and testing detection on screenshots you upload. I can also look at your screenshots to set the crop box.
- **Not here:** this workspace has no internet access, so it can't reach YouTube, Telegram or the Claude API. It also doesn't keep running between messages. Scheduled tasks run at most hourly, which is too slow for trade alerts.
- **Your machine:** one Docker container that restarts itself if it crashes. You add three secrets: the Telegram bot token, your chat ID and an Anthropic API key.

## Tech stack and repo layout

One Python process with asyncio handles everything. No Celery or Redis is needed at this size.

| Part | Choice | Why |
| --- | --- | --- |
| Runtime | Python 3.12, asyncio | One process, stages linked by queues |
| Stream access | yt-dlp + ffmpeg | Live check and frames with no API quota |
| Image work | OpenCV, NumPy | Crop and frame diff |
| Vision model | Claude Haiku 5.5 via the Anthropic SDK | Fast, cheap, returns JSON |
| Alerts | Telegram Bot API via httpx | `sendPhoto` with a caption |
| Storage | SQLite | Event log, alert history, model cost |
| Deploy | Docker Compose | `restart: unless-stopped` |
| Audio (phase 2) | faster-whisper | Catches spoken entries |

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
  tests/fixtures/      # your calibration screenshots
  Dockerfile
  docker-compose.yml
```

## Milestones

M0 is the only blocker: once your screenshots arrive, I can build M1 to M3 here.

| # | Milestone | Done when | Who | Status |
| --- | --- | --- | --- | --- |
| M0 | Calibration inputs | 4 or 5 screenshots in hand: in a trade, tool drawn only, idle chart, any other layout he uses | You | Not started |
| M1 | Skeleton + Telegram | A test command puts a photo on your phone | I build; you add the bot token | Not started |
| M2 | Live check + frames | Logs "LIVE" and saves a frame every 2 seconds during a stream | I build; you run it | Not started |
| M3 | Detector | Fixture tests pass; replay of 2 past streams catches every trade with zero alerts on drawings | I build; you run the replay | Not started |
| M4 | Always on | Runs a full stream unattended in Docker, with a Telegram ping at stream start and end | You deploy | Not started |
| M5 | Extras (optional) | Exit alerts, audio check, daily summary | Both | Not started |

## Testing plan

Every detector change is checked against his recorded past streams before it runs live.

1. **Fixture tests (here).** Each screenshot you upload is labeled "trade" or "no trade", and pytest checks the gate and state logic against them.
2. **Replay (your machine).** Pick 2 or 3 of his past streams and note the times he entered trades. Run `replay.py` on them and compare its alerts to your notes.
3. **Pass bar:** every trade caught, zero alerts on drawings, and each alert within 15 seconds of the entry appearing.
4. **Shadow run.** Run it live for a few streams with alerts tagged `[test]`. You note misses and false alarms, and we tune the crop and prompt.

## Risks and limits

The biggest limit is delay: alerts tell you he's in a trade, but too late to copy fast entries.

- **Stream delay.** YouTube live runs roughly 5 to 30 seconds behind, plus about 15 seconds for the bot. That's fine for awareness and risky for copying scalps.
- **Off-screen trading.** If he places orders on a screen viewers don't see, the panel check is blind. Only the phase 2 audio check helps then.
- **Layout changes.** A new broker, theme or panel position breaks the crop. One fresh screenshot fixes it, and the full-frame fallback covers the gap.
- **yt-dlp breakage.** YouTube changes often break yt-dlp, so the container updates it weekly.
- **Model cost.** The model is called only when the panel changes, with a per-minute cap. Replay gives us the real cost per stream.
- **YouTube's terms.** They don't allow downloading streams, so keep this personal and don't share frames publicly.

## Open decisions

Each has a default, so building can start before you decide.

- [ ] Alert on pending (limit) orders, or only filled positions?

  Default: filled positions only.
- [ ] Send a second alert when the trade closes?

  Default: yes, as a short separate message.
- [ ] Run it on your laptop or a VPS?

  Default: laptop while testing, VPS once it's reliable.
- [ ] Claude or Gemini for the vision check?

  Default: Claude Haiku 5.5.
- [ ] What are his usual stream days and hours?

  Default: check for a live stream every 3 minutes, all day.
