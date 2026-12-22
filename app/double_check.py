"""Second opinion from Claude before a trade alert is sent.

Runs Claude Code's scripted mode (`claude -p`), which uses a Claude plan login instead of a
paid API key. If Claude is unavailable the alert still goes out, marked as not double-checked.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

from .config import AppConfig, DoubleCheckConfig
from .db import EventStore
from .state import TradeSignal, normalize_instrument
from .vision import (
    VISION_SYSTEM_PROMPT,
    VisionAnalyzer,
    VisionBudgetExceeded,
    VisionBudgetGuard,
    VisionCallOutput,
    VisionError,
    VisionResult,
    _build_user_instruction,
)

log = logging.getLogger(__name__)

CHECKED_KINDS = ("ENTRY", "FLIP", "EXIT")
MAX_CHECKS_PER_MINUTE = 6
DEFAULT_PAUSE_SECONDS = 3600.0

# Only these variables reach the Claude process. ANTHROPIC_API_KEY is left out on purpose:
# `claude -p` prefers it over the plan login, which would bill the API.
_PASSED_ENV = (
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TMPDIR",
    "HTTPS_PROXY",
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
    "CLAUDE_CONFIG_DIR",
    "CLAUDE_CODE_OAUTH_TOKEN",
)

Outcome = Literal["confirmed", "rejected", "unclear", "unavailable"]


@dataclass(frozen=True)
class CheckVerdict:
    outcome: Outcome
    note: str
    size: str | None = None


class ClaudePlanProvider:
    """Reads one frame through `claude -p` using the Claude plan login."""

    name = "claude-plan"

    def __init__(
        self, config: DoubleCheckConfig, *, clock: Callable[[], float] = time.time
    ) -> None:
        self._cfg = config
        self._clock = clock
        self.model_name = config.model
        self.paused_until = 0.0
        self._schema = json.dumps(VisionResult.model_json_schema())

    @property
    def is_paused(self) -> bool:
        return self._clock() < self.paused_until

    def _command(self) -> list[str]:
        return [
            self._cfg.claude_bin,
            "-p",
            "--model",
            self._cfg.model,
            "--effort",
            self._cfg.effort,
            "--system-prompt",
            VISION_SYSTEM_PROMPT,
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--no-session-persistence",
            "--json-schema",
            self._schema,
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
        ]

    @staticmethod
    def _environment() -> dict[str, str]:
        env = {key: os.environ[key] for key in _PASSED_ENV if os.environ.get(key)}
        env["DISABLE_AUTOUPDATER"] = "1"
        return env

    def _note_rate_limit(self, info: dict[str, Any]) -> None:
        """Pause once the plan is close to its limit, so checks never run into extra usage."""
        if info.get("status") == "allowed" and not info.get("isUsingOverage"):
            return
        now = self._clock()
        resets_at = float(info.get("resetsAt") or 0.0)
        self.paused_until = resets_at if resets_at > now else now + DEFAULT_PAUSE_SECONDS
        log.warning(
            "Claude plan is near or over its %s limit; pausing double-checks for %.0f min",
            info.get("rateLimitType") or "usage",
            (self.paused_until - now) / 60.0,
        )

    def _parse_output(self, stdout: str) -> tuple[VisionResult, dict[str, Any]]:
        final: dict[str, Any] | None = None
        for line in stdout.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "rate_limit_event":
                self._note_rate_limit(event.get("rate_limit_info") or {})
            elif event.get("type") == "result":
                final = event

        if final is None:
            raise VisionError("Claude returned no result")
        if final.get("is_error"):
            raise VisionError(f"Claude error: {str(final.get('result'))[:200]}")
        try:
            result = VisionResult.model_validate(final.get("structured_output"))
        except ValueError as exc:
            raise VisionError("Claude returned an unreadable answer") from exc
        return result, final.get("usage") or {}

    async def analyze(
        self, *, crop_jpeg: bytes | None, full_jpeg: bytes, fallback_mode: bool
    ) -> VisionCallOutput:
        message = {
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": base64.b64encode(full_jpeg).decode("ascii"),
                        },
                    },
                    {"type": "text", "text": _build_user_instruction(None, True)},
                ],
            },
        }
        start = time.monotonic()
        try:
            proc = await asyncio.create_subprocess_exec(
                *self._command(),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._environment(),
                cwd=tempfile.gettempdir(),
            )
        except OSError as exc:
            raise VisionError(f"Claude Code could not start: {exc}") from exc

        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate((json.dumps(message) + "\n").encode("utf-8")),
                timeout=self._cfg.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise VisionError("Claude timed out") from exc
        finally:
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()

        if stderr.strip():
            log.debug("claude stderr: %s", stderr.decode("utf-8", "replace")[-300:])
        result, usage = self._parse_output(stdout.decode("utf-8", "replace"))
        input_tokens = sum(
            int(usage.get(key) or 0)
            for key in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        )
        return VisionCallOutput(
            result=result,
            provider=self.name,
            model=self.model_name,
            input_tokens=input_tokens,
            output_tokens=int(usage.get("output_tokens") or 0),
            cost_usd=0.0,  # covered by the plan
            latency_ms=(time.monotonic() - start) * 1000.0,
        )


def judge(
    signal: TradeSignal, result: VisionResult, aliases: dict[str, str] | None = None
) -> CheckVerdict:
    """Compare one signal with Claude's own reading of the same frame."""
    seen = {}
    for pos in result.positions:
        seen.setdefault(normalize_instrument(pos.instrument, aliases), pos)
    match = seen.get(signal.instrument)
    is_flat = (
        result.panel_visible
        and result.account_has_open_positions is False
        and not result.positions
    )
    others = ", ".join(f"{pos.side} {inst}" for inst, pos in seen.items())

    if signal.kind == "EXIT":
        if match is not None:
            return CheckVerdict("rejected", f"Claude still sees {match.side} {signal.instrument} open")
        if is_flat:
            return CheckVerdict("confirmed", "confirmed by Claude")
        # Another symbol on screen doesn't prove this one closed: Exness only draws
        # position lines for the chart tab that is open.
        return CheckVerdict(
            "unclear",
            f"Claude sees only {others}" if others else "Claude couldn't tell if it closed",
        )

    if match is not None and match.side == signal.side:
        return CheckVerdict("confirmed", "confirmed by Claude", size=match.size)
    if match is not None:
        return CheckVerdict("unclear", f"Claude reads {match.side}, not {signal.side}")
    if is_flat:
        return CheckVerdict("rejected", "Claude sees no open trade")
    return CheckVerdict(
        "unclear",
        f"Claude sees {others} instead" if others else "Claude couldn't see this position",
    )


class DoubleChecker:
    """Asks Claude about a frame once and judges every signal from it."""

    def __init__(
        self,
        provider: ClaudePlanProvider,
        *,
        config: AppConfig,
        store: EventStore | None = None,
    ) -> None:
        self._provider = provider
        self._aliases = config.state.instrument_aliases
        self._analyzer = VisionAnalyzer(
            provider,
            config=config.vision,
            store=store,
            budget=VisionBudgetGuard(
                max_per_minute=MAX_CHECKS_PER_MINUTE,
                max_per_stream=config.vision.double_check.max_checks_per_stream,
            ),
        )

    async def check(
        self, *, stream_id: str, frame_jpeg: bytes, signals: list[TradeSignal]
    ) -> list[CheckVerdict | None]:
        """Return one verdict per signal (None for kinds that are not checked)."""
        wanted = [sig.should_alert and sig.kind in CHECKED_KINDS for sig in signals]
        if not any(wanted):
            return [None] * len(signals)

        unavailable: CheckVerdict | None = None
        output: VisionCallOutput | None = None
        if self._provider.is_paused:
            unavailable = CheckVerdict("unavailable", "Claude plan limit reached")
        else:
            try:
                output = await self._analyzer.inspect_frame(
                    stream_id=stream_id,
                    crop_jpeg=None,
                    full_jpeg=frame_jpeg,
                    fallback_mode=True,
                )
            except VisionBudgetExceeded:
                unavailable = CheckVerdict("unavailable", "check limit for this stream reached")
            except VisionError as exc:
                log.warning("Double-check failed: %s", exc)
                unavailable = CheckVerdict("unavailable", "Claude was unavailable")

        verdicts: list[CheckVerdict | None] = []
        for sig, want in zip(signals, wanted):
            if not want:
                verdicts.append(None)
            elif output is None:
                verdicts.append(unavailable)
            else:
                verdicts.append(judge(sig, output.result, self._aliases))
        return verdicts


def build_double_checker(
    config: AppConfig, store: EventStore | None = None
) -> DoubleChecker | None:
    settings = config.vision.double_check
    if not settings.enabled:
        return None
    if shutil.which(settings.claude_bin) is None:
        log.warning(
            "Double-check is on but %r was not found; alerts will be marked as not double-checked",
            settings.claude_bin,
        )
    return DoubleChecker(ClaudePlanProvider(settings), config=config, store=store)
