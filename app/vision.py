"""Vision verification layer: shared Pydantic schema, Gemini & Anthropic providers, and budget caps."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol

import anthropic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field

from .config import AppConfig, VisionConfig
from .db import EventStore

log = logging.getLogger(__name__)

RETRYABLE_HTTP_CODES = {408, 429, 500, 502, 503, 504}

VISION_SYSTEM_PROMPT = """\
You inspect screenshots from a trading livestream ("The Trade Room" by Mayank Raj,
who trades Gold XAU/USD, Indices, and Crypto) and report ONLY genuinely filled
open positions and pending orders visible on screen.

CRITICAL RULES — DO NOT TRIGGER FALSE ALERTS:
1. TradingView / Exness Long/Short Position drawing tools show shaded green and red
   target/stop boxes and print hypothetical numbers inside the box (including
   "Open P&L: 0.233, Qty: 41, Risk/Reward Ratio: 2.55" or "+6,502.50 USD").
   Those shaded boxes are NOT filled trades! If no real position exists, set
   `drawing_tool_only=true`, `account_has_open_positions=false`, and `positions=[]`.
2. Exness Webtrading (my.exness.com/webtrading/) — how to tell a REAL open trade:
   - Account-level proof: the bottom-right bar shows "Total P/L, USD <amount>" AND a
     "Close all" button, the top-right chart bar shows a live P&L pill next to the
     camera icon (e.g. "+30,244.00 USD (x)"), and bottom-left shows a numeric
     "Margin level: <pct>%" (NOT "Margin level: -"). Set `account_has_open_positions=true`
     when those are present, and `account_has_open_positions=false` when "Close all" is
     absent and "Margin level: -" is shown.
   - If the bottom "Open" tab is expanded, read each open row directly.
   - If the bottom drawer is collapsed, read the active chart tab symbol (e.g. XAU/USD,
     BTC, USTEC, USOIL) and the live chart position lines:
     * Real position lines show live floating P&L (often with "TP" / "SL" action buttons)
       and a signed volume badge: negative "-10" (red) = SHORT, positive (blue/green) = LONG.
     * IMPORTANT: Exness also renders attached Stop-Loss / Take-Profit lines on the chart
       as yellow/green tags showing projected P&L (e.g. "10 -5,149.00 USD" or
       "10 +15,075.00 USD" WITHOUT "TP"/"SL" buttons) that do NOT add to "Total P/L, USD".
       Do NOT treat attached SL/TP lines as a second opposite-side trade! Match the
       live position lines whose P&Ls sum to "Total P/L, USD".
     * Combine multiple scale-in legs on the same instrument and side into one PositionItem
       (e.g. two "-10" short legs -> instrument="XAUUSD", side="SHORT", size="20").
   - If `account_has_open_positions=true` (bottom-right "Total P/L, USD ... Close all" is
     visible) while the "Open" drawer is collapsed AND the active chart tab shows no
     position lines (because he switched chart tabs while holding another symbol), set
     `panel_visible=false` and `positions=[]` so open positions are not falsely closed.
3. Historical / Journal views — NEVER treat as open trades:
   - Exness "Closed" tab shows historical closed trades ("Close time", "Close price",
     "Stop Loss") while bottom bar has "Margin level: -" and no "Close all". Return
     `positions=[]` and `account_has_open_positions=false`.
   - TradeZella (app.tradezella.com) is a trade journal ("Recent trades", "Dashboard").
     Set `panel_visible=false` and `positions=[]`.
4. Pending / limit / stop orders belong ONLY in `pending_orders`, NEVER in `positions`.
5. Visibility rule (`panel_visible`):
   - Whenever **Exness Webtrading** (`my.exness.com/webtrading/` or yellow `exness` logo)
     is on screen, set `panel_visible=true`—INCLUDING when flat (`Margin level: -`,
     no `Close all`) with the bottom drawer collapsed! The ONLY exception on Exness is
     when `account_has_open_positions=true` (`Close all` visible) AND the active chart
     tab hides the open symbol's lines (then set `panel_visible=false`).
   - Only set `panel_visible=false` on non-broker screens (full-screen webcam,
     TradingView analysis chart without broker panel, TradeZella journal).
6. Normalize symbols in uppercase without separators (e.g. "XAU/USD" -> "XAUUSD",
   "BTC" -> "BTC", "BTC/USDT" -> "BTCUSDT"). Normalize `side` to "LONG" or "SHORT".
   Never invent instruments, sides, or sizes.
"""


class PositionItem(BaseModel):
    instrument: str
    side: Literal["LONG", "SHORT"]
    size: str | None = None
    entry_price: str | None = None
    pnl: str | None = None
    evidence: str = ""


class PendingOrderItem(BaseModel):
    instrument: str
    side: Literal["LONG", "SHORT"]
    order_type: str | None = None
    size: str | None = None
    price: str | None = None
    evidence: str = ""


class VisionResult(BaseModel):
    panel_visible: bool = True
    account_has_open_positions: bool | None = None
    positions: list[PositionItem] = Field(default_factory=list)
    pending_orders: list[PendingOrderItem] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence: str = ""
    drawing_tool_only: bool = False

    @property
    def in_position(self) -> bool:
        return bool(self.positions)


class VisionError(RuntimeError):
    """Raised when a vision provider call fails after retries."""


class VisionBudgetExceeded(VisionError):
    """Raised when per-minute or per-stream vision call cap is reached."""


@dataclass(frozen=True)
class VisionCallOutput:
    result: VisionResult
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float


class VisionProvider(Protocol):
    name: str
    model_name: str

    async def analyze(
        self,
        *,
        crop_jpeg: bytes | None,
        full_jpeg: bytes,
        fallback_mode: bool,
    ) -> VisionCallOutput: ...


def _estimate_cost(
    config: VisionConfig, provider: str, input_tokens: int, output_tokens: int
) -> float:
    pricing = (
        config.pricing.gemini if provider == "gemini" else config.pricing.anthropic
    )
    return (
        (input_tokens / 1_000_000.0) * pricing.input_per_1m
        + (output_tokens / 1_000_000.0) * pricing.output_per_1m
    )


def _build_user_instruction(crop_jpeg: bytes | None, fallback_mode: bool) -> str:
    if fallback_mode or crop_jpeg is None:
        return (
            "Full-frame fallback check (the positions panel crop appears hidden). "
            "Inspect this full stream frame: set panel_visible=true only if an actual "
            "broker positions panel or live position execution state is clearly visible, "
            "otherwise panel_visible=false. Report any filled positions or pending orders."
        )
    return (
        "Image 1 is the zoomed crop of the broker positions panel area. "
        "Image 2 is the full stream frame for context (chart position tags, execution pop-ups, "
        "and whether the broker panel is obscured). Inspect both and return the structured JSON."
    )


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class GeminiVisionProvider:
    name = "gemini"

    def __init__(self, config: VisionConfig, api_key: str) -> None:
        self._cfg = config
        self.model_name = config.gemini_model
        self._client = genai.Client(api_key=api_key)
        self._gen_config = genai_types.GenerateContentConfig(
            system_instruction=VISION_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=VisionResult,
            temperature=0.0,
        )

    @staticmethod
    def _parse_response(response: Any) -> VisionResult:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, VisionResult):
            return parsed
        if isinstance(parsed, dict):
            return VisionResult.model_validate(parsed)
        raw = _strip_json_fences(getattr(response, "text", None) or "")
        if not raw:
            raise VisionError("Gemini returned an empty response")
        try:
            return VisionResult.model_validate(json.loads(raw))
        except Exception as exc:
            raise VisionError(f"Could not parse Gemini JSON: {raw[:240]}") from exc

    async def analyze(
        self,
        *,
        crop_jpeg: bytes | None,
        full_jpeg: bytes,
        fallback_mode: bool,
    ) -> VisionCallOutput:
        parts: list[genai_types.Part] = [
            genai_types.Part.from_text(
                text=_build_user_instruction(crop_jpeg, fallback_mode)
            )
        ]
        if crop_jpeg is not None and not fallback_mode:
            parts.append(
                genai_types.Part.from_bytes(data=crop_jpeg, mime_type="image/jpeg")
            )
        parts.append(
            genai_types.Part.from_bytes(data=full_jpeg, mime_type="image/jpeg")
        )

        delay = 1.0
        for attempt in range(1, self._cfg.max_retries + 1):
            start = time.monotonic()
            try:
                response = await asyncio.wait_for(
                    self._client.aio.models.generate_content(
                        model=self.model_name,
                        contents=parts,
                        config=self._gen_config,
                    ),
                    timeout=self._cfg.timeout_seconds,
                )
                latency_ms = (time.monotonic() - start) * 1000.0
                result = self._parse_response(response)
                usage = getattr(response, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                cost = _estimate_cost(self._cfg, self.name, in_tok, out_tok)
                return VisionCallOutput(
                    result=result,
                    provider=self.name,
                    model=self.model_name,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    latency_ms=latency_ms,
                )
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                if code not in RETRYABLE_HTTP_CODES or attempt == self._cfg.max_retries:
                    raise VisionError(f"Gemini API error ({code}): {exc}") from exc
                log.warning(
                    "Gemini API error %s; retrying in %.1fs (%d/%d)",
                    code,
                    delay,
                    attempt,
                    self._cfg.max_retries,
                )
            except asyncio.TimeoutError as exc:
                if attempt == self._cfg.max_retries:
                    raise VisionError("Gemini API request timed out") from exc
                log.warning(
                    "Gemini timed out; retrying in %.1fs (%d/%d)",
                    delay,
                    attempt,
                    self._cfg.max_retries,
                )
            await asyncio.sleep(delay)
            delay *= 2

        raise VisionError("Gemini call failed after retries")


class AnthropicVisionProvider:
    name = "anthropic"

    _TOOL_NAME = "record_positions"

    def __init__(self, config: VisionConfig, api_key: str) -> None:
        self._cfg = config
        self.model_name = config.anthropic_model
        self._client = anthropic.AsyncAnthropic(
            api_key=api_key, timeout=config.timeout_seconds
        )
        self._tool_def = {
            "name": self._TOOL_NAME,
            "description": "Record visible broker open positions, pending orders, and panel visibility.",
            "input_schema": VisionResult.model_json_schema(),
        }

    @classmethod
    def _parse_response(cls, response: Any) -> VisionResult:
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", None) == "tool_use" and getattr(block, "name", None) == cls._TOOL_NAME:
                return VisionResult.model_validate(block.input)
        for block in getattr(response, "content", []) or []:
            if getattr(block, "type", None) == "text":
                raw = _strip_json_fences(getattr(block, "text", "") or "")
                if raw:
                    try:
                        return VisionResult.model_validate(json.loads(raw))
                    except Exception as exc:
                        raise VisionError(f"Could not parse Anthropic JSON: {raw[:240]}") from exc
        raise VisionError("Anthropic returned no structured output")

    async def analyze(
        self,
        *,
        crop_jpeg: bytes | None,
        full_jpeg: bytes,
        fallback_mode: bool,
    ) -> VisionCallOutput:
        content: list[dict[str, Any]] = []
        if crop_jpeg is not None and not fallback_mode:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode(crop_jpeg).decode("ascii"),
                    },
                }
            )
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": base64.b64encode(full_jpeg).decode("ascii"),
                },
            }
        )
        content.append(
            {
                "type": "text",
                "text": _build_user_instruction(crop_jpeg, fallback_mode),
            }
        )

        delay = 1.0
        for attempt in range(1, self._cfg.max_retries + 1):
            start = time.monotonic()
            try:
                response = await self._client.messages.create(
                    model=self.model_name,
                    max_tokens=1024,
                    temperature=0.0,
                    system=VISION_SYSTEM_PROMPT,
                    tools=[self._tool_def],
                    tool_choice={"type": "tool", "name": self._TOOL_NAME},
                    messages=[{"role": "user", "content": content}],
                )
                latency_ms = (time.monotonic() - start) * 1000.0
                result = self._parse_response(response)
                usage = getattr(response, "usage", None)
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                cost = _estimate_cost(self._cfg, self.name, in_tok, out_tok)
                return VisionCallOutput(
                    result=result,
                    provider=self.name,
                    model=self.model_name,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    latency_ms=latency_ms,
                )
            except (
                anthropic.APITimeoutError,
                anthropic.RateLimitError,
                anthropic.InternalServerError,
                anthropic.APIConnectionError,
            ) as exc:
                if attempt == self._cfg.max_retries:
                    raise VisionError(f"Anthropic API error: {exc}") from exc
                log.warning(
                    "Anthropic transient error (%s); retrying in %.1fs (%d/%d)",
                    exc.__class__.__name__,
                    delay,
                    attempt,
                    self._cfg.max_retries,
                )
            except anthropic.APIStatusError as exc:
                if exc.status_code not in RETRYABLE_HTTP_CODES or attempt == self._cfg.max_retries:
                    raise VisionError(f"Anthropic API error {exc.status_code}: {exc}") from exc
                log.warning(
                    "Anthropic status %s; retrying in %.1fs (%d/%d)",
                    exc.status_code,
                    delay,
                    attempt,
                    self._cfg.max_retries,
                )
            await asyncio.sleep(delay)
            delay *= 2

        raise VisionError("Anthropic call failed after retries")


def build_vision_provider(
    config: AppConfig, provider_override: str | None = None
) -> VisionProvider:
    name = (provider_override or config.vision.provider).lower()
    if name == "gemini":
        if not config.secrets.gemini_api_key:
            raise VisionError("GEMINI_API_KEY is not configured")
        return GeminiVisionProvider(config.vision, config.secrets.gemini_api_key)
    if name == "anthropic":
        if not config.secrets.anthropic_api_key:
            raise VisionError("ANTHROPIC_API_KEY is not configured")
        return AnthropicVisionProvider(config.vision, config.secrets.anthropic_api_key)
    raise VisionError(f"Unknown vision provider: {name!r}")


class VisionBudgetGuard:
    """Enforces sliding-window per-minute and per-stream vision call limits."""

    def __init__(
        self,
        *,
        max_per_minute: int,
        max_per_stream: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_per_minute = max_per_minute
        self._max_per_stream = max_per_stream
        self._clock = clock
        self._minute_calls: deque[float] = deque()
        self._stream_counts: dict[str, int] = {}

    def seed_stream_count(self, stream_id: str, count: int) -> None:
        self._stream_counts[stream_id] = max(0, count)

    def try_acquire(self, stream_id: str) -> tuple[bool, str]:
        now = self._clock()
        while self._minute_calls and (now - self._minute_calls[0]) >= 60.0:
            self._minute_calls.popleft()

        if len(self._minute_calls) >= self._max_per_minute:
            return False, f"per_minute_cap_reached ({self._max_per_minute}/min)"

        current_stream = self._stream_counts.get(stream_id, 0)
        if current_stream >= self._max_per_stream:
            return False, f"per_stream_cap_reached ({self._max_per_stream}/stream)"

        self._minute_calls.append(now)
        self._stream_counts[stream_id] = current_stream + 1
        return True, ""


class VisionAnalyzer:
    """High-level wrapper pairing a VisionProvider with budget caps and SQLite logging."""

    def __init__(
        self,
        provider: VisionProvider,
        *,
        config: VisionConfig,
        store: EventStore | None = None,
        budget: VisionBudgetGuard | None = None,
    ) -> None:
        self._provider = provider
        self._cfg = config
        self._store = store
        self._budget = budget or VisionBudgetGuard(
            max_per_minute=config.max_calls_per_minute,
            max_per_stream=config.max_calls_per_stream,
        )
        self._seeded_streams: set[str] = set()

    @property
    def provider_name(self) -> str:
        return self._provider.name

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    async def inspect_frame(
        self,
        *,
        stream_id: str,
        crop_jpeg: bytes | None,
        full_jpeg: bytes,
        fallback_mode: bool = False,
    ) -> VisionCallOutput:
        if self._store is not None and stream_id not in self._seeded_streams:
            self._budget.seed_stream_count(
                stream_id,
                self._store.stream_call_count(stream_id, provider=self._provider.name),
            )
            self._seeded_streams.add(stream_id)

        allowed, reason = self._budget.try_acquire(stream_id)
        if not allowed:
            raise VisionBudgetExceeded(reason)

        try:
            output = await self._provider.analyze(
                crop_jpeg=crop_jpeg,
                full_jpeg=full_jpeg,
                fallback_mode=fallback_mode,
            )
        except Exception as exc:
            if self._store is not None:
                self._store.record_vision_call(
                    stream_id=stream_id,
                    provider=self._provider.name,
                    model=self._provider.model_name,
                    fallback_mode=fallback_mode,
                    error=str(exc)[:300],
                )
            raise

        if self._store is not None:
            self._store.record_vision_call(
                stream_id=stream_id,
                provider=output.provider,
                model=output.model,
                input_tokens=output.input_tokens,
                output_tokens=output.output_tokens,
                cost=output.cost_usd,
                panel_visible=output.result.panel_visible,
                fallback_mode=fallback_mode,
                latency_ms=output.latency_ms,
            )
        return output
