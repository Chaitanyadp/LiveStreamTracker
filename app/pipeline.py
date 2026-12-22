"""Shared frame processing pipeline used by both live runner and replay."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .config import AppConfig
from .db import EventStore
from .double_check import CheckVerdict, DoubleChecker
from .frames import save_frame_jpeg
from .gate import FrameGate, GateDecision, encode_jpeg_bytes
from .notify import AlertDispatcher, format_trade_alert
from .state import TradeSignal, TradeStateMachine, _sizes_equal
from .vision import (
    VisionAnalyzer,
    VisionBudgetExceeded,
    VisionCallOutput,
    VisionError,
)

log = logging.getLogger(__name__)


@dataclass
class FrameOutcome:
    timestamp_sec: float
    decision: GateDecision
    vision_output: VisionCallOutput | None = None
    signals: list[TradeSignal] = field(default_factory=list)
    error: str | None = None


class StreamProcessor:
    """Wires Gate -> Vision -> State -> SQLite -> Notifier for one stream session."""

    def __init__(
        self,
        *,
        stream_id: str,
        stream_title: str,
        config: AppConfig,
        gate: FrameGate,
        analyzer: VisionAnalyzer,
        state: TradeStateMachine,
        store: EventStore,
        notifier: AlertDispatcher | None = None,
        save_alert_frames: bool = True,
        double_checker: DoubleChecker | None = None,
    ) -> None:
        self.stream_id = stream_id
        self.stream_title = stream_title
        self.config = config
        self.gate = gate
        self.analyzer = analyzer
        self.state = state
        self.store = store
        self.notifier = notifier
        self.save_alert_frames = save_alert_frames
        self.double_checker = double_checker
        self.last_vision_panel_visible: bool | None = None

    def _save_event_frame(
        self, frame_bgr: np.ndarray, timestamp_sec: float, signal: TradeSignal
    ) -> str:
        safe_inst = signal.instrument or "UNKNOWN"
        filename = (
            f"{self.stream_id}_{int(round(timestamp_sec)):06d}_"
            f"{signal.kind.lower()}_{safe_inst}.jpg"
        )
        target = self.config.frames_path / "alerts" / filename
        save_frame_jpeg(frame_bgr, target, quality=90)
        try:
            return str(target.relative_to(self.config.project_root))
        except ValueError:
            return str(target)

    async def _double_check(
        self, frame_bgr: np.ndarray, signals: list[TradeSignal]
    ) -> tuple[list[TradeSignal], list[CheckVerdict | None]]:
        """Get Claude's verdicts, then drop rejected alerts and correct misread sizes."""
        if self.double_checker is None or not signals:
            return signals, [None] * len(signals)

        verdicts = await self.double_checker.check(
            stream_id=self.stream_id,
            frame_jpeg=encode_jpeg_bytes(frame_bgr, quality=90),
            signals=signals,
        )
        checked: list[TradeSignal] = []
        final_verdicts: list[CheckVerdict | None] = []
        for sig, verdict in zip(signals, verdicts):
            if verdict is not None and verdict.outcome == "rejected":
                self.state.undo(sig)
                sig = replace(sig, should_alert=False)
                log.info("Alert dropped: %s %s (%s)", sig.kind, sig.instrument, verdict.note)
            elif verdict is not None and verdict.size and not _sizes_equal(sig.size, verdict.size):
                if sig.size:
                    note = f"{verdict.note}, size corrected from {sig.size}"
                    verdict = replace(verdict, note=note)
                sig = replace(sig, size=verdict.size)
                self.state.correct_size(sig.instrument, verdict.size)
            checked.append(sig)
            final_verdicts.append(verdict)
        return checked, final_verdicts

    async def process_frame(
        self, frame_bgr: np.ndarray, timestamp_sec: float
    ) -> FrameOutcome:
        decision = self.gate.evaluate(
            frame_bgr,
            timestamp_sec,
            in_trade=self.state.has_open_trades,
            confirming_transition=self.state.has_pending_transitions,
            last_vision_panel_visible=self.last_vision_panel_visible,
        )

        if decision.panel_visible is False and not decision.should_call_vision:
            self.state.mark_hidden()
            return FrameOutcome(timestamp_sec=timestamp_sec, decision=decision)

        if not decision.should_call_vision:
            return FrameOutcome(timestamp_sec=timestamp_sec, decision=decision)

        assert decision.full_jpeg is not None
        try:
            output = await self.analyzer.inspect_frame(
                stream_id=self.stream_id,
                crop_jpeg=decision.crop_jpeg,
                full_jpeg=decision.full_jpeg,
                fallback_mode=decision.fallback_mode,
            )
        except VisionBudgetExceeded as exc:
            log.warning("Vision budget cap hit (%s): %s", self.stream_id, exc)
            return FrameOutcome(
                timestamp_sec=timestamp_sec, decision=decision, error=str(exc)
            )
        except VisionError as exc:
            log.error("Vision check failed: %s", exc)
            return FrameOutcome(
                timestamp_sec=timestamp_sec, decision=decision, error=str(exc)
            )

        self.last_vision_panel_visible = output.result.panel_visible
        effective_result = output.result
        if (
            decision.panel_visible is True
            and not effective_result.panel_visible
            and effective_result.account_has_open_positions is False
        ):
            # Calibrated broker anchor confirmed screen is visible and model confirmed account is flat.
            effective_result = effective_result.model_copy(update={"panel_visible": True})

        signals = self.state.process(
            effective_result, fallback_mode=decision.fallback_mode
        )

        signals, verdicts = await self._double_check(frame_bgr, signals)

        for sig, verdict in zip(signals, verdicts):
            rejected = verdict is not None and verdict.outcome == "rejected"
            frame_rel_path: str | None = None
            if self.save_alert_frames and (sig.should_alert or sig.kind in ("ENTRY", "EXIT", "FLIP", "PENDING_ORDER", "SIZE_CHANGE")):
                frame_rel_path = self._save_event_frame(frame_bgr, timestamp_sec, sig)

            self.store.record_event(
                stream_id=self.stream_id,
                kind=f"REJECTED_{sig.kind}" if rejected else sig.kind,
                instrument=sig.instrument,
                side=sig.side,
                size=sig.size,
                confidence=sig.confidence,
                frame_path=frame_rel_path,
                provider=output.provider,
                cost=output.cost_usd,
                details={
                    "evidence": sig.evidence,
                    "prev_side": sig.prev_side,
                    "prev_size": sig.prev_size,
                    "order_type": sig.order_type,
                    "price": sig.price,
                    "drawing_tool_only": output.result.drawing_tool_only,
                    "fallback_mode": decision.fallback_mode,
                    "timestamp_sec": round(timestamp_sec, 2),
                    "double_check": (
                        {"outcome": verdict.outcome, "note": verdict.note} if verdict else None
                    ),
                },
            )

            if sig.should_alert and self.notifier is not None:
                alert_msg = format_trade_alert(
                    sig,
                    stream_title=self.stream_title,
                    shadow_tag=self.config.alerts.shadow_tag,
                    image=encode_jpeg_bytes(frame_bgr, quality=90),
                    verdict=verdict,
                )
                await self.notifier.send(alert_msg)

        return FrameOutcome(
            timestamp_sec=timestamp_sec,
            decision=decision,
            vision_output=output,
            signals=signals,
        )
