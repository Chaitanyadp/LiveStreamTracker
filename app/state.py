"""Per-instrument debounced trade state machine."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Literal

from .config import StateConfig
from .vision import PendingOrderItem, PositionItem, VisionResult

SignalKind = Literal["ENTRY", "EXIT", "FLIP", "SIZE_CHANGE", "PENDING_ORDER"]
VisibilityState = Literal["unknown", "flat", "in_trade"]


def normalize_instrument(
    raw: str, aliases: dict[str, str] | None = None
) -> str:
    """Normalize symbol names (e.g. 'BTC/USDT' -> 'BTCUSDT', 'GOLD' -> 'XAUUSD')."""
    cleaned = re.sub(r"[^A-Z0-9]", "", raw.strip().upper())
    if aliases:
        upper_aliases = {
            re.sub(r"[^A-Z0-9]", "", k.upper()): re.sub(r"[^A-Z0-9]", "", v.upper())
            for k, v in aliases.items()
        }
        cleaned = upper_aliases.get(cleaned, cleaned)
    return cleaned


def _sizes_equal(left: str | None, right: str | None) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    l_clean = left.strip().lower()
    r_clean = right.strip().lower()
    if l_clean == r_clean:
        return True
    # Compare leading numeric quantities when both parse cleanly (e.g. "0.50" == "0.5")
    l_num_m = re.match(r"^[+-]?\d+(?:\.\d+)?", l_clean)
    r_num_m = re.match(r"^[+-]?\d+(?:\.\d+)?", r_clean)
    if l_num_m and r_num_m:
        try:
            return Decimal(l_num_m.group(0)) == Decimal(r_num_m.group(0))
        except InvalidOperation:
            pass
    return False


@dataclass
class PendingEntry:
    side: Literal["LONG", "SHORT"]
    size: str | None
    count: int = 1


@dataclass
class PendingFlip:
    side: Literal["LONG", "SHORT"]
    size: str | None
    count: int = 1


@dataclass
class ActivePosition:
    instrument: str
    side: Literal["LONG", "SHORT"]
    size: str | None = None
    miss_count: int = 0


@dataclass(frozen=True)
class TradeSignal:
    kind: SignalKind
    instrument: str
    side: str
    size: str | None
    confidence: float
    should_alert: bool
    evidence: str = ""
    prev_side: str | None = None
    prev_size: str | None = None
    order_type: str | None = None
    price: str | None = None


class TradeStateMachine:
    """Tracks filled positions per instrument with confirmation & hidden-frame protection."""

    def __init__(self, config: StateConfig) -> None:
        self._cfg = config
        self.visibility_state: VisibilityState = "unknown"
        self.active_positions: dict[str, ActivePosition] = {}
        self._pending_entries: dict[str, PendingEntry] = {}
        self._pending_flips: dict[str, PendingFlip] = {}
        self._seen_pending_orders: set[tuple[str, str, str]] = set()

    def reset(self) -> None:
        self.visibility_state = "unknown"
        self.active_positions.clear()
        self._pending_entries.clear()
        self._pending_flips.clear()
        self._seen_pending_orders.clear()

    @property
    def has_open_trades(self) -> bool:
        return bool(self.active_positions)

    @property
    def has_pending_transitions(self) -> bool:
        """True while confirming a partial ENTRY, FLIP, or EXIT streak."""
        return bool(
            self._pending_entries
            or self._pending_flips
            or any(pos.miss_count > 0 for pos in self.active_positions.values())
        )

    def undo(self, signal: TradeSignal) -> None:
        """Reverse an ENTRY, FLIP or EXIT that the double-check rejected."""
        if signal.kind == "ENTRY":
            self.active_positions.pop(signal.instrument, None)
        elif signal.kind == "EXIT":
            self.active_positions[signal.instrument] = ActivePosition(
                instrument=signal.instrument, side=signal.side, size=signal.size
            )
        elif signal.kind == "FLIP" and signal.prev_side:
            # The earlier size isn't kept on a flip; the next reading fills it in.
            self.active_positions[signal.instrument] = ActivePosition(
                instrument=signal.instrument, side=signal.prev_side
            )
        self.visibility_state = "in_trade" if self.active_positions else "flat"

    def correct_size(self, instrument: str, size: str) -> None:
        active = self.active_positions.get(instrument)
        if active is not None:
            active.size = size

    def mark_hidden(self) -> list[TradeSignal]:
        """Called when the cheap gate determines the panel is hidden without vision."""
        self.visibility_state = "unknown"
        return []

    def _record_pending_orders(
        self, orders: list[PendingOrderItem], confidence: float
    ) -> list[TradeSignal]:
        signals: list[TradeSignal] = []
        current_keys: set[tuple[str, str, str]] = set()
        for order in orders:
            inst = normalize_instrument(order.instrument, self._cfg.instrument_aliases)
            if not inst:
                continue
            key = (inst, order.side, (order.price or "").strip())
            current_keys.add(key)
            if key not in self._seen_pending_orders:
                signals.append(
                    TradeSignal(
                        kind="PENDING_ORDER",
                        instrument=inst,
                        side=order.side,
                        size=order.size,
                        confidence=confidence,
                        should_alert=self._cfg.alert_on_pending_orders,
                        evidence=order.evidence,
                        order_type=order.order_type,
                        price=order.price,
                    )
                )
        self._seen_pending_orders = current_keys
        return signals

    def _dedupe_positions(
        self, positions: list[PositionItem]
    ) -> dict[str, PositionItem]:
        by_inst: dict[str, PositionItem] = {}
        for pos in positions:
            inst = normalize_instrument(pos.instrument, self._cfg.instrument_aliases)
            if inst and inst not in by_inst:
                by_inst[inst] = pos
        return by_inst

    def _process_observed_position(
        self,
        inst: str,
        pos: PositionItem,
        confidence: float,
    ) -> list[TradeSignal]:
        signals: list[TradeSignal] = []
        active = self.active_positions.get(inst)

        if active is None:
            pending = self._pending_entries.get(inst)
            if pending is not None and pending.side == pos.side:
                pending.count += 1
                pending.size = pos.size or pending.size
            else:
                pending = PendingEntry(side=pos.side, size=pos.size, count=1)
                self._pending_entries[inst] = pending

            if pending.count >= self._cfg.entry_confirmations:
                self._pending_entries.pop(inst, None)
                self.active_positions[inst] = ActivePosition(
                    instrument=inst, side=pos.side, size=pos.size, miss_count=0
                )
                signals.append(
                    TradeSignal(
                        kind="ENTRY",
                        instrument=inst,
                        side=pos.side,
                        size=pos.size,
                        confidence=confidence,
                        should_alert=True,
                        evidence=pos.evidence,
                    )
                )
            return signals

        # Instrument is already active
        active.miss_count = 0
        if pos.side != active.side:
            flip = self._pending_flips.get(inst)
            if flip is not None and flip.side == pos.side:
                flip.count += 1
                flip.size = pos.size or flip.size
            else:
                flip = PendingFlip(side=pos.side, size=pos.size, count=1)
                self._pending_flips[inst] = flip

            if flip.count >= self._cfg.entry_confirmations:
                self._pending_flips.pop(inst, None)
                prev_side = active.side
                active.side = pos.side
                active.size = pos.size
                signals.append(
                    TradeSignal(
                        kind="FLIP",
                        instrument=inst,
                        side=pos.side,
                        size=pos.size,
                        confidence=confidence,
                        should_alert=True,
                        evidence=pos.evidence,
                        prev_side=prev_side,
                    )
                )
            return signals

        # Same instrument, same side: reset any stale flip streak and check size
        self._pending_flips.pop(inst, None)
        if pos.size is not None and not _sizes_equal(active.size, pos.size):
            if active.size is None:
                active.size = pos.size
            else:
                prev_size = active.size
                active.size = pos.size
                signals.append(
                    TradeSignal(
                        kind="SIZE_CHANGE",
                        instrument=inst,
                        side=active.side,
                        size=pos.size,
                        confidence=confidence,
                        should_alert=self._cfg.alert_on_size_change,
                        evidence=pos.evidence,
                        prev_size=prev_size,
                    )
                )
        return signals

    def process(
        self, result: VisionResult, *, fallback_mode: bool = False
    ) -> list[TradeSignal]:
        """Advance state from one VisionResult and return emitted signals."""
        signals: list[TradeSignal] = []

        if not result.panel_visible or (
            result.account_has_open_positions is True and not result.positions
        ):
            # Never increment exit miss counts or fire EXIT on hidden frames or when
            # broker summary confirms positions remain open on another chart tab.
            self.visibility_state = "unknown"
            if (
                not result.panel_visible
                and fallback_mode
                and self._cfg.fallback_can_confirm_entry
                and result.positions
            ):
                observed = self._dedupe_positions(result.positions)
                for inst, pos in observed.items():
                    signals.extend(
                        self._process_observed_position(inst, pos, result.confidence)
                    )
            if result.pending_orders:
                signals.extend(
                    self._record_pending_orders(result.pending_orders, result.confidence)
                )
            return signals

        observed = self._dedupe_positions(result.positions)

        for inst, pos in observed.items():
            signals.extend(
                self._process_observed_position(inst, pos, result.confidence)
            )

        # Reset entry streaks for instruments not seen in this visible frame
        for inst in list(self._pending_entries):
            if inst not in observed:
                self._pending_entries.pop(inst, None)

        # Advance exit counters for active instruments missing from this visible frame
        for inst in list(self.active_positions):
            if inst in observed:
                continue
            self._pending_flips.pop(inst, None)
            active = self.active_positions[inst]
            active.miss_count += 1
            if active.miss_count >= self._cfg.exit_confirmations:
                self.active_positions.pop(inst, None)
                signals.append(
                    TradeSignal(
                        kind="EXIT",
                        instrument=inst,
                        side=active.side,
                        size=active.size,
                        confidence=result.confidence,
                        should_alert=self._cfg.alert_on_exit,
                        evidence=result.evidence,
                    )
                )

        self.visibility_state = "in_trade" if self.active_positions else "flat"
        signals.extend(
            self._record_pending_orders(result.pending_orders, result.confidence)
        )
        return signals
