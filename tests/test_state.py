"""Tests for per-instrument debounced TradeStateMachine."""

from __future__ import annotations

from app.config import StateConfig
from app.state import TradeStateMachine
from app.vision import PendingOrderItem, PositionItem, VisionResult


def _pos(inst: str, side: str, size: str = "0.5") -> PositionItem:
    return PositionItem(instrument=inst, side=side, size=size, evidence=f"{inst} {side}")


def test_entry_debounce_and_exit_debounce_per_instrument() -> None:
    sm = TradeStateMachine(StateConfig(entry_confirmations=2, exit_confirmations=3))

    # 1st positive check -> not confirmed yet
    sigs1 = sm.process(VisionResult(panel_visible=True, positions=[_pos("BTC/USDT", "LONG")]))
    assert sigs1 == []
    assert sm.visibility_state == "flat"

    # 2nd consecutive positive -> ENTRY alert
    sigs2 = sm.process(VisionResult(panel_visible=True, positions=[_pos("BTCUSDT", "LONG")]))
    assert len(sigs2) == 1
    assert sigs2[0].kind == "ENTRY"
    assert sigs2[0].instrument == "BTCUSDT"
    assert sigs2[0].should_alert is True
    assert sm.visibility_state == "in_trade"

    # Open a second simultaneous instrument ("GOLD" -> normalized to "XAUUSD")
    assert len(sm.process(VisionResult(panel_visible=True, positions=[_pos("BTCUSDT", "LONG"), _pos("GOLD", "SHORT", "1.0")]))) == 0
    sigs_second = sm.process(VisionResult(panel_visible=True, positions=[_pos("BTCUSDT", "LONG"), _pos("XAUUSD", "SHORT", "1.0")]))
    assert [s.kind for s in sigs_second] == ["ENTRY"]
    assert sigs_second[0].instrument == "XAUUSD"
    assert sigs_second[0].side == "SHORT"

    # BTCUSDT disappears for 2 frames while XAUUSD remains -> no EXIT yet
    assert sm.process(VisionResult(panel_visible=True, positions=[_pos("XAUUSD", "SHORT", "1.0")])) == []
    assert sm.process(VisionResult(panel_visible=True, positions=[_pos("XAUUSD", "SHORT", "1.0")])) == []
    # 3rd miss -> BTCUSDT EXIT, XAUUSD still open
    sigs_exit = sm.process(VisionResult(panel_visible=True, positions=[_pos("XAUUSD", "SHORT", "1.0")]))
    assert len(sigs_exit) == 1
    assert sigs_exit[0].kind == "EXIT"
    assert sigs_exit[0].instrument == "BTCUSDT"
    assert sigs_exit[0].should_alert is True
    assert "XAUUSD" in sm.active_positions


def test_hidden_panel_never_fires_exit_or_increments_miss_count() -> None:
    sm = TradeStateMachine(StateConfig(entry_confirmations=2, exit_confirmations=3))
    sm.process(VisionResult(panel_visible=True, positions=[_pos("BTCUSDT", "LONG")]))
    sm.process(VisionResult(panel_visible=True, positions=[_pos("BTCUSDT", "LONG")]))
    assert "BTCUSDT" in sm.active_positions

    # 2 visible misses
    sm.process(VisionResult(panel_visible=True, positions=[]))
    sm.process(VisionResult(panel_visible=True, positions=[]))
    assert sm.active_positions["BTCUSDT"].miss_count == 2

    # Hidden frames (both via mark_hidden and VisionResult(panel_visible=False))
    for _ in range(5):
        assert sm.mark_hidden() == []
        assert sm.visibility_state == "unknown"
        assert sm.process(VisionResult(panel_visible=False, positions=[])) == []
        assert sm.visibility_state == "unknown"

    # Miss count stayed at 2; position is still open
    assert "BTCUSDT" in sm.active_positions
    assert sm.active_positions["BTCUSDT"].miss_count == 2

    # Position reappears on visible panel -> miss count resets to 0
    sm.process(VisionResult(panel_visible=True, positions=[_pos("BTCUSDT", "LONG")]))
    assert sm.active_positions["BTCUSDT"].miss_count == 0
    assert sm.visibility_state == "in_trade"


def test_account_has_open_positions_protects_against_tab_switch_exit() -> None:
    sm = TradeStateMachine(StateConfig(entry_confirmations=1, exit_confirmations=3))
    sm.process(VisionResult(panel_visible=True, positions=[_pos("XAUUSD", "SHORT", "10")]))
    assert "XAUUSD" in sm.active_positions

    # Broker summary bar ("Total P/L, USD ... Close all") is still visible while viewing BTC tab
    for _ in range(4):
        sigs = sm.process(
            VisionResult(
                panel_visible=True,
                account_has_open_positions=True,
                positions=[],
            )
        )
        assert sigs == []
        assert sm.visibility_state == "unknown"
    assert "XAUUSD" in sm.active_positions


def test_flip_produces_single_flip_alert() -> None:
    sm = TradeStateMachine(StateConfig(entry_confirmations=2, exit_confirmations=3))
    sm.process(VisionResult(panel_visible=True, positions=[_pos("ETHUSDT", "LONG")]))
    sm.process(VisionResult(panel_visible=True, positions=[_pos("ETHUSDT", "LONG")]))

    # 1 glitch frame showing SHORT doesn't flip immediately
    assert sm.process(VisionResult(panel_visible=True, positions=[_pos("ETHUSDT", "SHORT")])) == []
    # 2nd consecutive SHORT emits a single FLIP
    sigs = sm.process(VisionResult(panel_visible=True, positions=[_pos("ETHUSDT", "SHORT")]))
    assert len(sigs) == 1
    assert sigs[0].kind == "FLIP"
    assert sigs[0].prev_side == "LONG"
    assert sigs[0].side == "SHORT"
    assert sigs[0].should_alert is True


def test_size_change_and_pending_orders_logged_without_alert_by_default() -> None:
    sm = TradeStateMachine(
        StateConfig(
            entry_confirmations=1,
            alert_on_size_change=False,
            alert_on_pending_orders=False,
        )
    )
    sm.process(
        VisionResult(
            panel_visible=True,
            positions=[_pos("BTCUSDT", "LONG", "0.50")],
            pending_orders=[
                PendingOrderItem(
                    instrument="XAUUSD", side="LONG", order_type="LIMIT", size="0.2", price="2650"
                )
            ],
        )
    )
    # 0.50 -> 0.5 is numerically identical -> no SIZE_CHANGE
    sigs_same = sm.process(
        VisionResult(
            panel_visible=True,
            positions=[_pos("BTCUSDT", "LONG", "0.5")],
            pending_orders=[
                PendingOrderItem(
                    instrument="XAUUSD", side="LONG", order_type="LIMIT", size="0.2", price="2650"
                )
            ],
        )
    )
    assert sigs_same == []

    # 0.5 -> 1.0 logs SIZE_CHANGE with should_alert=False
    sigs_chg = sm.process(
        VisionResult(panel_visible=True, positions=[_pos("BTCUSDT", "LONG", "1.0")])
    )
    assert len(sigs_chg) == 1
    assert sigs_chg[0].kind == "SIZE_CHANGE"
    assert sigs_chg[0].should_alert is False
    assert sigs_chg[0].prev_size == "0.50"
    assert sigs_chg[0].size == "1.0"
