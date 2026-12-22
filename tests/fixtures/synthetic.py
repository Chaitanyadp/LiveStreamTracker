"""Synthetic 1280x720 trading stream frames for offline fixture & replay tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

# Normalized regions matching our synthetic layout
CROP_BOX_NORM = [0.0, 0.65, 1.0, 0.35]
ANCHOR_BOX_NORM = [0.02, 0.665, 0.12, 0.045]


def _draw_base_chart(img: np.ndarray, *, price_y: int = 230) -> None:
    img[:] = (22, 25, 34)
    # Top toolbar
    cv2.rectangle(img, (0, 0), (1280, 44), (32, 36, 48), -1)
    cv2.putText(
        img,
        "BTCUSDT 5m  |  The Trade Room",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (215, 222, 235),
        2,
        cv2.LINE_AA,
    )
    # Grid lines
    for gx in range(120, 1200, 160):
        cv2.line(img, (gx, 50), (gx, 460), (34, 38, 50), 1)
    for gy in range(90, 450, 70):
        cv2.line(img, (20, gy), (1240, gy), (34, 38, 50), 1)
    # Candles
    xs = list(range(80, 1140, 28))
    for i, x in enumerate(xs):
        cy = price_y + int(35 * np.sin(i * 0.45))
        bull = i % 3 != 0
        color = (90, 195, 110) if bull else (80, 95, 225)
        cv2.line(img, (x, cy - 22), (x, cy + 22), color, 2)
        cv2.rectangle(img, (x - 7, cy - 12), (x + 7, cy + 12), color, -1)


def _draw_positions_panel(
    img: np.ndarray,
    *,
    rows: list[tuple[str, str, str, str]] | None = None,
    pending_rows: list[tuple[str, str, str, str]] | None = None,
) -> None:
    # Panel background (y=468..720, inside CROP_BOX_NORM [0, 0.65, 1, 0.35])
    cv2.rectangle(img, (0, 468), (1280, 720), (28, 32, 42), -1)
    cv2.line(img, (0, 468), (1280, 468), (70, 78, 96), 2)

    # Static anchor tab label: "Positions" inside ANCHOR_BOX_NORM
    cv2.rectangle(img, (24, 478), (180, 512), (48, 56, 74), -1)
    cv2.putText(
        img,
        "Positions",
        (36, 502),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 244, 250),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "Orders",
        (205, 502),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (150, 160, 180),
        1,
        cv2.LINE_AA,
    )
    # Table header
    cv2.putText(
        img,
        "Symbol        Side      Size      Entry        PnL",
        (36, 540),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (160, 170, 190),
        1,
        cv2.LINE_AA,
    )

    y = 576
    for sym, side, size, pnl in rows or []:
        color = (90, 220, 120) if side == "LONG" else (95, 110, 240)
        line = f"{sym:<12}  {side:<7}   {size:<8}  95000.0      {pnl}"
        cv2.putText(
            img, line, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA
        )
        y += 34

    for sym, side, size, price in pending_rows or []:
        line = f"[LIMIT] {sym:<10} {side:<6} {size:<8} @ {price}"
        cv2.putText(
            img,
            line,
            (36, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (225, 200, 95),
            1,
            cv2.LINE_AA,
        )
        y += 30


def make_idle_frame() -> np.ndarray:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    _draw_base_chart(img)
    _draw_positions_panel(img, rows=[])
    return img


def make_drawing_tool_frame() -> np.ndarray:
    """Idle positions panel + TradingView shaded green/red Long Position drawing tool."""
    img = make_idle_frame()
    overlay = img.copy()
    cv2.rectangle(overlay, (760, 120), (1080, 240), (60, 175, 80), -1)
    cv2.rectangle(overlay, (760, 240), (1080, 330), (60, 70, 190), -1)
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    cv2.putText(
        img,
        "Target: +6,502.50 USD (2.4R)",
        (770, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (220, 255, 220),
        1,
        cv2.LINE_AA,
    )
    return img


def make_trade_frame(
    rows: list[tuple[str, str, str, str]],
    *,
    pending_rows: list[tuple[str, str, str, str]] | None = None,
) -> np.ndarray:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    _draw_base_chart(img)
    _draw_positions_panel(img, rows=rows, pending_rows=pending_rows)
    return img


def make_hidden_webcam_frame(*, variant: int = 0) -> np.ndarray:
    """Full-screen webcam / non-broker window where positions panel is hidden."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    bg = (45 + variant * 15, 35, 55)
    img[:] = bg
    cv2.circle(img, (640 + variant * 25, 300), 120, (160, 145, 130), -1)
    cv2.putText(
        img,
        f"Streamer Webcam / Talking {variant}",
        (410, 520),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        (240, 240, 245),
        2,
        cv2.LINE_AA,
    )
    return img


def extract_anchor_template(idle_frame: np.ndarray) -> np.ndarray:
    h, w = idle_frame.shape[:2]
    ax, ay, aw, ah = (
        int(round(ANCHOR_BOX_NORM[0] * w)),
        int(round(ANCHOR_BOX_NORM[1] * h)),
        int(round(ANCHOR_BOX_NORM[2] * w)),
        int(round(ANCHOR_BOX_NORM[3] * h)),
    )
    return idle_frame[ay : ay + ah, ax : ax + aw].copy()


def materialize_fixtures(dest_dir: Path) -> dict[str, Path]:
    """Write synthetic PNG fixtures and anchor template to `dest_dir`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    idle = make_idle_frame()
    drawing = make_drawing_tool_frame()
    btc_long = make_trade_frame([("BTCUSDT", "LONG", "0.5", "+142.30")])
    btc_flip = make_trade_frame([("BTCUSDT", "SHORT", "0.5", "+24.10")])
    hidden = make_hidden_webcam_frame()
    anchor = extract_anchor_template(idle)

    paths = {
        "idle": dest_dir / "idle_chart.png",
        "drawing": dest_dir / "drawing_tool_only.png",
        "trade_btc_long": dest_dir / "trade_btc_long.png",
        "trade_btc_flip": dest_dir / "trade_btc_short.png",
        "hidden_webcam": dest_dir / "hidden_webcam.png",
        "panel_anchor": dest_dir / "panel_anchor.png",
    }
    cv2.imwrite(str(paths["idle"]), idle)
    cv2.imwrite(str(paths["drawing"]), drawing)
    cv2.imwrite(str(paths["trade_btc_long"]), btc_long)
    cv2.imwrite(str(paths["trade_btc_flip"]), btc_flip)
    cv2.imwrite(str(paths["hidden_webcam"]), hidden)
    cv2.imwrite(str(paths["panel_anchor"]), anchor)
    return paths
