"""Interactive crop picker (cv2.selectROI) to calibrate crop_box and panel_anchor in config.yaml."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from app.config import load_config, update_gate_boxes_in_yaml
from app.gate import resolve_box


def _to_normalized(
    box: tuple[int, int, int, int] | list[float], width: int, height: int
) -> list[float]:
    x, y, w, h = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if max(abs(x), abs(y), abs(w), abs(h)) <= 1.0:
        return [round(x, 4), round(y, 4), round(w, 4), round(h, 4)]
    return [
        round(x / width, 4),
        round(y / height, 4),
        round(w / width, 4),
        round(h / height, 4),
    ]


def _parse_box_str(raw: str) -> list[float]:
    parts = [float(p.strip()) for p in raw.split(",")]
    if len(parts) != 4 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError(f"Expected x,y,w,h with w>0, h>0; got {raw!r}")
    return parts


def _select_roi_cv2(window_title: str, image_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    roi = cv2.selectROI(window_title, image_bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_title)
    x, y, w, h = (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def _select_roi_tk(window_title: str, image_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    import tkinter as tk
    from PIL import Image, ImageTk

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    h, w = image_bgr.shape[:2]

    result: dict[str, tuple[int, int, int, int] | None] = {"box": None}
    root = tk.Tk()
    root.title(window_title)
    canvas = tk.Canvas(root, width=w, height=h, cursor="cross")
    canvas.pack()
    tk_img = ImageTk.PhotoImage(pil_img)
    canvas.create_image(0, 0, anchor=tk.NW, image=tk_img)

    state = {"x0": 0, "y0": 0, "rect": None}

    def on_press(event):
        state["x0"], state["y0"] = event.x, event.y
        if state["rect"]:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#00ff00", width=2
        )

    def on_drag(event):
        if state["rect"]:
            canvas.coords(state["rect"], state["x0"], state["y0"], event.x, event.y)

    def on_release(event):
        x0, y0 = min(state["x0"], event.x), min(state["y0"], event.y)
        x1, y1 = max(state["x0"], event.x), max(state["y0"], event.y)
        if x1 - x0 > 2 and y1 - y0 > 2:
            result["box"] = (x0, y0, x1 - x0, y1 - y0)

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    root.bind("<Return>", lambda _e: root.destroy())
    root.bind("<Escape>", lambda _e: (result.update(box=None), root.destroy()))
    root.mainloop()
    return result["box"]


def select_roi_interactive(window_title: str, image_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    try:
        return _select_roi_cv2(window_title, image_bgr)
    except cv2.error:
        print(
            "OpenCV HighGUI unavailable (likely opencv-python-headless); falling back to Tkinter picker."
        )
        return _select_roi_tk(window_title, image_bgr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select the positions panel crop box (and optional anchor label) and save to config.yaml"
    )
    parser.add_argument("image", type=Path, help="Path to a calibration screenshot")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--box",
        type=str,
        default=None,
        help="Non-interactive crop_box as x,y,w,h (pixels or 0..1 normalized)",
    )
    parser.add_argument(
        "--anchor-box",
        type=str,
        default=None,
        help="Optional non-interactive panel anchor label ROI as x,y,w,h",
    )
    parser.add_argument(
        "--skip-anchor",
        action="store_true",
        help="Skip selecting the panel anchor label",
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 1

    h, w = img.shape[:2]
    if args.box:
        crop_norm = _to_normalized(_parse_box_str(args.box), w, h)
    else:
        print("Step 1: Drag a rectangle over the Positions panel, then press ENTER/SPACE (ESC to cancel).")
        roi = select_roi_interactive("Select Positions Panel Crop (ENTER to confirm)", img)
        if roi is None:
            print("Crop selection cancelled.")
            return 1
        crop_norm = _to_normalized(roi, w, h)

    anchor_norm: list[float] | None = None
    anchor_enabled: bool | None = None
    anchor_tpl_rel = config.gate.panel_anchor.template_path

    if args.anchor_box:
        anchor_raw = _parse_box_str(args.anchor_box)
        ax, ay, aw, ah = resolve_box(anchor_raw, w, h)
        anchor_norm = _to_normalized((ax, ay, aw, ah), w, h)
        tpl_path = config.resolve_path(anchor_tpl_rel)
        tpl_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tpl_path), img[ay : ay + ah, ax : ax + aw])
        anchor_enabled = True
        print(f"Saved anchor template to {tpl_path}")
    elif not args.skip_anchor and not args.box:
        print(
            "Step 2 (optional): Select a static label inside the panel (e.g. 'Positions' tab) "
            "for free visibility detection, or press ESC/C to skip."
        )
        anchor_roi = select_roi_interactive(
            "Select Static Panel Anchor Label (ESC to skip)", img
        )
        if anchor_roi is not None:
            ax, ay, aw, ah = anchor_roi
            anchor_norm = _to_normalized(anchor_roi, w, h)
            tpl_path = config.resolve_path(anchor_tpl_rel)
            tpl_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(tpl_path), img[ay : ay + ah, ax : ax + aw])
            anchor_enabled = True
            print(f"Saved anchor template to {tpl_path}")

    update_gate_boxes_in_yaml(
        config.config_path,
        crop_box=crop_norm,
        anchor_enabled=anchor_enabled,
        anchor_template_path=anchor_tpl_rel if anchor_enabled else None,
        anchor_search_box=anchor_norm,
    )
    print(f"Updated {config.config_path}: crop_box={crop_norm}")
    if anchor_norm:
        print(f"Updated panel_anchor: enabled=True, search_box={anchor_norm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
