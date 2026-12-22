"""OpenCV crop, anchor template matching, change detection, and hidden-panel fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .config import GateConfig

log = logging.getLogger(__name__)


def resolve_box(
    box: Sequence[float], width: int, height: int
) -> tuple[int, int, int, int]:
    """Convert normalized [0..1] or pixel [x, y, w, h] into clamped integer pixels."""
    bx, by, bw, bh = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    is_normalized = max(abs(bx), abs(by), abs(bw), abs(bh)) <= 1.0
    if is_normalized:
        x = int(round(bx * width))
        y = int(round(by * height))
        w = int(round(bw * width))
        h = int(round(bh * height))
    else:
        x, y, w, h = int(round(bx)), int(round(by)), int(round(bw)), int(round(bh))

    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    w = max(1, min(w, width - x))
    h = max(1, min(h, height - y))
    return x, y, w, h


def crop_frame(frame_bgr: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Slice a BGR image using normalized or pixel [x, y, w, h]."""
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = resolve_box(box, w_img, h_img)
    return frame_bgr[y : y + h, x : x + w]


def resize_max_width(frame_bgr: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale image proportionally so its width is at most `max_width`."""
    h, w = frame_bgr.shape[:2]
    if w <= max_width or max_width <= 0:
        return frame_bgr
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA)


def encode_jpeg_bytes(frame_bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode image as JPEG")
    return buf.tobytes()


def _to_blurred_gray(image_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def compute_changed_ratio(
    prev_gray: np.ndarray | None,
    curr_gray: np.ndarray,
    pixel_delta_threshold: int,
) -> float:
    """Fraction of pixels whose intensity changed more than `pixel_delta_threshold`."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 1.0
    diff = cv2.absdiff(prev_gray, curr_gray)
    changed = int(np.count_nonzero(diff > pixel_delta_threshold))
    return changed / float(curr_gray.size)


@dataclass(frozen=True)
class GateDecision:
    should_call_vision: bool
    panel_visible: bool | None
    fallback_mode: bool
    changed_ratio: float
    anchor_score: float | None
    reason: str
    crop_jpeg: bytes | None = None
    full_jpeg: bytes | None = None


class FrameGate:
    """Free OpenCV change & visibility gate sitting before the paid vision check."""

    def __init__(
        self,
        config: GateConfig,
        *,
        project_root: Path | None = None,
    ) -> None:
        self._cfg = config
        self._project_root = project_root or Path.cwd()
        self._template_gray: np.ndarray | None = None
        self._load_anchor_template()

        self._prev_crop_gray: np.ndarray | None = None
        self._prev_full_gray: np.ndarray | None = None
        self._last_vision_ts: float | None = None
        self._last_fallback_ts: float | None = None
        self._was_hidden: bool = False

    def _load_anchor_template(self) -> None:
        anchor = self._cfg.panel_anchor
        if not anchor.enabled:
            return
        tpl_path = Path(anchor.template_path)
        if not tpl_path.is_absolute():
            tpl_path = self._project_root / tpl_path
        if not tpl_path.exists():
            log.warning(
                "panel_anchor.enabled=true but template %s does not exist; anchor check disabled",
                tpl_path,
            )
            return
        img = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            log.warning("Could not read anchor template %s; anchor check disabled", tpl_path)
            return
        self._template_gray = img

    @property
    def has_anchor(self) -> bool:
        return self._template_gray is not None

    def check_panel_anchor(self, frame_bgr: np.ndarray) -> tuple[bool | None, float | None]:
        """Template-match the fixed panel anchor (e.g. Positions tab label)."""
        if self._template_gray is None:
            return None, None

        h_img, w_img = frame_bgr.shape[:2]
        tpl_h, tpl_w = self._template_gray.shape[:2]
        search_box = self._cfg.panel_anchor.search_box

        if search_box is not None:
            x, y, w, h = resolve_box(search_box, w_img, h_img)
            # Allow slight jitter (+/- 16 px) around the calibrated ROI
            pad = 16
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(w_img, x + w + pad)
            y1 = min(h_img, y + h + pad)
            region = frame_bgr[y0:y1, x0:x1]
        else:
            region = frame_bgr

        region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        if region_gray.shape[0] < tpl_h or region_gray.shape[1] < tpl_w:
            return False, 0.0

        res = cv2.matchTemplate(region_gray, self._template_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(res)
        score = float(max_val)
        visible = score >= self._cfg.panel_anchor.match_threshold
        return visible, score

    def reset(self) -> None:
        self._prev_crop_gray = None
        self._prev_full_gray = None
        self._last_vision_ts = None
        self._last_fallback_ts = None
        self._was_hidden = False

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        *,
        in_trade: bool = False,
        confirming_transition: bool = False,
        last_vision_panel_visible: bool | None = None,
    ) -> GateDecision:
        """Decide whether to drop the frame, run crop+full vision, or run 10s fallback."""
        anchor_visible, anchor_score = self.check_panel_anchor(frame_bgr)
        small_full = resize_max_width(frame_bgr, self._cfg.full_frame_max_width)
        full_gray = _to_blurred_gray(small_full)

        # Determine effective visibility before calling the API
        if anchor_visible is False:
            effective_hidden = True
        elif anchor_visible is True:
            effective_hidden = False
        else:
            effective_hidden = last_vision_panel_visible is False

        if effective_hidden:
            # If the uncalibrated vision check reported hidden on the previous check,
            # also verify whether the crop drastically changed (panel may have reappeared).
            crop_img = crop_frame(frame_bgr, self._cfg.crop_box)
            crop_gray = _to_blurred_gray(crop_img)
            crop_ratio = compute_changed_ratio(
                self._prev_crop_gray, crop_gray, self._cfg.pixel_delta_threshold
            )

            if anchor_visible is None and crop_ratio >= self._cfg.hidden_min_changed_ratio:
                self._prev_crop_gray = crop_gray
                self._prev_full_gray = full_gray
                self._last_vision_ts = timestamp_sec
                self._last_fallback_ts = None
                self._was_hidden = False
                return GateDecision(
                    should_call_vision=True,
                    panel_visible=None,
                    fallback_mode=False,
                    changed_ratio=crop_ratio,
                    anchor_score=anchor_score,
                    reason="panel_may_have_returned",
                    crop_jpeg=encode_jpeg_bytes(crop_img),
                    full_jpeg=encode_jpeg_bytes(small_full),
                )

            full_ratio = compute_changed_ratio(
                self._prev_full_gray, full_gray, self._cfg.pixel_delta_threshold
            )
            if not self._was_hidden or self._last_fallback_ts is None:
                # Start the 10s fallback timer when the panel first disappears (free discovery).
                self._was_hidden = True
                self._last_fallback_ts = timestamp_sec
                self._prev_full_gray = full_gray
                return GateDecision(
                    should_call_vision=False,
                    panel_visible=False,
                    fallback_mode=True,
                    changed_ratio=full_ratio,
                    anchor_score=anchor_score,
                    reason="panel_hidden_skipped",
                )

            elapsed_fallback = timestamp_sec - self._last_fallback_ts
            if (
                elapsed_fallback >= self._cfg.hidden_fallback_interval_seconds
                and full_ratio >= self._cfg.hidden_min_changed_ratio
            ):
                self._prev_full_gray = full_gray
                self._last_fallback_ts = timestamp_sec
                self._last_vision_ts = timestamp_sec
                return GateDecision(
                    should_call_vision=True,
                    panel_visible=False,
                    fallback_mode=True,
                    changed_ratio=full_ratio,
                    anchor_score=anchor_score,
                    reason="hidden_full_frame_fallback",
                    crop_jpeg=None,
                    full_jpeg=encode_jpeg_bytes(small_full),
                )

            return GateDecision(
                should_call_vision=False,
                panel_visible=False,
                fallback_mode=True,
                changed_ratio=full_ratio,
                anchor_score=anchor_score,
                reason="panel_hidden_skipped",
            )

        # Panel is visible (or anchor not yet calibrated)
        crop_img = crop_frame(frame_bgr, self._cfg.crop_box)
        crop_gray = _to_blurred_gray(crop_img)
        changed_ratio = compute_changed_ratio(
            self._prev_crop_gray, crop_gray, self._cfg.pixel_delta_threshold
        )

        returned_from_hidden = self._was_hidden
        self._was_hidden = False
        self._last_fallback_ts = None

        if (
            not returned_from_hidden
            and not confirming_transition
            and changed_ratio < self._cfg.min_changed_ratio
        ):
            return GateDecision(
                should_call_vision=False,
                panel_visible=anchor_visible,
                fallback_mode=False,
                changed_ratio=changed_ratio,
                anchor_score=anchor_score,
                reason="unchanged_crop",
            )

        if (
            in_trade
            and not returned_from_hidden
            and not confirming_transition
            and self._last_vision_ts is not None
            and (timestamp_sec - self._last_vision_ts)
            < self._cfg.in_trade_min_vision_interval_seconds
        ):
            return GateDecision(
                should_call_vision=False,
                panel_visible=anchor_visible,
                fallback_mode=False,
                changed_ratio=changed_ratio,
                anchor_score=anchor_score,
                reason="in_trade_throttle",
            )

        if returned_from_hidden:
            reason = "panel_returned"
        elif self._prev_crop_gray is None:
            reason = "initial_frame"
        elif confirming_transition and changed_ratio < self._cfg.min_changed_ratio:
            reason = "confirming_transition"
        else:
            reason = "crop_changed"

        self._prev_crop_gray = crop_gray
        self._prev_full_gray = full_gray
        self._last_vision_ts = timestamp_sec
        return GateDecision(
            should_call_vision=True,
            panel_visible=anchor_visible,
            fallback_mode=False,
            changed_ratio=changed_ratio,
            anchor_score=anchor_score,
            reason=reason,
            crop_jpeg=encode_jpeg_bytes(crop_img),
            full_jpeg=encode_jpeg_bytes(small_full),
        )
