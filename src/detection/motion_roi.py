"""Two-Stage Motion-Gated ROI generator using OpenCV MOG2 or absdiff.

Runs motion detection on downscaled grayscale frames with an optional sky ROI
mask, merges nearby moving contours, and outputs high-resolution square crops
(default 320x320) clamped cleanly to frame bounds for small-object YOLO inference.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from src.config import MotionROIConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MotionROI:
    """High-resolution crop window centered on a detected motion region."""

    x1: int
    y1: int
    x2: int
    y2: int
    area: float
    centroid: tuple[float, float]

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def _box_iou_or_near(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    iou_thresh: float,
    padding_px: int,
) -> bool:
    ax1, ay1, ax2, ay2 = a[0] - padding_px, a[1] - padding_px, a[2] + padding_px, a[3] + padding_px
    bx1, by1, bx2, by2 = b[0] - padding_px, b[1] - padding_px, b[2] + padding_px, b[3] + padding_px
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return False
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    iou = inter / union
    return iou >= iou_thresh or (padding_px > 0 and inter > 0)


def _merge_boxes(
    boxes: list[tuple[int, int, int, int, float]],
    iou_thresh: float,
    padding_px: int,
) -> list[tuple[int, int, int, int, float]]:
    """Iteratively merge overlapping or nearby motion boxes."""
    if len(boxes) <= 1:
        return boxes

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        next_merged: list[tuple[int, int, int, int, float]] = []
        used = [False] * len(merged)

        for i in range(len(merged)):
            if used[i]:
                continue
            cx1, cy1, cx2, cy2, carea = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2, barea = merged[j]
                if _box_iou_or_near(
                    (cx1, cy1, cx2, cy2),
                    (bx1, by1, bx2, by2),
                    iou_thresh=iou_thresh,
                    padding_px=padding_px,
                ):
                    cx1 = min(cx1, bx1)
                    cy1 = min(cy1, by1)
                    cx2 = max(cx2, bx2)
                    cy2 = max(cy2, by2)
                    carea += barea
                    used[j] = True
                    changed = True
            next_merged.append((cx1, cy1, cx2, cy2, carea))
        merged = next_merged

    return merged


def build_clamped_crop(
    cx: float,
    cy: float,
    crop_size: int,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int]:
    """Compute a ``crop_size x crop_size`` box centered at ``(cx, cy)`` clamped to frame bounds.

    When the frame is at least ``crop_size`` along an axis, the returned span has
    exact length ``crop_size`` shifted inward from any border. Otherwise it spans
    the full frame axis ``[0, frame_dim]``.
    """
    crop_w = min(crop_size, frame_w)
    crop_h = min(crop_size, frame_h)

    half_w = crop_w / 2.0
    half_h = crop_h / 2.0

    x1 = int(round(cx - half_w))
    y1 = int(round(cy - half_h))

    x1 = max(0, min(frame_w - crop_w, x1))
    y1 = max(0, min(frame_h - crop_h, y1))

    return (x1, y1, x1 + crop_w, y1 + crop_h)


class MotionROIGenerator:
    """Proposes high-resolution ROI crops around moving sky objects."""

    def __init__(self, config: MotionROIConfig) -> None:
        self.config = config
        self._morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (config.morph_kernel, config.morph_kernel)
        )
        self._bg_subtractor: cv2.BackgroundSubtractorMOG2 | None = None
        self._prev_gray: np.ndarray | None = None
        self._mask_cache: dict[tuple[int, int], np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        """Reset temporal background model state."""
        self._prev_gray = None
        if self.config.method == "mog2":
            self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=self.config.mog2_history,
                varThreshold=self.config.mog2_var_threshold,
                detectShadows=self.config.mog2_detect_shadows,
            )
        else:
            self._bg_subtractor = None

    def get_sky_mask(self, width: int, height: int) -> np.ndarray | None:
        """Return uint8 binary sky mask (255 = active, 0 = suppressed) or None if disabled."""
        sky = self.config.sky_mask
        if not sky.enabled:
            return None

        key = (width, height)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached

        band_mask = np.zeros((height, width), dtype=np.uint8)
        y1 = int(round(sky.y_min_frac * height))
        y2 = int(round(sky.y_max_frac * height))
        y1 = max(0, min(height, y1))
        y2 = max(y1, min(height, y2))
        band_mask[y1:y2, :] = 255

        if sky.polygon:
            poly_mask = np.zeros((height, width), dtype=np.uint8)
            pts = np.array(
                [[int(round(px * width)), int(round(py * height))] for px, py in sky.polygon],
                dtype=np.int32,
            )
            cv2.fillPoly(poly_mask, [pts], 255)
            mask = cv2.bitwise_and(band_mask, poly_mask)
        else:
            mask = band_mask

        self._mask_cache[key] = mask
        return mask

    def _preprocess(self, frame: np.ndarray) -> tuple[np.ndarray, float, float]:
        frame_h, frame_w = frame.shape[:2]
        scale = self.config.downscale_factor
        down_w = max(1, int(round(frame_w * scale)))
        down_h = max(1, int(round(frame_h * scale)))

        if down_w != frame_w or down_h != frame_h:
            small = cv2.resize(frame, (down_w, down_h), interpolation=cv2.INTER_AREA)
        else:
            small = frame

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        if self.config.blur_kernel > 1:
            gray = cv2.GaussianBlur(gray, (self.config.blur_kernel, self.config.blur_kernel), 0)

        inv_scale_x = frame_w / float(down_w)
        inv_scale_y = frame_h / float(down_h)
        return gray, inv_scale_x, inv_scale_y

    def _compute_fg_mask(self, gray: np.ndarray) -> np.ndarray | None:
        if self.config.method == "mog2":
            assert self._bg_subtractor is not None
            fg = self._bg_subtractor.apply(gray)
            if self.config.mog2_detect_shadows:
                _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
            else:
                _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
            return fg

        # Fast frame differencing ("absdiff")
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray.copy()
            return None
        diff = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray.copy()
        _, fg = cv2.threshold(
            diff, self.config.absdiff_threshold, 255, cv2.THRESH_BINARY
        )
        return fg

    def extract(self, frame: np.ndarray, max_rois: int = 6) -> list[MotionROI]:
        """Extract up to ``max_rois`` high-resolution motion ROI crops from ``frame``."""
        if frame.size == 0 or max_rois <= 0:
            return []

        frame_h, frame_w = frame.shape[:2]
        gray, inv_sx, inv_sy = self._preprocess(frame)
        fg_mask = self._compute_fg_mask(gray)
        if fg_mask is None:
            return []

        down_h, down_w = fg_mask.shape[:2]
        sky_mask = self.get_sky_mask(down_w, down_h)
        if sky_mask is not None:
            fg_mask = cv2.bitwise_and(fg_mask, sky_mask)

        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._morph_kernel)
        if self.config.morph_dilate_iterations > 0:
            fg_mask = cv2.dilate(
                fg_mask,
                self._morph_kernel,
                iterations=self.config.morph_dilate_iterations,
            )

        contours, _ = cv2.findContours(
            fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        raw_boxes: list[tuple[int, int, int, int, float]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.config.min_contour_area or area > self.config.max_contour_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            x1 = max(0, int(np.floor(bx * inv_sx)))
            y1 = max(0, int(np.floor(by * inv_sy)))
            x2 = min(frame_w, int(np.ceil((bx + bw) * inv_sx)))
            y2 = min(frame_h, int(np.ceil((by + bh) * inv_sy)))
            if x2 > x1 and y2 > y1:
                raw_boxes.append((x1, y1, x2, y2, area))

        if not raw_boxes:
            return []

        merged = _merge_boxes(
            raw_boxes,
            iou_thresh=self.config.merge_iou_threshold,
            padding_px=self.config.merge_padding_px,
        )
        merged.sort(key=lambda item: item[4], reverse=True)

        rois: list[MotionROI] = []
        for bx1, by1, bx2, by2, area in merged:
            cx = (bx1 + bx2) * 0.5
            cy = (by1 + by2) * 0.5
            rx1, ry1, rx2, ry2 = build_clamped_crop(
                cx=cx,
                cy=cy,
                crop_size=self.config.crop_size,
                frame_w=frame_w,
                frame_h=frame_h,
            )
            # Deduplicate crops that collapse onto nearly the same square window
            duplicate = False
            for existing in rois:
                if _box_iou_or_near(
                    (rx1, ry1, rx2, ry2),
                    (existing.x1, existing.y1, existing.x2, existing.y2),
                    iou_thresh=0.65,
                    padding_px=0,
                ):
                    duplicate = True
                    break
            if duplicate:
                continue

            rois.append(
                MotionROI(
                    x1=rx1,
                    y1=ry1,
                    x2=rx2,
                    y2=ry2,
                    area=area,
                    centroid=(cx, cy),
                )
            )
            if len(rois) >= max_rois:
                break

        return rois
