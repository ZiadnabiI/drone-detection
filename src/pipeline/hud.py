"""Debug HUD overlay rendering for single-camera and 3-camera views."""

from __future__ import annotations

import math

import cv2
import numpy as np

from src.config import CameraConfig, DisplayConfig, SkyMaskConfig
from src.detection.motion_roi import MotionROI
from src.detection.tracker import TrackState
from src.geometry.angles import AngleResult

COLOR_CONFIRMED = (0, 230, 80)       # Green
COLOR_TENTATIVE = (0, 165, 255)      # Orange
COLOR_ROI = (255, 230, 0)            # Cyan-yellow
COLOR_SKY_LINE = (255, 190, 60)      # Light blue-amber
COLOR_TEXT_BG = (20, 20, 20)
COLOR_TEXT = (245, 245, 245)
COLOR_BLIND_SPOT = (45, 45, 95)      # Muted red-gray


def _draw_label(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int],
    font_scale: float = 0.48,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = org
    x = max(0, min(img.shape[1] - tw - 6, x))
    y = max(th + 6, min(img.shape[0] - baseline - 2, y))
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y + baseline), COLOR_TEXT_BG, -1)
    cv2.putText(img, text, (x + 3, y - 2), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_sky_mask_overlay(frame: np.ndarray, sky_mask: SkyMaskConfig) -> None:
    if not sky_mask.enabled:
        return
    h, w = frame.shape[:2]
    y_min = int(round(sky_mask.y_min_frac * h))
    y_max = int(round(sky_mask.y_max_frac * h))

    if y_max < h:
        cv2.line(frame, (0, y_max), (w, y_max), COLOR_SKY_LINE, 1, cv2.LINE_AA)
        _draw_label(frame, "SKY ROI LIMIT", (8, max(20, y_max - 6)), COLOR_SKY_LINE, 0.4)
    if y_min > 0:
        cv2.line(frame, (0, y_min), (w, y_min), COLOR_SKY_LINE, 1, cv2.LINE_AA)
    if sky_mask.polygon:
        pts = np.array(
            [[int(round(px * w)), int(round(py * h))] for px, py in sky_mask.polygon],
            dtype=np.int32,
        )
        cv2.polylines(frame, [pts], isClosed=True, color=COLOR_SKY_LINE, thickness=1)


def draw_frame_hud(
    frame: np.ndarray,
    camera_id: str,
    mode: str,
    fps: float,
    rois: list[MotionROI],
    tracks: list[TrackState],
    angles_by_track: dict[int, AngleResult],
    display_cfg: DisplayConfig,
    sky_mask: SkyMaskConfig | None = None,
    confirm_k: int = 5,
) -> np.ndarray:
    """Render FPS, active ROIs, raw/confirmed tracks, IDs, and angles onto a copy."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    if display_cfg.show_sky_mask and sky_mask is not None:
        _draw_sky_mask_overlay(canvas, sky_mask)

    if display_cfg.show_motion_rois:
        for idx, roi in enumerate(rois):
            cv2.rectangle(canvas, (roi.x1, roi.y1), (roi.x2, roi.y2), COLOR_ROI, 1)
            _draw_label(canvas, f"ROI {idx}", (roi.x1 + 2, roi.y1 + 16), COLOR_ROI, 0.38)

    confirmed_count = 0
    for trk in tracks:
        if trk.is_confirmed:
            confirmed_count += 1
        elif not display_cfg.show_raw_tracks:
            continue

        x1, y1, x2, y2 = (int(round(v)) for v in trk.bbox_xyxy)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        cx, cy = int(round((x1 + x2) * 0.5)), int(round((y1 + y2) * 0.5))

        color = COLOR_CONFIRMED if trk.is_confirmed else COLOR_TENTATIVE
        box_thickness = 3 if trk.is_confirmed else 1
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, box_thickness)
        cv2.circle(canvas, (cx, cy), 3, color, -1)

        tag = "CONF" if trk.is_confirmed else "RAW"
        angle = angles_by_track.get(trk.track_id)
        if angle is not None:
            angle_txt = f" az={angle.azimuth_deg:+.1f} el={angle.elevation_deg:+.1f}"
        else:
            angle_txt = ""
        label = (
            f"{tag} #{trk.track_id} {trk.class_name} {trk.confidence:.2f} "
            f"[{trk.hits_in_window}/{confirm_k}]{angle_txt}"
        )
        _draw_label(canvas, label, (x1, max(18, y1 - 4)), color, 0.44)

    header = (
        f"{camera_id} | {mode} | FPS:{fps:5.1f} | "
        f"ROIs:{len(rois)} | RAW:{len(tracks)} | CONF:{confirmed_count}"
    )
    cv2.rectangle(canvas, (0, 0), (w, 28), COLOR_TEXT_BG, -1)
    cv2.putText(
        canvas,
        header,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        COLOR_TEXT,
        1,
        cv2.LINE_AA,
    )

    if display_cfg.max_panel_width > 0 and w > display_cfg.max_panel_width:
        scale = display_cfg.max_panel_width / float(w)
        new_h = max(1, int(round(h * scale)))
        canvas = cv2.resize(canvas, (display_cfg.max_panel_width, new_h), interpolation=cv2.INTER_AREA)

    return canvas


def draw_polar_radar(
    cameras: list[CameraConfig],
    confirmed_points: list[tuple[str, int, float]],
    size: int = 240,
) -> np.ndarray:
    """Draw a top-down 360-degree azimuth radar highlighting the 3-camera 300 deg coverage."""
    panel = np.full((size, size, 3), 24, dtype=np.uint8)
    cx, cy = size // 2, size // 2
    radius = int(size * 0.40)

    # Full circle background (rear blind spot shade)
    cv2.circle(panel, (cx, cy), radius, COLOR_BLIND_SPOT, -1)
    cv2.circle(panel, (cx, cy), radius, (110, 110, 110), 1, cv2.LINE_AA)

    # Draw each camera FOV wedge (0 deg = top/up, +90 deg = right, -90 deg = left)
    for cam in cameras:
        start_az = cam.center_azimuth_deg - cam.hfov_deg * 0.5
        end_az = cam.center_azimuth_deg + cam.hfov_deg * 0.5
        # OpenCV ellipse angles: 0 deg = +X (right), clockwise positive -> shift by -90
        cv_start = start_az - 90.0
        cv_end = end_az - 90.0
        cv2.ellipse(
            panel,
            (cx, cy),
            (radius, radius),
            0.0,
            cv_start,
            cv_end,
            (38, 68, 44),
            -1,
            cv2.LINE_AA,
        )
        cv2.ellipse(
            panel,
            (cx, cy),
            (radius, radius),
            0.0,
            cv_start,
            cv_end,
            (90, 170, 100),
            1,
            cv2.LINE_AA,
        )

    # Range rings and cardinal ticks
    for frac in (0.33, 0.66):
        cv2.circle(panel, (cx, cy), int(radius * frac), (70, 90, 75), 1, cv2.LINE_AA)
    for az_deg, text in ((0, "0"), (-90, "-90"), (90, "+90"), (180, "180")):
        rad = math.radians(az_deg)
        tx = int(round(cx + (radius + 14) * math.sin(rad))) - 10
        ty = int(round(cy - (radius + 14) * math.cos(rad))) + 4
        cv2.putText(panel, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1, cv2.LINE_AA)

    # Plot confirmed targets on the outer ring
    for _cam_id, track_id, az_deg in confirmed_points:
        rad = math.radians(az_deg)
        px = int(round(cx + radius * 0.82 * math.sin(rad)))
        py = int(round(cy - radius * 0.82 * math.cos(rad)))
        cv2.line(panel, (cx, cy), (px, py), (0, 210, 70), 1, cv2.LINE_AA)
        cv2.circle(panel, (px, py), 5, COLOR_CONFIRMED, -1)
        cv2.putText(
            panel,
            f"#{track_id}",
            (px + 6, py + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            COLOR_CONFIRMED,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        panel,
        "AZIMUTH (300 deg)",
        (8, size - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (190, 210, 190),
        1,
        cv2.LINE_AA,
    )
    return panel


def compose_multi_view(
    panels: list[np.ndarray],
    cameras: list[CameraConfig],
    confirmed_points: list[tuple[str, int, float]],
    show_polar_radar: bool = True,
) -> np.ndarray:
    """Tile multiple camera HUD panels horizontally with optional azimuth radar."""
    if not panels:
        return np.zeros((240, 320, 3), dtype=np.uint8)

    target_h = max(p.shape[0] for p in panels)
    normalized: list[np.ndarray] = []
    for panel in panels:
        if panel.shape[0] != target_h:
            scale = target_h / float(panel.shape[0])
            new_w = max(1, int(round(panel.shape[1] * scale)))
            panel = cv2.resize(panel, (new_w, target_h), interpolation=cv2.INTER_AREA)
        normalized.append(panel)

    if show_polar_radar and len(cameras) >= 2:
        radar = draw_polar_radar(cameras, confirmed_points, size=target_h)
        normalized.append(radar)

    return np.hstack(normalized)
