"""Unit tests for MotionROIGenerator cropping bounds, sky masking, and merging."""

from __future__ import annotations

import cv2
import numpy as np

from src.config import MotionROIConfig, SkyMaskConfig
from src.detection.motion_roi import MotionROIGenerator, build_clamped_crop


def test_build_clamped_crop_all_borders_and_center() -> None:
    w, h, size = 1280, 720, 320

    # Center
    assert build_clamped_crop(640, 360, size, w, h) == (480, 200, 800, 520)

    # Top-left corner
    assert build_clamped_crop(5, 5, size, w, h) == (0, 0, 320, 320)

    # Top-right corner
    assert build_clamped_crop(1275, 10, size, w, h) == (960, 0, 1280, 320)

    # Bottom-left corner
    assert build_clamped_crop(10, 715, size, w, h) == (0, 400, 320, 720)

    # Bottom-right corner
    assert build_clamped_crop(1279, 719, size, w, h) == (960, 400, 1280, 720)

    # Smaller frame than crop size clamps cleanly to frame dimensions
    assert build_clamped_crop(100, 80, size, 200, 150) == (0, 0, 200, 150)


def test_absdiff_detects_moving_object_and_returns_exact_crop() -> None:
    cfg = MotionROIConfig(
        method="absdiff",
        downscale_factor=0.25,
        blur_kernel=3,
        min_contour_area=4.0,
        max_contour_area=5000.0,
        absdiff_threshold=20,
        crop_size=320,
        sky_mask=SkyMaskConfig(enabled=True, y_min_frac=0.0, y_max_frac=0.78),
    )
    gen = MotionROIGenerator(cfg)

    frame1 = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame2 = frame1.copy()
    # Moving bright drone near top-right corner to verify clamping too
    cv2.rectangle(frame2, (1220, 20), (1260, 60), (255, 255, 255), -1)

    assert gen.extract(frame1) == []  # First frame initializes prev_gray
    rois = gen.extract(frame2)

    assert len(rois) == 1
    roi = rois[0]
    assert roi.width == 320
    assert roi.height == 320
    assert 0 <= roi.x1 < roi.x2 <= 1280
    assert 0 <= roi.y1 < roi.y2 <= 720
    # Crop must contain the moving object at (1240, 40)
    assert roi.x1 <= 1220 and 1260 <= roi.x2
    assert roi.y1 <= 20 and 60 <= roi.y2


def test_sky_mask_suppresses_ground_motion_but_keeps_sky_motion() -> None:
    cfg = MotionROIConfig(
        method="absdiff",
        downscale_factor=0.5,
        blur_kernel=3,
        min_contour_area=4.0,
        absdiff_threshold=20,
        crop_size=320,
        sky_mask=SkyMaskConfig(enabled=True, y_min_frac=0.0, y_max_frac=0.5),
    )
    gen = MotionROIGenerator(cfg)

    bg = np.zeros((720, 1280, 3), dtype=np.uint8)
    gen.extract(bg)

    # Motion purely below horizon (y=500..560 > 360) must be ignored
    ground_motion = bg.copy()
    cv2.rectangle(ground_motion, (500, 500), (560, 560), (255, 255, 255), -1)
    assert gen.extract(ground_motion) == []

    # Motion purely in sky (y=100..160 < 360) must be detected
    sky_motion = bg.copy()
    cv2.rectangle(sky_motion, (500, 100), (560, 160), (255, 255, 255), -1)
    rois = gen.extract(sky_motion)
    assert len(rois) == 1
    assert rois[0].y1 <= 100 and 160 <= rois[0].y2


def test_sky_polygon_mask_filters_outside_region() -> None:
    cfg = MotionROIConfig(
        method="absdiff",
        downscale_factor=0.5,
        blur_kernel=3,
        min_contour_area=4.0,
        absdiff_threshold=20,
        crop_size=320,
        sky_mask=SkyMaskConfig(
            enabled=True,
            y_min_frac=0.0,
            y_max_frac=1.0,
            polygon=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
        ),
    )
    gen = MotionROIGenerator(cfg)
    bg = np.zeros((480, 640, 3), dtype=np.uint8)
    gen.extract(bg)

    right_side = bg.copy()
    cv2.rectangle(right_side, (480, 100), (530, 150), (255, 255, 255), -1)
    assert gen.extract(right_side) == []

    left_side = bg.copy()
    cv2.rectangle(left_side, (100, 100), (150, 150), (255, 255, 255), -1)
    assert len(gen.extract(left_side)) == 1


def test_mog2_detects_moving_object_and_respects_max_rois() -> None:
    cfg = MotionROIConfig(
        method="mog2",
        downscale_factor=0.25,
        blur_kernel=3,
        min_contour_area=4.0,
        mog2_history=20,
        mog2_var_threshold=16.0,
        crop_size=320,
        sky_mask=SkyMaskConfig(enabled=False),
    )
    gen = MotionROIGenerator(cfg)
    bg = np.full((720, 1280, 3), 40, dtype=np.uint8)

    # Warm up background model
    for _ in range(8):
        gen.extract(bg)

    moving = bg.copy()
    cv2.rectangle(moving, (50, 50), (90, 90), (240, 240, 240), -1)
    cv2.rectangle(moving, (600, 300), (640, 340), (240, 240, 240), -1)
    cv2.rectangle(moving, (1150, 600), (1190, 640), (240, 240, 240), -1)

    rois = gen.extract(moving, max_rois=2)
    assert len(rois) == 2
    for roi in rois:
        assert roi.width == 320 and roi.height == 320
        assert 0 <= roi.x1 < roi.x2 <= 1280
        assert 0 <= roi.y1 < roi.y2 <= 720
