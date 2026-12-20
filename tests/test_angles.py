"""Unit tests for 3-camera azimuth/elevation geometry and single-point undistortion."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src.config import CalibrationConfig, CameraConfig
from src.geometry.angles import AngleEstimator, derive_vfov_deg, normalize_angle_deg


def _make_cam(cam_id: str, center_az: float, hfov: float = 100.0, pitch: float = 0.0) -> CameraConfig:
    return CameraConfig(
        camera_id=cam_id,
        center_azimuth_deg=center_az,
        hfov_deg=hfov,
        pitch_deg=pitch,
    )


def test_three_camera_azimuth_spans_minus_150_to_plus_150() -> None:
    w, h = 1280, 720
    left = AngleEstimator(_make_cam("cam_left", -100.0))
    center = AngleEstimator(_make_cam("cam_center", 0.0))
    right = AngleEstimator(_make_cam("cam_right", 100.0))

    # Left camera: [-150, -100, -50]
    assert left.estimate(0.0, h * 0.5, w, h).azimuth_deg == pytest.approx(-150.0, abs=1e-6)
    assert left.estimate(w * 0.5, h * 0.5, w, h).azimuth_deg == pytest.approx(-100.0, abs=1e-6)
    assert left.estimate(float(w), h * 0.5, w, h).azimuth_deg == pytest.approx(-50.0, abs=1e-6)

    # Center camera: [-50, 0, +50]
    assert center.estimate(0.0, h * 0.5, w, h).azimuth_deg == pytest.approx(-50.0, abs=1e-6)
    assert center.estimate(w * 0.5, h * 0.5, w, h).azimuth_deg == pytest.approx(0.0, abs=1e-6)
    assert center.estimate(float(w), h * 0.5, w, h).azimuth_deg == pytest.approx(50.0, abs=1e-6)

    # Right camera: [+50, +100, +150]
    assert right.estimate(0.0, h * 0.5, w, h).azimuth_deg == pytest.approx(50.0, abs=1e-6)
    assert right.estimate(w * 0.5, h * 0.5, w, h).azimuth_deg == pytest.approx(100.0, abs=1e-6)
    assert right.estimate(float(w), h * 0.5, w, h).azimuth_deg == pytest.approx(150.0, abs=1e-6)

    # Confirm 300 deg total coverage with 60 deg rear blind spot
    total_coverage = (
        right.estimate(float(w), h * 0.5, w, h).azimuth_deg
        - left.estimate(0.0, h * 0.5, w, h).azimuth_deg
    )
    assert total_coverage == pytest.approx(300.0, abs=1e-6)
    assert 360.0 - total_coverage == pytest.approx(60.0, abs=1e-6)


def test_elevation_sign_and_camera_pitch() -> None:
    w, h = 1280, 720
    est_level = AngleEstimator(_make_cam("cam_center", 0.0, hfov=100.0, pitch=0.0))

    vfov = derive_vfov_deg(100.0, w, h)
    top_res = est_level.estimate(w * 0.5, 0.0, w, h)
    bottom_res = est_level.estimate(w * 0.5, float(h), w, h)
    assert top_res.elevation_deg == pytest.approx(vfov * 0.5, abs=1e-5)
    assert bottom_res.elevation_deg == pytest.approx(-vfov * 0.5, abs=1e-5)

    est_pitched = AngleEstimator(_make_cam("cam_center", 0.0, hfov=100.0, pitch=10.0))
    center_res = est_pitched.estimate(w * 0.5, h * 0.5, w, h)
    assert center_res.azimuth_deg == pytest.approx(0.0, abs=1e-6)
    assert center_res.elevation_deg == pytest.approx(10.0, abs=1e-6)


def test_undistort_points_single_point_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # Ensure full-frame undistort/remap are NEVER invoked
    def _forbid(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Full-frame undistort/remap must never be called")

    monkeypatch.setattr(cv2, "undistort", _forbid)
    monkeypatch.setattr(cv2, "remap", _forbid)

    calls: list[tuple[int, ...]] = []
    orig_undistort_points = cv2.undistortPoints

    def _spy(src: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        calls.append(tuple(src.shape))
        return orig_undistort_points(src, *args, **kwargs)

    monkeypatch.setattr(cv2, "undistortPoints", _spy)

    fx = 540.0
    fy = 540.0
    cx = 640.0
    cy = 360.0
    cam_cfg = CameraConfig(
        camera_id="cam_left",
        center_azimuth_deg=-100.0,
        hfov_deg=100.0,
        calibration=CalibrationConfig(
            camera_matrix=[[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dist_coeffs=[-0.18, 0.03, 0.0, 0.0, 0.0],
        ),
    )
    est = AngleEstimator(cam_cfg)
    assert est.uses_calibration is True

    res = est.estimate(900.0, 200.0, 1280, 720)
    assert res.method == "undistort_points"
    assert calls == [(1, 1, 2)]

    # Barrel distortion (k1 < 0) pulls raw points inward; undistorting pushes them outward.
    raw_local_az = math.degrees(math.atan2((900.0 - cx) / fx, 1.0))
    assert res.local_azimuth_deg > raw_local_az
    assert res.elevation_deg > 0.0
    assert res.azimuth_deg == pytest.approx(normalize_angle_deg(-100.0 + res.local_azimuth_deg), abs=1e-6)


def test_webcam_dev_hfov_and_angle_normalization() -> None:
    est = AngleEstimator(_make_cam("webcam_dev", 0.0, hfov=65.0))
    assert est.estimate(0.0, 360.0, 1280, 720).azimuth_deg == pytest.approx(-32.5, abs=1e-6)
    assert est.estimate(640.0, 360.0, 1280, 720).azimuth_deg == pytest.approx(0.0, abs=1e-6)
    assert est.estimate(1280.0, 360.0, 1280, 720).azimuth_deg == pytest.approx(32.5, abs=1e-6)

    assert normalize_angle_deg(181.0) == pytest.approx(-179.0)
    assert normalize_angle_deg(-181.0) == pytest.approx(179.0)
    assert normalize_angle_deg(-180.0) == pytest.approx(180.0)
    assert normalize_angle_deg(360.0) == pytest.approx(0.0)
