"""Unit tests for config presets, CLI overrides, backend selection, detector crops, and events."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.camera.stream import resolve_cv_backend
from src.config import ModelConfig, load_config, resolve_target_class_override
from src.detection.detector import DroneDetector, detect_backend
from src.detection.motion_roi import MotionROI
from src.events import DetectionEvent

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_profiles_load_correctly() -> None:
    prod = load_config(REPO_ROOT / "configs" / "config.yaml")
    assert prod.processing.mode == "motion_gated"
    assert prod.motion_roi.sky_mask.enabled is True
    assert len(prod.cameras) == 3
    assert [c.center_azimuth_deg for c in prod.cameras] == [-100.0, 0.0, 100.0]
    assert all(c.hfov_deg == 100.0 for c in prod.cameras)

    webcam = load_config(REPO_ROOT / "configs" / "webcam_dev.yaml")
    assert webcam.processing.mode == "full_frame"
    assert webcam.motion_roi.sky_mask.enabled is False
    assert webcam.camera.source == 0
    assert webcam.camera.hfov_deg == 65.0
    assert webcam.camera.center_azimuth_deg == 0.0
    assert webcam.model.weights.endswith(".pt")


def test_target_class_override_and_backend_resolution() -> None:
    assert resolve_target_class_override("67") == ([67], [])
    assert resolve_target_class_override("0, 67") == ([0, 67], [])
    assert resolve_target_class_override("Cell Phone") == ([], ["cell phone"])
    assert resolve_target_class_override("Drone") == ([], ["drone"])

    assert resolve_cv_backend("auto", is_camera_index=True, platform="win32") == cv2.CAP_DSHOW
    assert resolve_cv_backend("auto", is_camera_index=True, platform="linux") == cv2.CAP_V4L2

    assert detect_backend("weights/best.pt") == "pt"
    assert detect_backend("weights/best.onnx") == "onnx"
    assert detect_backend("weights/best.ncnn") == "ncnn"
    assert detect_backend("weights/best_ncnn_model") == "ncnn"


class _FakeBoxes:
    def __init__(self, rows: list[tuple[list[float], float, int]]) -> None:
        self.xyxy = np.array([r[0] for r in rows], dtype=np.float32)
        self.conf = np.array([r[1] for r in rows], dtype=np.float32)
        self.cls = np.array([r[2] for r in rows], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.conf)


class _FakeModel:
    names = {0: "AirPlane", 1: "Drone", 2: "bird"}

    def predict(self, source: list[np.ndarray], **_kwargs: object) -> list[SimpleNamespace]:
        # Return one Drone detection and one bird detection in each crop
        out: list[SimpleNamespace] = []
        for _crop in source:
            out.append(
                SimpleNamespace(
                    boxes=_FakeBoxes(
                        [
                            ([100, 100, 140, 140], 0.85, 1),  # Drone
                            ([20, 20, 50, 50], 0.95, 2),      # bird (must be filtered)
                        ]
                    )
                )
            )
        return out


def test_detector_remaps_crops_filters_case_insensitive_and_nms() -> None:
    cfg = ModelConfig(
        weights="weights/best.pt",
        imgsz=320,
        target_classes=["drone"],
        ignored_classes=["bird"],
        cross_crop_nms_iou=0.45,
    )
    detector = DroneDetector(cfg, model=_FakeModel())
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Two identical overlapping ROIs should deduplicate to 1 Drone detection
    roi1 = MotionROI(x1=200, y1=100, x2=520, y2=420, area=50.0, centroid=(360.0, 260.0))
    roi2 = MotionROI(x1=200, y1=100, x2=520, y2=420, area=40.0, centroid=(360.0, 260.0))

    dets = detector.detect_crops(frame, [roi1, roi2])
    assert len(dets) == 1
    assert dets[0].class_name == "Drone"
    assert dets[0].bbox_xyxy == (300.0, 200.0, 340.0, 240.0)


def test_detection_event_json_serialization() -> None:
    event = DetectionEvent(
        timestamp_iso="2026-12-19T12:00:00.000+00:00",
        timestamp_s=12.34567,
        camera_id="cam_left",
        track_id=7,
        class_id=1,
        class_name="Drone",
        confidence=0.87654,
        bbox_xyxy=(100.123, 200.456, 150.789, 250.999),
        center_uv=(125.456, 225.727),
        azimuth_deg=-112.346,
        elevation_deg=14.567,
        hits_in_window=6,
        window_size=10,
        confirmed=True,
        mode="motion_gated",
    )
    parsed = json.loads(event.to_json())
    assert parsed["camera_id"] == "cam_left"
    assert parsed["track_id"] == 7
    assert parsed["confirmed"] is True
    assert parsed["azimuth_deg"] == -112.35
    assert parsed["elevation_deg"] == 14.57
    assert parsed["hits_in_window"] == 6
    assert parsed["window_size"] == 10
