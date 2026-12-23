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
    assert prod.model.weights == "models/drone_yolo11n_v1.pt"
    assert prod.model.target_class_ids == [1]
    assert len(prod.cameras) == 3
    assert [c.center_azimuth_deg for c in prod.cameras] == [-100.0, 0.0, 100.0]
    assert all(c.hfov_deg == 100.0 for c in prod.cameras)

    webcam = load_config(REPO_ROOT / "configs" / "webcam_dev.yaml")
    assert webcam.processing.mode == "full_frame"
    assert webcam.motion_roi.sky_mask.enabled is False
    assert webcam.camera.source == 0
    assert webcam.camera.hfov_deg == 65.0
    assert webcam.camera.center_azimuth_deg == 0.0
    assert webcam.model.weights == "models/drone_yolo11n_v1.pt"
    assert webcam.model.target_class_ids == [1]

    pi4 = load_config(REPO_ROOT / "configs" / "pi4.yaml")
    assert pi4.processing.mode == "motion_gated"
    assert pi4.processing.max_rois_per_frame == 2
    assert pi4.model.backend == "ncnn"
    assert pi4.model.weights == "models/drone_yolo11n_v1_ncnn_model"
    assert pi4.model.imgsz == 320
    assert pi4.model.threads == 4
    assert pi4.model.target_class_ids == [1]
    assert pi4.tracker.confirm_k == 4
    assert pi4.tracker.window_n == 6
    assert pi4.display.enabled is False
    assert len(pi4.cameras) == 3
    assert [c.source_type for c in pi4.cameras] == ["usb", "picamera2", "usb"]
    assert [c.center_azimuth_deg for c in pi4.cameras] == [-100.0, 0.0, 100.0]
    assert all(c.hfov_deg == 100.0 for c in pi4.cameras)
    assert pi4.cameras[0].fps == 15.0 and pi4.cameras[0].fourcc == "MJPG"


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


def test_airplane_and_helicopter_filtered_out_and_drone_confirms(caplog: object) -> None:
    import logging
    from src.config import TrackerConfig
    from src.detection.tracker import DroneTracker

    class _ThreeClassModel:
        names = {0: "AirPlane", 1: "Drone", 2: "Helicopter"}

        def predict(self, **_kwargs: object) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    boxes=_FakeBoxes(
                        [
                            ([10, 10, 60, 60], 0.96, 0),      # AirPlane (must be ignored)
                            ([200, 100, 240, 140], 0.88, 1),  # Drone (must confirm)
                            ([400, 200, 460, 260], 0.94, 2),  # Helicopter (must be ignored)
                        ]
                    )
                )
            ]

    cfg = ModelConfig(weights="models/drone_yolo11n_v1.pt", imgsz=320, target_classes=[1])
    detector = DroneDetector(cfg, model=_ThreeClassModel())
    tracker = DroneTracker(
        TrackerConfig(window_n=6, confirm_k=4, confirm_conf_threshold=0.30),
        ignored_classes=[],
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # First 3 frames: only Drone (class 1) is tracked, not yet confirmed
    for i in range(3):
        dets = detector.detect_frame(frame)
        assert [d.class_id for d in dets] == [1]
        tracks = tracker.update(dets, timestamp_s=i * 0.05)
        assert len(tracks) == 1
        assert tracks[0].class_id == 1
        assert tracks[0].class_name == "Drone"
        assert tracks[0].is_confirmed is False

    # 4th frame: Drone (class 1) reaches CONFIRMED (4/6)
    dets = detector.detect_frame(frame)
    tracks = tracker.update(dets, timestamp_s=0.15)
    assert len(tracks) == 1
    assert tracks[0].class_id == 1
    assert tracks[0].is_confirmed is True
    assert tracks[0].hits_in_window == 4

    # Startup validation warns when target_classes points at non-drone class 0 (AirPlane)
    bad_cfg = ModelConfig(weights="models/drone_yolo11n_v1.pt", imgsz=320, target_classes=[0])
    with caplog.at_level(logging.WARNING):  # type: ignore[attr-defined]
        DroneDetector(bad_cfg, model=_ThreeClassModel(), allow_non_drone_target=False)
    assert any("AirPlane" in rec.message and "drone" in rec.message.lower() for rec in caplog.records)  # type: ignore[attr-defined]

    # Explicit CLI override suppresses the warning
    caplog.clear()  # type: ignore[attr-defined]
    with caplog.at_level(logging.WARNING):  # type: ignore[attr-defined]
        DroneDetector(bad_cfg, model=_ThreeClassModel(), allow_non_drone_target=True)
    assert caplog.records == []  # type: ignore[attr-defined]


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
