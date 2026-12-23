"""Ultralytics YOLO11 detector wrapper supporting .pt, .onnx, and .ncnn backends."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.config import ModelConfig
from src.detection.motion_roi import MotionROI

logger = logging.getLogger(__name__)

ModelBackend = Literal["pt", "onnx", "ncnn"]


@dataclass(frozen=True, slots=True)
class Detection:
    """Single object detection in full-frame pixel coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

    @property
    def center_uv(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])


def detect_backend(weights_path: str | Path) -> ModelBackend:
    """Infer YOLO model backend from weights path or directory name."""
    raw = str(weights_path).rstrip("/\\")
    path = Path(raw)
    suffix = path.suffix.lower()
    name_lower = path.name.lower()

    if suffix == ".pt":
        return "pt"
    if suffix == ".onnx":
        return "onnx"
    if suffix == ".ncnn" or name_lower.endswith("_ncnn_model"):
        return "ncnn"
    if path.is_dir():
        if any(path.glob("*.ncnn.param")) or any(path.glob("*.param")):
            return "ncnn"
    raise ValueError(
        f"Unsupported model backend for {weights_path!r}. "
        "Expected .pt, .onnx, or .ncnn / *_ncnn_model directory."
    )


def nms_xyxy(
    detections: list[Detection], iou_threshold: float
) -> list[Detection]:
    """Class-aware Non-Maximum Suppression on full-frame Detection objects."""
    if len(detections) <= 1:
        return detections

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    boxes = np.array([d.bbox_xyxy for d in ordered], dtype=np.float32)
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )
    suppressed = np.zeros(len(ordered), dtype=bool)

    for i in range(len(ordered)):
        if suppressed[i]:
            continue
        det_i = ordered[i]
        kept.append(det_i)
        bx1, by1, bx2, by2 = boxes[i]
        area_i = areas[i]
        for j in range(i + 1, len(ordered)):
            if suppressed[j] or ordered[j].class_id != det_i.class_id:
                continue
            ix1 = max(bx1, boxes[j, 0])
            iy1 = max(by1, boxes[j, 1])
            ix2 = min(bx2, boxes[j, 2])
            iy2 = min(by2, boxes[j, 3])
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih
            if inter <= 0.0:
                continue
            union = area_i + areas[j] - inter
            iou = inter / union if union > 0.0 else 0.0
            if iou >= iou_threshold:
                suppressed[j] = True

    return kept


class DroneDetector:
    """Unified Ultralytics YOLO11 detector supporting full-frame and ROI-crop inference."""

    def __init__(
        self,
        config: ModelConfig,
        model: Any | None = None,
        allow_non_drone_target: bool = False,
    ) -> None:
        self.config = config
        self.allow_non_drone_target = allow_non_drone_target
        if config.backend != "auto":
            self.backend: ModelBackend = config.backend  # type: ignore[assignment]
        else:
            self.backend = detect_backend(config.weights)
        self.device: str = self._resolve_device(config.device, self.backend)
        self._model: Any = model
        self._names: dict[int, str] = {}
        self._target_ids = set(config.target_class_ids)
        self._target_names = {
            str(name).strip().lower() for name in config.target_classes
        }
        self._ignored_names = {name.strip().lower() for name in config.ignored_classes}

        if config.threads is not None:
            self._configure_threads(config.threads)

        if self._model is not None:
            self._names = self._extract_names(self._model)
            self._validate_target_classes()

    @staticmethod
    def _configure_threads(threads: int) -> None:
        os.environ.setdefault("OMP_NUM_THREADS", str(threads))
        try:
            import cv2

            cv2.setNumThreads(threads)
        except Exception:
            pass
        try:
            import torch

            torch.set_num_threads(threads)
        except Exception:
            pass
        logger.info("Configured CPU inference thread count=%d", threads)

    def _validate_target_classes(self) -> None:
        """Warn if configured target classes do not match a 'drone' label in model.names."""
        if self.allow_non_drone_target or not self._names:
            return

        for cid in sorted(self._target_ids):
            cls_name = self._names.get(cid)
            if cls_name is None:
                logger.warning(
                    "Target class ID %d does not exist in model.names=%s! "
                    "Pass --target-class explicitly if this is intentional.",
                    cid,
                    self._names,
                )
            elif "drone" not in cls_name.lower():
                logger.warning(
                    "Target class ID %d maps to %r (does not contain 'drone') in model.names=%s! "
                    "Check target_classes in config or pass --target-class for proxy testing.",
                    cid,
                    cls_name,
                    self._names,
                )

        if not self._target_ids:
            for tname in sorted(self._target_names):
                if "drone" not in tname:
                    logger.warning(
                        "Target class name %r does not contain 'drone' (model.names=%s). "
                        "Pass --target-class explicitly if this is intentional proxy testing.",
                        tname,
                        self._names,
                    )

    @staticmethod
    def _resolve_device(requested: str, backend: ModelBackend) -> str:
        req = requested.strip().lower()
        if req != "auto":
            return requested
        if backend == "ncnn":
            return "cpu"
        if backend == "onnx":
            return "cpu"
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @staticmethod
    def _extract_names(model: Any) -> dict[int, str]:
        raw_names = getattr(model, "names", None)
        if isinstance(raw_names, dict):
            return {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, list):
            return {idx: str(name) for idx, name in enumerate(raw_names)}
        return {}

    def load(self) -> None:
        """Lazily load the Ultralytics YOLO model (keeps CLI --help fast)."""
        if self._model is not None:
            return

        from ultralytics import YOLO

        logger.info(
            "Loading YOLO model weights=%s backend=%s device=%s imgsz=%d",
            self.config.weights,
            self.backend,
            self.device,
            self.config.imgsz,
        )
        self._model = YOLO(self.config.weights, task="detect")
        self._names = self._extract_names(self._model)
        if self._names:
            logger.info("Loaded model classes: %s", self._names)
        self._validate_target_classes()

    @property
    def class_names(self) -> dict[int, str]:
        return dict(self._names)

    def _keep_class(self, class_id: int, class_name: str) -> bool:
        name_lower = class_name.strip().lower()
        if self._target_ids:
            return class_id in self._target_ids
        if self._target_names:
            return name_lower in self._target_names
        if name_lower in self._ignored_names:
            return False
        return True

    def _predict_raw(self, source: np.ndarray | list[np.ndarray]) -> list[Any]:
        self.load()
        predict_kwargs: dict[str, Any] = {
            "source": source,
            "imgsz": self.config.imgsz,
            "conf": self.config.conf_threshold,
            "iou": self.config.iou_threshold,
            "device": self.device,
            "verbose": False,
        }
        if self.config.half and self.backend == "pt" and "cuda" in self.device.lower():
            predict_kwargs["half"] = True
        if self._target_ids:
            predict_kwargs["classes"] = sorted(self._target_ids)
        return list(self._model.predict(**predict_kwargs))

    def _parse_result(
        self,
        result: Any,
        offset_x: int = 0,
        offset_y: int = 0,
        frame_shape: tuple[int, int] | None = None,
    ) -> list[Detection]:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        names = self._names or self._extract_names(result)
        xyxy_arr = np.asarray(boxes.xyxy.cpu() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy)
        conf_arr = np.asarray(boxes.conf.cpu() if hasattr(boxes.conf, "cpu") else boxes.conf)
        cls_arr = np.asarray(boxes.cls.cpu() if hasattr(boxes.cls, "cpu") else boxes.cls)

        frame_h, frame_w = frame_shape if frame_shape is not None else (0, 0)
        detections: list[Detection] = []

        for box, conf, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
            class_id = int(cls_val)
            class_name = names.get(class_id, str(class_id))
            if not self._keep_class(class_id, class_name):
                continue

            x1 = float(box[0]) + offset_x
            y1 = float(box[1]) + offset_y
            x2 = float(box[2]) + offset_x
            y2 = float(box[3]) + offset_y

            if frame_shape is not None:
                x1 = float(np.clip(x1, 0.0, frame_w))
                y1 = float(np.clip(y1, 0.0, frame_h))
                x2 = float(np.clip(x2, 0.0, frame_w))
                y2 = float(np.clip(y2, 0.0, frame_h))

            if x2 <= x1 or y2 <= y1:
                continue

            detections.append(
                Detection(
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=class_id,
                    class_name=class_name,
                )
            )
        return detections

    def detect_frame(self, frame: np.ndarray) -> list[Detection]:
        """Run full-frame inference and return filtered detections."""
        frame_h, frame_w = frame.shape[:2]
        results = self._predict_raw(frame)
        if not results:
            return []
        return self._parse_result(results[0], frame_shape=(frame_h, frame_w))

    def detect_crops(
        self, frame: np.ndarray, rois: list[MotionROI]
    ) -> list[Detection]:
        """Run YOLO inference on high-res motion ROI crops and remap to full frame."""
        if not rois:
            return []

        frame_h, frame_w = frame.shape[:2]
        crops: list[np.ndarray] = []
        valid_rois: list[MotionROI] = []
        for roi in rois:
            x1 = max(0, min(frame_w, roi.x1))
            y1 = max(0, min(frame_h, roi.y1))
            x2 = max(0, min(frame_w, roi.x2))
            y2 = max(0, min(frame_h, roi.y2))
            if x2 <= x1 or y2 <= y1:
                continue
            crops.append(frame[y1:y2, x1:x2])
            valid_rois.append(roi)

        if not crops:
            return []

        # NCNN exports are typically fixed at batch=1; fall back cleanly if batching fails.
        if self.backend == "ncnn" and len(crops) > 1:
            results = []
            for crop in crops:
                results.extend(self._predict_raw(crop))
        else:
            try:
                results = self._predict_raw(crops)
            except Exception as exc:
                logger.warning(
                    "Batched crop inference failed (%s); falling back to sequential crops",
                    exc,
                )
                results = []
                for crop in crops:
                    results.extend(self._predict_raw(crop))

        remapped: list[Detection] = []
        for roi, result in zip(valid_rois, results):
            remapped.extend(
                self._parse_result(
                    result,
                    offset_x=roi.x1,
                    offset_y=roi.y1,
                    frame_shape=(frame_h, frame_w),
                )
            )

        return nms_xyxy(remapped, self.config.cross_crop_nms_iou)
