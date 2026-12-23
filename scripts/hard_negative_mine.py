"""Hard Negative Mining script for drone-free sky, cloud, tree, and bird media.

Runs a trained YOLO11 detector (.pt, .onnx, or .ncnn) over drone-free videos or
image directories and automatically saves every false-positive frame alongside
an EMPTY YOLO ``.txt`` label file ready to merge back into fine-tuning data.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2

# Ensure repository root is importable when executed directly as `python scripts/hard_negative_mine.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import ModelConfig, MotionROIConfig, load_config, resolve_target_class_override
from src.detection.detector import Detection, DroneDetector
from src.detection.motion_roi import MotionROIGenerator

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".ts"}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mine hard-negative false-positive frames from drone-free videos or images.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="models/drone_yolo11n_v1.pt",
        help="Path to trained weights (.pt, .onnx, or .ncnn directory).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        required=True,
        help="One or more drone-free video files or image directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/hard_negatives",
        help="Output dataset directory (creates images/, labels/, and manifest.json).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Base YAML config for motion_roi / model defaults.",
    )
    parser.add_argument(
        "--mode",
        choices=("full_frame", "motion_gated"),
        default="full_frame",
        help="Inference mode during mining (full_frame catches static cloud/tree FPs too).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Inference image size (use 960 for full_frame, 320 for motion_gated).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.30,
        help="Confidence threshold above which a Drone (class 1) detection counts as a false positive.",
    )
    parser.add_argument(
        "--target-class",
        dest="target_class",
        type=str,
        default="1",
        help="Class ID/name to mine as false positives (default '1' = Drone; 'all' for any class).",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Process every N-th frame of input videos.",
    )
    parser.add_argument(
        "--min-frame-gap",
        type=int,
        default=15,
        help="Minimum frame gap between saved video false positives to avoid duplicates.",
    )
    parser.add_argument(
        "--max-saves",
        type=int,
        default=500,
        help="Maximum total false-positive frames to save across all sources.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device ('auto', 'cpu', 'cuda:0').",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def _save_hard_negative(
    frame: Any,
    detections: list[Detection],
    source_label: str,
    stem: str,
    frame_idx: int,
    images_dir: Path,
    labels_dir: Path,
) -> dict[str, Any]:
    file_stem = f"{stem}_f{frame_idx:06d}"
    img_path = images_dir / f"{file_stem}.jpg"
    lbl_path = labels_dir / f"{file_stem}.txt"

    cv2.imwrite(str(img_path), frame)
    # Empty YOLO label file explicitly teaches the detector: "no drone present here".
    lbl_path.write_text("", encoding="utf-8")

    return {
        "source": source_label,
        "frame_index": frame_idx,
        "image_path": str(img_path),
        "label_path": str(lbl_path),
        "num_false_positives": len(detections),
        "detections": [
            {
                "class_id": d.class_id,
                "class_name": d.class_name,
                "confidence": round(d.confidence, 4),
                "bbox_xyxy": [round(v, 2) for v in d.bbox_xyxy],
            }
            for d in detections
        ],
    }


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def _build_detector(args: argparse.Namespace, roi_cfg: MotionROIConfig) -> tuple[DroneDetector, MotionROIGenerator | None]:
    target_ids: list[int] = []
    target_names: list[str] = []
    if args.target_class.strip().lower() != "all":
        target_ids, target_names = resolve_target_class_override(args.target_class)

    model_cfg = ModelConfig(
        weights=args.weights,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        iou_threshold=0.45,
        device=args.device,
        target_classes=target_names,
        target_class_ids=target_ids,
        ignored_classes=[],
    )
    detector = DroneDetector(
        model_cfg,
        allow_non_drone_target=(args.target_class.strip().lower() == "all"),
    )
    detector.load()
    roi_gen = MotionROIGenerator(roi_cfg) if args.mode == "motion_gated" else None
    return detector, roi_gen


def _detect(
    detector: DroneDetector,
    roi_gen: MotionROIGenerator | None,
    frame: Any,
    max_rois: int,
) -> list[Detection]:
    if roi_gen is None:
        return detector.detect_frame(frame)
    rois = roi_gen.extract(frame, max_rois=max_rois)
    return detector.detect_crops(frame, rois) if rois else []


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    if args.frame_stride < 1:
        logger.error("--frame-stride must be >= 1")
        return 1
    if args.max_saves < 1:
        logger.error("--max-saves must be >= 1")
        return 1

    app_cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    detector, roi_gen = _build_detector(args, app_cfg.motion_roi)
    manifest: list[dict[str, Any]] = []
    total_inspected = 0

    for raw_src in args.sources:
        if len(manifest) >= args.max_saves:
            break
        src_path = Path(raw_src)
        if not src_path.exists():
            logger.warning("Skipping missing source: %s", src_path)
            continue

        if src_path.is_dir():
            image_files = sorted(
                p for p in src_path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
            )
            logger.info("Mining %d image(s) from %s", len(image_files), src_path)
            for idx, img_path in enumerate(image_files):
                if len(manifest) >= args.max_saves:
                    break
                frame = cv2.imread(str(img_path))
                if frame is None:
                    logger.warning("Failed to read image: %s", img_path)
                    continue
                total_inspected += 1
                dets = detector.detect_frame(frame)
                if dets:
                    manifest.append(
                        _save_hard_negative(
                            frame=frame,
                            detections=dets,
                            source_label=str(img_path),
                            stem=img_path.stem,
                            frame_idx=idx,
                            images_dir=images_dir,
                            labels_dir=labels_dir,
                        )
                    )
            continue

        if src_path.suffix.lower() not in VIDEO_EXTENSIONS:
            logger.warning("Unsupported source type skipped: %s", src_path)
            continue

        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            logger.warning("Failed to open video: %s", src_path)
            continue

        if roi_gen is not None:
            roi_gen.reset()

        frame_idx = 0
        last_saved_idx = -args.min_frame_gap
        logger.info("Mining drone-free video: %s", src_path)

        try:
            while len(manifest) < args.max_saves:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_idx % args.frame_stride == 0:
                    total_inspected += 1
                    dets = _detect(
                        detector=detector,
                        roi_gen=roi_gen,
                        frame=frame,
                        max_rois=app_cfg.processing.max_rois_per_frame,
                    )
                    if dets and (frame_idx - last_saved_idx) >= args.min_frame_gap:
                        manifest.append(
                            _save_hard_negative(
                                frame=frame,
                                detections=dets,
                                source_label=str(src_path),
                                stem=src_path.stem,
                                frame_idx=frame_idx,
                                images_dir=images_dir,
                                labels_dir=labels_dir,
                            )
                        )
                        last_saved_idx = frame_idx
                frame_idx += 1
        finally:
            cap.release()

    manifest_path = output_dir / "manifest.json"
    fp_rate = (len(manifest) / total_inspected * 100.0) if total_inspected > 0 else 0.0
    report = {
        "weights": args.weights,
        "mode": args.mode,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "target_class": args.target_class,
        "total_frames_scanned": total_inspected,
        "total_false_positives_captured": len(manifest),
        "capture_rate_pct": round(fp_rate, 2),
        "images_dir": str(images_dir),
        "labels_dir": str(labels_dir),
        "samples": manifest,
    }
    manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Hard negative mining summary | total_frames_scanned=%d | "
        "false_positives_captured=%d (%.2f%%) | images=%s | labels=%s | manifest=%s",
        total_inspected,
        len(manifest),
        fp_rate,
        images_dir,
        labels_dir,
        manifest_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
