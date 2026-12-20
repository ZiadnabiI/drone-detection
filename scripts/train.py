"""YOLO11 training script tuned for small/distant aerial drone detection.

Key small-object defaults:
- imgsz=960 to preserve tiny drone pixel footprint
- flipud=0.0 (drones rarely fly inverted against sky/horizon)
- mosaic=1.0 with close_mosaic=15 for crisp final-epoch localization
- HSV, scale, and mild translation/rotation augmentations

Logs Recall, Precision, mAP50, mAP50-95, and Precision@mAP50 summary to stderr
and writes ``metrics_summary.json`` into the training output directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train YOLO11 tuned for small aerial drone object detection.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="drone-detection-new.v5-new-train.yolov8/data.yaml",
        help="Path to YOLO dataset data.yaml.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Base YOLO11 checkpoint (e.g., yolo11n.pt, yolo11s.pt, or resume best.pt).",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Training/validation image size (960 recommended for small drones).",
    )
    parser.add_argument("--batch", type=int, default=8, help="Batch size (-1 for autobatch).")
    parser.add_argument("--device", type=str, default="0", help="Device ('0', 'cpu', etc.).")
    parser.add_argument(
        "--workers",
        type=int,
        default=0 if sys.platform.startswith("win") else 4,
        help="Dataloader worker count (defaults to 0 on Windows to avoid CUDA spawn WinError 1455).",
    )
    parser.add_argument("--patience", type=int, default=25, help="Early stopping patience.")
    parser.add_argument(
        "--flipud",
        type=float,
        default=0.0,
        help="Vertical flip probability (keep 0.0 for upright aerial scenes).",
    )
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability.")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic augmentation probability.")
    parser.add_argument(
        "--close-mosaic",
        type=int,
        default=15,
        help="Disable mosaic augmentation for the last N epochs.",
    )
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV hue augmentation fraction.")
    parser.add_argument("--hsv-s", type=float, default=0.7, help="HSV saturation augmentation fraction.")
    parser.add_argument("--hsv-v", type=float, default=0.4, help="HSV value augmentation fraction.")
    parser.add_argument("--scale", type=float, default=0.6, help="Image scale augmentation gain.")
    parser.add_argument("--translate", type=float, default=0.1, help="Image translation fraction.")
    parser.add_argument("--degrees", type=float, default=5.0, help="Rotation augmentation (+/- deg).")
    parser.add_argument("--mixup", type=float, default=0.05, help="MixUp probability.")
    parser.add_argument("--copy-paste", type=float, default=0.1, help="Copy-paste probability.")
    parser.add_argument("--project", type=str, default="runs/train", help="Output project directory.")
    parser.add_argument("--name", type=str, default="drone_yolo11", help="Run subdirectory name.")
    parser.add_argument("--cache", action="store_true", help="Cache dataset images in RAM.")
    parser.add_argument("--resume", action="store_true", help="Resume training from --model checkpoint.")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def _extract_metrics(val_results: Any, class_names: dict[int, str]) -> dict[str, Any]:
    results_dict = getattr(val_results, "results_dict", {}) or {}
    precision = float(results_dict.get("metrics/precision(B)", 0.0))
    recall = float(results_dict.get("metrics/recall(B)", 0.0))
    map50 = float(results_dict.get("metrics/mAP50(B)", 0.0))
    map50_95 = float(results_dict.get("metrics/mAP50-95(B)", 0.0))

    # Mean precision at the mAP50 operating point (IoU=0.50) alongside overall P/R/mAP50.
    per_class: dict[str, dict[str, float]] = {}
    box_metrics = getattr(val_results, "box", None)
    if box_metrics is not None:
        ap_class_index = getattr(box_metrics, "ap_class_index", [])
        p_arr = getattr(box_metrics, "p", [])
        r_arr = getattr(box_metrics, "r", [])
        ap50_arr = getattr(box_metrics, "ap50", [])
        for idx, cls_idx in enumerate(ap_class_index):
            cls_name = class_names.get(int(cls_idx), str(int(cls_idx)))
            per_class[cls_name] = {
                "precision": float(p_arr[idx]) if idx < len(p_arr) else 0.0,
                "recall": float(r_arr[idx]) if idx < len(r_arr) else 0.0,
                "mAP50": float(ap50_arr[idx]) if idx < len(ap50_arr) else 0.0,
            }

    return {
        "precision": round(precision, 5),
        "recall": round(recall, 5),
        "mAP50": round(map50, 5),
        "mAP50_95": round(map50_95, 5),
        "precision_at_mAP50": round(precision, 5),
        "per_class": per_class,
    }


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    data_path = Path(args.data)
    if not data_path.is_file():
        logger.error("Dataset config not found: %s", data_path)
        return 1

    from ultralytics import YOLO

    logger.info(
        "Starting YOLO11 training: model=%s data=%s imgsz=%d epochs=%d batch=%d "
        "flipud=%.2f mosaic=%.2f close_mosaic=%d",
        args.model,
        data_path,
        args.imgsz,
        args.epochs,
        args.batch,
        args.flipud,
        args.mosaic,
        args.close_mosaic,
    )

    model = YOLO(args.model)
    train_results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        patience=args.patience,
        flipud=args.flipud,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        scale=args.scale,
        translate=args.translate,
        degrees=args.degrees,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        project=args.project,
        name=args.name,
        cache=args.cache,
        resume=args.resume,
    )

    save_dir = Path(getattr(train_results, "save_dir", Path(args.project) / args.name))
    best_weights = save_dir / "weights" / "best.pt"
    eval_model = YOLO(str(best_weights)) if best_weights.is_file() else model

    logger.info("Evaluating best checkpoint on validation split: %s", best_weights)
    val_results = eval_model.val(
        data=str(data_path),
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
    )
    raw_names = getattr(eval_model, "names", {}) or {}
    class_names = (
        {int(k): str(v) for k, v in raw_names.items()}
        if isinstance(raw_names, dict)
        else {idx: str(name) for idx, name in enumerate(raw_names)}
    )

    summary = _extract_metrics(val_results, class_names)
    summary["best_weights"] = str(best_weights)
    summary["imgsz"] = args.imgsz
    summary["epochs"] = args.epochs

    logger.info(
        "Validation Summary | Recall=%.4f | Precision@mAP50=%.4f | mAP50=%.4f | mAP50-95=%.4f",
        summary["recall"],
        summary["precision_at_mAP50"],
        summary["mAP50"],
        summary["mAP50_95"],
    )
    for cls_name, metrics in summary["per_class"].items():
        logger.info(
            "  Class %-12s | R=%.4f | P=%.4f | mAP50=%.4f",
            cls_name,
            metrics["recall"],
            metrics["precision"],
            metrics["mAP50"],
        )

    summary_path = save_dir / "metrics_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved metrics summary to %s", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
