"""Export trained YOLO11 .pt weights to NCNN format for Raspberry Pi ARM CPU.

Examples:
    python scripts/export_ncnn.py --weights models/drone_yolo11n_v1.pt --imgsz 320
    python scripts/export_ncnn.py --weights models/drone_yolo11n_v1.pt --imgsz 320 --verify-dir "drone-detection-new.v5-new-train.yolov8/valid/images"
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export YOLO11 .pt weights to NCNN format optimized for Raspberry Pi.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="models/drone_yolo11n_v1.pt",
        help="Path to trained PyTorch .pt checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional target directory for the exported NCNN folder (defaults to <weights_stem>_ncnn_model next to weights).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="Static export image size (match motion_roi.crop_size=320 or full_frame imgsz).",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 weights (smaller model, faster on ARM NEON with FP16 support like Pi 5).",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Export INT8 quantized NCNN model (requires calibration --data).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Dataset data.yaml path (used when --int8 calibration is enabled).",
    )
    parser.add_argument(
        "--verify-dir",
        type=str,
        default=None,
        help="Optional validation images folder to run .pt vs NCNN parity check on sample images.",
    )
    parser.add_argument(
        "--verify-count",
        type=int,
        default=10,
        help="Number of sample images from --verify-dir to compare during parity check.",
    )
    parser.add_argument(
        "--verify-conf",
        type=float,
        default=0.25,
        help="Confidence threshold used during --verify-dir parity check.",
    )
    parser.add_argument(
        "--drone-class-id",
        type=int,
        default=1,
        help="Class ID representing Drone for parity-check reporting (default: 1).",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a quick CPU latency smoke-test on the exported NCNN directory.",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=20,
        help="Number of timed iterations when --benchmark is enabled.",
    )
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")
    return parser


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        stream=sys.stderr,
    )


def _select_sample_images(verify_dir: Path, count: int) -> list[Path]:
    """Select up to ``count`` images, preferring Drone-prefixed frames when available."""
    all_images = sorted(
        p for p in verify_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_images:
        raise FileNotFoundError(f"No images found in --verify-dir: {verify_dir}")

    drone_images = [p for p in all_images if "DRONE" in p.name.upper()]
    if len(drone_images) >= count:
        return drone_images[:count]
    if drone_images:
        remaining = [p for p in all_images if p not in drone_images]
        return (drone_images + remaining)[:count]
    return all_images[:count]


def _run_parity_check(
    pt_weights: Path,
    ncnn_dir: Path,
    verify_dir: Path,
    imgsz: int,
    count: int,
    conf: float,
    drone_class_id: int,
) -> dict[str, object]:
    """Compare .pt vs NCNN detections (Drone class-1 count and latency) on sample images."""
    from ultralytics import YOLO

    samples = _select_sample_images(verify_dir, max(1, count))
    frames = []
    valid_names = []
    for path in samples:
        img = cv2.imread(str(path))
        if img is not None:
            frames.append(img)
            valid_names.append(path.name)

    if not frames:
        raise RuntimeError(f"Failed to decode any images from --verify-dir: {verify_dir}")

    logger.info(
        "Running .pt vs NCNN parity check on %d sample images from %s (imgsz=%d, conf=%.2f, drone_id=%d)",
        len(frames),
        verify_dir,
        imgsz,
        conf,
        drone_class_id,
    )

    pt_model = YOLO(str(pt_weights), task="detect")
    ncnn_model = YOLO(str(ncnn_dir), task="detect")

    # Warmup both backends on CPU for fair latency comparison
    pt_model.predict(frames[0], imgsz=imgsz, conf=conf, device="cpu", verbose=False)
    ncnn_model.predict(frames[0], imgsz=imgsz, conf=conf, device="cpu", verbose=False)

    pt_total = 0
    ncnn_total = 0
    pt_ms_list: list[float] = []
    ncnn_ms_list: list[float] = []

    for name, frame in zip(valid_names, frames):
        t0 = time.perf_counter()
        pt_res = pt_model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
        pt_ms = (time.perf_counter() - t0) * 1000.0
        pt_cls = [int(c) for c in pt_res.boxes.cls.cpu().tolist()] if len(pt_res.boxes) else []
        pt_drone_cnt = sum(1 for c in pt_cls if c == drone_class_id)

        t1 = time.perf_counter()
        ncnn_res = ncnn_model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0]
        ncnn_ms = (time.perf_counter() - t1) * 1000.0
        ncnn_cls = [int(c) for c in ncnn_res.boxes.cls.cpu().tolist()] if len(ncnn_res.boxes) else []
        ncnn_drone_cnt = sum(1 for c in ncnn_cls if c == drone_class_id)

        pt_total += pt_drone_cnt
        ncnn_total += ncnn_drone_cnt
        pt_ms_list.append(pt_ms)
        ncnn_ms_list.append(ncnn_ms)

        logger.info(
            "  %-48s | PT class-%d=%d (%.1f ms) | NCNN class-%d=%d (%.1f ms)",
            name[:48],
            drone_class_id,
            pt_drone_cnt,
            pt_ms,
            drone_class_id,
            ncnn_drone_cnt,
            ncnn_ms,
        )

    pt_avg_ms = float(np.mean(pt_ms_list))
    ncnn_avg_ms = float(np.mean(ncnn_ms_list))
    speedup = (pt_avg_ms / ncnn_avg_ms) if ncnn_avg_ms > 0 else 0.0
    logger.info(
        "Parity Summary (%d images) | PT Drone(id=%d)=%d avg=%.1f ms | "
        "NCNN Drone(id=%d)=%d avg=%.1f ms | speedup=%.2fx",
        len(frames),
        drone_class_id,
        pt_total,
        pt_avg_ms,
        drone_class_id,
        ncnn_total,
        ncnn_avg_ms,
        speedup,
    )
    return {
        "images_checked": len(frames),
        "pt_drone_detections": pt_total,
        "ncnn_drone_detections": ncnn_total,
        "pt_avg_ms": round(pt_avg_ms, 2),
        "ncnn_avg_ms": round(ncnn_avg_ms, 2),
        "speedup": round(speedup, 2),
    }


def _benchmark_ncnn(exported_path: str, imgsz: int, iters: int) -> None:
    from ultralytics import YOLO

    logger.info("Running NCNN CPU benchmark on %s (imgsz=%d, iters=%d)", exported_path, imgsz, iters)
    model = YOLO(exported_path, task="detect")
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(3):
        model.predict(dummy, imgsz=imgsz, device="cpu", verbose=False)

    latencies_ms: list[float] = []
    for _ in range(max(1, iters)):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=imgsz, device="cpu", verbose=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    logger.info(
        "NCNN CPU Benchmark | mean=%.2f ms | p95=%.2f ms | throughput=%.1f FPS",
        mean_ms,
        p95_ms,
        fps,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        logger.error("Weights file not found: %s", weights_path)
        return 1
    if args.int8 and not args.data:
        logger.error("--data is required when exporting with --int8")
        return 1

    from ultralytics import YOLO

    logger.info(
        "Exporting %s -> NCNN (imgsz=%d, half=%s, int8=%s, batch=1)",
        weights_path,
        args.imgsz,
        args.half,
        args.int8,
    )
    model = YOLO(str(weights_path))
    export_kwargs: dict[str, object] = {
        "format": "ncnn",
        "imgsz": args.imgsz,
        "batch": 1,
        "half": args.half,
        "int8": args.int8,
    }
    if args.data:
        export_kwargs["data"] = args.data

    exported_path = Path(str(model.export(**export_kwargs)))
    if args.output is not None:
        target_path = Path(args.output)
        if exported_path.resolve() != target_path.resolve():
            if target_path.exists():
                shutil.rmtree(target_path)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(exported_path), str(target_path))
            exported_path = target_path

    logger.info("NCNN export completed: %s", exported_path)

    if args.verify_dir:
        verify_path = Path(args.verify_dir)
        if not verify_path.is_dir():
            logger.error("--verify-dir not found or not a directory: %s", verify_path)
            return 1
        _run_parity_check(
            pt_weights=weights_path,
            ncnn_dir=exported_path,
            verify_dir=verify_path,
            imgsz=args.imgsz,
            count=args.verify_count,
            conf=args.verify_conf,
            drone_class_id=args.drone_class_id,
        )

    if args.benchmark:
        _benchmark_ncnn(str(exported_path), imgsz=args.imgsz, iters=args.bench_iters)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
