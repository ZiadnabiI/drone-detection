"""Export trained YOLO11 .pt weights to NCNN format for Raspberry Pi ARM CPU.

Examples:
    python scripts/export_ncnn.py --weights runs/train/drone_yolo11/weights/best.pt --imgsz 320
    python scripts/export_ncnn.py --weights best.pt --imgsz 320 --half --benchmark
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export YOLO11 .pt weights to NCNN format optimized for Raspberry Pi.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to trained PyTorch .pt checkpoint.",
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


def _benchmark_ncnn(exported_path: str, imgsz: int, iters: int) -> None:
    from ultralytics import YOLO

    logger.info("Running NCNN CPU benchmark on %s (imgsz=%d, iters=%d)", exported_path, imgsz, iters)
    model = YOLO(exported_path, task="detect")
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)

    # Warmup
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

    exported = str(model.export(**export_kwargs))
    logger.info("NCNN export completed: %s", exported)

    if args.benchmark:
        _benchmark_ncnn(exported, imgsz=args.imgsz, iters=args.bench_iters)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
