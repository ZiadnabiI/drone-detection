"""CLI runner supporting ``single`` (webcam/video) and ``multi`` (3-camera) modes.

Examples:
    python -m src.pipeline.runner single --config configs/webcam_dev.yaml --source 0 --target-class 67 --display
    python -m src.pipeline.runner single --config configs/config.yaml --source test.mp4 --mode motion_gated
    python -m src.pipeline.runner multi --config configs/config.yaml --display
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.camera.stream import CameraStream, FramePacket
from src.config import (
    AppConfig,
    CameraConfig,
    load_config,
    parse_source,
    resolve_target_class_override,
)
from src.detection.detector import DroneDetector, nms_xyxy
from src.detection.motion_roi import MotionROI, MotionROIGenerator
from src.detection.tracker import DroneTracker, TrackState
from src.events import DetectionEvent, EventEmitter, build_emitter
from src.geometry.angles import AngleEstimator, AngleResult
from src.pipeline.hud import compose_multi_view, draw_frame_hud

logger = logging.getLogger(__name__)


@dataclass
class CameraPipelineUnit:
    """Isolated per-camera processing state sharing a single YOLO detector instance."""

    camera_cfg: CameraConfig
    stream: CameraStream
    roi_gen: MotionROIGenerator
    tracker: DroneTracker
    angle_estimator: AngleEstimator
    last_seq: int | None = None
    frame_count: int = 0
    fps: float = 0.0
    _fps_t0: float = field(default_factory=time.monotonic)
    _fps_frames: int = 0

    def update_fps(self, now: float) -> float:
        self._fps_frames += 1
        elapsed = now - self._fps_t0
        if elapsed >= 0.5:
            self.fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_t0 = now
        return self.fps


def _apply_target_class_override(config: AppConfig, target_class_spec: str) -> None:
    ids, names = resolve_target_class_override(target_class_spec)
    config.model.target_class_ids = ids
    config.model.target_classes = names
    # Avoid contradicting an explicit CLI override via ignored_classes
    if names:
        overridden = {n.lower() for n in names}
        config.model.ignored_classes = [
            c for c in config.model.ignored_classes if c.lower() not in overridden
        ]
    elif ids:
        # When selecting explicitly by numeric class ID, rely solely on ID allow-list
        config.model.ignored_classes = []


def process_camera_packet(
    unit: CameraPipelineUnit,
    packet: FramePacket,
    detector: DroneDetector,
    config: AppConfig,
    emitter: EventEmitter,
) -> tuple[list[MotionROI], list[TrackState], dict[int, AngleResult]]:
    """Run one frame through detection (full_frame or motion_gated), tracking, angles, and events."""
    frame = packet.frame
    frame_h, frame_w = frame.shape[:2]
    unit.frame_count += 1
    rois: list[MotionROI] = []

    if config.processing.mode == "motion_gated":
        rois = unit.roi_gen.extract(frame, max_rois=config.processing.max_rois_per_frame)
        detections = detector.detect_crops(frame, rois) if rois else []
        sweep = config.processing.full_frame_sweep_interval
        if sweep > 0 and unit.frame_count % sweep == 0:
            full_dets = detector.detect_frame(frame)
            detections = nms_xyxy(
                detections + full_dets, config.model.cross_crop_nms_iou
            )
    else:
        detections = detector.detect_frame(frame)

    tracks = unit.tracker.update(detections, timestamp_s=packet.timestamp_s)

    angles_by_track: dict[int, AngleResult] = {}
    now_iso = DetectionEvent.now_iso()
    for trk in tracks:
        u, v = trk.center_uv
        angle = unit.angle_estimator.estimate(u, v, frame_w, frame_h)
        angles_by_track[trk.track_id] = angle

        should_emit = trk.is_confirmed or config.emitters.emit_unconfirmed
        if should_emit:
            event = DetectionEvent(
                timestamp_iso=now_iso,
                timestamp_s=trk.timestamp_s,
                camera_id=unit.camera_cfg.camera_id,
                track_id=trk.track_id,
                class_id=trk.class_id,
                class_name=trk.class_name,
                confidence=trk.confidence,
                bbox_xyxy=trk.bbox_xyxy,
                center_uv=(u, v),
                azimuth_deg=angle.azimuth_deg,
                elevation_deg=angle.elevation_deg,
                hits_in_window=trk.hits_in_window,
                window_size=trk.window_size,
                confirmed=trk.is_confirmed,
                mode=config.processing.mode,
            )
            emitter.emit(event)

    unit.update_fps(time.monotonic())
    return rois, tracks, angles_by_track


def _create_unit(cam_cfg: CameraConfig, config: AppConfig) -> CameraPipelineUnit:
    return CameraPipelineUnit(
        camera_cfg=cam_cfg,
        stream=CameraStream(cam_cfg),
        roi_gen=MotionROIGenerator(config.motion_roi),
        tracker=DroneTracker(config.tracker, ignored_classes=config.model.ignored_classes),
        angle_estimator=AngleEstimator(cam_cfg),
    )


def run_pipeline(
    config: AppConfig,
    command: str,
    max_frames: int | None = None,
    save_video: str | None = None,
    allow_non_drone_target: bool = False,
) -> int:
    """Execute the single- or multi-camera detection pipeline until EOF, quit, or SIGINT."""
    if command == "single":
        camera_cfgs = [config.camera]
    elif command == "multi":
        camera_cfgs = list(config.cameras)
        if not camera_cfgs:
            raise ValueError("No cameras configured under 'cameras:' for multi mode")
    else:
        raise ValueError(f"Unknown pipeline command: {command!r}")

    detector = DroneDetector(
        config.model,
        allow_non_drone_target=allow_non_drone_target,
    )
    detector.load()

    emitter = build_emitter(config.emitters)
    units = [_create_unit(cam_cfg, config) for cam_cfg in camera_cfgs]

    stop_requested = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stop_requested
        logger.info("Received signal %d; shutting down gracefully...", signum)
        stop_requested = True

    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)
    writer: cv2.VideoWriter | None = None
    last_panels: dict[str, np.ndarray] = {}
    last_confirmed_points: dict[str, list[tuple[str, int, float]]] = {}
    total_processed = 0

    try:
        for unit in units:
            unit.stream.start()

        logger.info(
            "Pipeline started: command=%s mode=%s weights=%s cameras=%s display=%s",
            command,
            config.processing.mode,
            config.model.weights,
            [u.camera_cfg.camera_id for u in units],
            config.display.enabled,
        )

        while not stop_requested:
            got_any_frame = False
            display_dirty = False

            for unit in units:
                timeout_s = 0.05 if len(units) == 1 else 0.005
                packet = unit.stream.read(last_seq=unit.last_seq, timeout_s=timeout_s)
                if packet is None:
                    continue

                unit.last_seq = packet.sequence_id
                got_any_frame = True
                total_processed += 1

                rois, tracks, angles = process_camera_packet(
                    unit=unit,
                    packet=packet,
                    detector=detector,
                    config=config,
                    emitter=emitter,
                )

                if config.display.enabled or save_video:
                    panel = draw_frame_hud(
                        frame=packet.frame,
                        camera_id=unit.camera_cfg.camera_id,
                        mode=config.processing.mode,
                        fps=unit.fps,
                        rois=rois,
                        tracks=tracks,
                        angles_by_track=angles,
                        display_cfg=config.display,
                        sky_mask=config.motion_roi.sky_mask,
                        confirm_k=config.tracker.confirm_k,
                    )
                    last_panels[unit.camera_cfg.camera_id] = panel
                    last_confirmed_points[unit.camera_cfg.camera_id] = [
                        (unit.camera_cfg.camera_id, t.track_id, angles[t.track_id].azimuth_deg)
                        for t in tracks
                        if t.is_confirmed and t.track_id in angles
                    ]
                    display_dirty = True

                if max_frames is not None and total_processed >= max_frames:
                    stop_requested = True
                    break

            if display_dirty and last_panels:
                ordered_panels = [
                    last_panels[u.camera_cfg.camera_id]
                    for u in units
                    if u.camera_cfg.camera_id in last_panels
                ]
                if command == "multi" and len(ordered_panels) > 1:
                    all_points = [
                        pt
                        for u in units
                        for pt in last_confirmed_points.get(u.camera_cfg.camera_id, [])
                    ]
                    view = compose_multi_view(
                        panels=ordered_panels,
                        cameras=camera_cfgs,
                        confirmed_points=all_points,
                        show_polar_radar=config.display.show_polar_radar,
                    )
                else:
                    view = ordered_panels[0]

                if save_video:
                    if writer is None:
                        out_path = Path(save_video)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        vh, vw = view.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        out_fps = max(1.0, config.camera.fps)
                        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (vw, vh))
                        logger.info("Recording annotated HUD video to %s (%dx%d)", out_path, vw, vh)
                    writer.write(view)

                if config.display.enabled:
                    try:
                        cv2.imshow(config.display.window_name, view)
                        key = cv2.waitKey(1) & 0xFF
                    except cv2.error as exc:
                        logger.error(
                            "OpenCV GUI display unavailable (%s). Reinstall full opencv-python "
                            "(remove opencv-python-headless) or run with --no-display.",
                            exc,
                        )
                        config.display.enabled = False
                        continue
                    if key in (ord("q"), 27):
                        logger.info("Quit key pressed; exiting pipeline")
                        stop_requested = True

            if not got_any_frame:
                if all(u.stream.is_ended for u in units):
                    logger.info("All camera streams ended; exiting cleanly")
                    break
                time.sleep(0.005)

    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        for unit in units:
            unit.stream.stop()
        if writer is not None:
            writer.release()
        if config.display.enabled:
            try:
                cv2.destroyAllWindows()
            except cv2.error as exc:
                logger.warning("Failed to destroy OpenCV windows: %s", exc)
        emitter.close()

    logger.info("Pipeline finished after processing %d frame(s)", total_processed)
    return 0


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Override model weights path (.pt, .onnx, or .ncnn directory).",
    )
    parser.add_argument(
        "--mode",
        choices=("motion_gated", "full_frame"),
        default=None,
        help="Override processing mode for accuracy vs FPS benchmarking.",
    )
    parser.add_argument(
        "--target-class",
        dest="target_class",
        type=str,
        default=None,
        help="Override target class by ID (e.g., 67 for COCO cell phone) or name (e.g., drone).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Override YOLO inference image size.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Override raw detector confidence threshold.",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        default=None,
        help="Enable debug HUD overlay window.",
    )
    parser.add_argument(
        "--no-display",
        dest="display",
        action="store_false",
        help="Disable debug HUD overlay window even if enabled in config.",
    )
    parser.add_argument(
        "--no-stdout-events",
        action="store_true",
        help="Suppress JSON detection events on stdout.",
    )
    parser.add_argument(
        "--udp-host",
        type=str,
        default=None,
        help="Enable UDP JSON event emitter targeting HOST.",
    )
    parser.add_argument(
        "--udp-port",
        type=int,
        default=None,
        help="UDP destination port (default: config value or 5005).",
    )
    parser.add_argument(
        "--serial-port",
        type=str,
        default=None,
        help="Enable Serial JSON event emitter on PORT (e.g. /dev/ttyUSB0 or COM3).",
    )
    parser.add_argument(
        "--serial-baud",
        type=int,
        default=None,
        help="Serial baudrate override.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop automatically after processing N frames total.",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Loop offline video files continuously.",
    )
    parser.add_argument(
        "--pace-fps",
        action="store_true",
        help="Pace offline video files to their native FPS.",
    )
    parser.add_argument(
        "--save-video",
        type=str,
        default=None,
        help="Optional output path to record annotated HUD video (.mp4).",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="Logging verbosity (logged to stderr so stdout stays pure JSON).",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline.runner",
        description="Drone Object Detection CV Pipeline (single & 3-camera multi mode).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    single_parser = subparsers.add_parser(
        "single",
        help="Run detection, tracking, confirmation, and angles on 1 video or webcam.",
    )
    _add_common_args(single_parser)
    single_parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Camera index (e.g. 0, using CAP_DSHOW on Windows), video path, or RTSP URL.",
    )

    multi_parser = subparsers.add_parser(
        "multi",
        help="Run 3-camera simultaneous detection (-100, 0, +100 deg azimuth = 300 deg).",
    )
    _add_common_args(multi_parser)
    multi_parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Optional override sources matching cameras order (e.g. --sources 0 1 2).",
    )

    return parser


def _apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> None:
    if args.weights is not None:
        config.model.weights = args.weights
    if args.mode is not None:
        config.processing.mode = args.mode
    if args.target_class is not None:
        _apply_target_class_override(config, args.target_class)
    if args.imgsz is not None:
        config.model.imgsz = args.imgsz
    if args.conf is not None:
        config.model.conf_threshold = args.conf
    if args.display is not None:
        config.display.enabled = args.display
    if args.no_stdout_events:
        config.emitters.stdout = False
    if args.udp_host is not None:
        config.emitters.udp.enabled = True
        config.emitters.udp.host = args.udp_host
    if args.udp_port is not None:
        config.emitters.udp.port = args.udp_port
    if args.serial_port is not None:
        config.emitters.serial.enabled = True
        config.emitters.serial.port = args.serial_port
    if args.serial_baud is not None:
        config.emitters.serial.baudrate = args.serial_baud

    if args.command == "single":
        if args.source is not None:
            config.camera.source = parse_source(args.source)
        if args.loop:
            config.camera.loop_video = True
        if args.pace_fps:
            config.camera.pace_video_to_fps = True
    elif args.command == "multi":
        if args.sources is not None:
            if len(args.sources) != len(config.cameras):
                raise ValueError(
                    f"--sources provided {len(args.sources)} items, "
                    f"expected {len(config.cameras)} matching config.cameras"
                )
            for cam_cfg, raw_src in zip(config.cameras, args.sources):
                cam_cfg.source = parse_source(raw_src)
        if args.loop:
            for cam_cfg in config.cameras:
                cam_cfg.loop_video = True
        if args.pace_fps:
            for cam_cfg in config.cameras:
                cam_cfg.pace_video_to_fps = True


def _configure_logging(level: str) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    config = load_config(args.config)
    _apply_cli_overrides(config, args)
    return run_pipeline(
        config=config,
        command=args.command,
        max_frames=args.max_frames,
        save_video=args.save_video,
        allow_non_drone_target=args.target_class is not None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
