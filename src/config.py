"""Typed configuration dataclasses, YAML loader, and CLI override helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

ProcessingMode = Literal["motion_gated", "full_frame"]
MotionMethod = Literal["mog2", "absdiff"]
CameraBackend = Literal["auto", "dshow", "v4l2", "ffmpeg", "default"]
CameraSourceType = Literal["auto", "usb", "picamera2", "file", "rtsp"]
ModelBackendSetting = Literal["auto", "pt", "onnx", "ncnn"]

VALID_PROCESSING_MODES: tuple[str, ...] = ("motion_gated", "full_frame")
VALID_MOTION_METHODS: tuple[str, ...] = ("mog2", "absdiff")
VALID_CAMERA_BACKENDS: tuple[str, ...] = ("auto", "dshow", "v4l2", "ffmpeg", "default")
VALID_CAMERA_SOURCE_TYPES: tuple[str, ...] = ("auto", "usb", "picamera2", "file", "rtsp")
VALID_MODEL_BACKENDS: tuple[str, ...] = ("auto", "pt", "onnx", "ncnn")


@dataclass(slots=True)
class ProcessingConfig:
    """Pipeline execution mode settings."""

    mode: ProcessingMode = "motion_gated"
    full_frame_sweep_interval: int = 0
    max_rois_per_frame: int = 6

    def __post_init__(self) -> None:
        if self.mode not in VALID_PROCESSING_MODES:
            raise ValueError(
                f"processing.mode must be one of {VALID_PROCESSING_MODES}, got {self.mode!r}"
            )
        if self.full_frame_sweep_interval < 0:
            raise ValueError("processing.full_frame_sweep_interval must be >= 0")
        if self.max_rois_per_frame < 1:
            raise ValueError("processing.max_rois_per_frame must be >= 1")


def _split_target_classes(
    raw_classes: list[int | str],
    raw_class_ids: list[int],
) -> tuple[list[int], list[str]]:
    """Normalize mixed int/str target_classes entries into (class_ids, class_names)."""
    ids: list[int] = [int(cid) for cid in raw_class_ids]
    names: list[str] = []
    for item in raw_classes:
        if isinstance(item, bool):
            raise ValueError(f"Invalid target class entry: {item!r}")
        if isinstance(item, int):
            if item < 0:
                raise ValueError(f"Target class ID must be non-negative, got {item}")
            if item not in ids:
                ids.append(item)
        else:
            cleaned = str(item).strip().lower()
            if not cleaned:
                continue
            if cleaned.isdigit():
                cid = int(cleaned)
                if cid not in ids:
                    ids.append(cid)
            else:
                names.append(cleaned)
    return ids, names


@dataclass(slots=True)
class ModelConfig:
    """YOLO11 detector settings supporting .pt, .onnx, and .ncnn backends."""

    weights: str = "models/drone_yolo11n_v1.pt"
    backend: ModelBackendSetting = "auto"
    imgsz: int = 320
    conf_threshold: float = 0.15
    iou_threshold: float = 0.45
    device: str = "auto"
    half: bool = False
    threads: int | None = None
    target_classes: list[int | str] = field(default_factory=lambda: [1])
    target_class_ids: list[int] = field(default_factory=list)
    ignored_classes: list[str] = field(default_factory=list)
    cross_crop_nms_iou: float = 0.45

    def __post_init__(self) -> None:
        self.backend = str(self.backend).strip().lower()  # type: ignore[assignment]
        if self.backend not in VALID_MODEL_BACKENDS:
            raise ValueError(
                f"model.backend must be one of {VALID_MODEL_BACKENDS}, got {self.backend!r}"
            )
        if self.imgsz < 32:
            raise ValueError(f"model.imgsz must be >= 32, got {self.imgsz}")
        if not (0.0 < self.conf_threshold <= 1.0):
            raise ValueError(
                f"model.conf_threshold must be in (0, 1], got {self.conf_threshold}"
            )
        if not (0.0 < self.iou_threshold <= 1.0):
            raise ValueError(
                f"model.iou_threshold must be in (0, 1], got {self.iou_threshold}"
            )
        if not (0.0 < self.cross_crop_nms_iou <= 1.0):
            raise ValueError(
                f"model.cross_crop_nms_iou must be in (0, 1], got {self.cross_crop_nms_iou}"
            )
        if self.threads is not None and self.threads < 1:
            raise ValueError(f"model.threads must be >= 1, got {self.threads}")

        ids, names = _split_target_classes(self.target_classes, self.target_class_ids)
        self.target_class_ids = ids
        self.target_classes = list(names)


@dataclass(slots=True)
class SkyMaskConfig:
    """Normalized sky ROI mask configuration for suppressing ground clutter."""

    enabled: bool = True
    y_min_frac: float = 0.0
    y_max_frac: float = 0.78
    polygon: list[tuple[float, float]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (0.0 <= self.y_min_frac < self.y_max_frac <= 1.0):
            raise ValueError(
                "motion_roi.sky_mask requires 0.0 <= y_min_frac < y_max_frac <= 1.0, "
                f"got [{self.y_min_frac}, {self.y_max_frac}]"
            )
        for pt in self.polygon:
            x, y = pt
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(
                    f"sky_mask.polygon points must be normalized in [0, 1], got {pt}"
                )


@dataclass(slots=True)
class MotionROIConfig:
    """Two-stage motion-gated ROI proposal settings."""

    method: MotionMethod = "mog2"
    downscale_factor: float = 0.25
    blur_kernel: int = 5
    min_contour_area: float = 12.0
    max_contour_area: float = 25000.0
    mog2_history: int = 200
    mog2_var_threshold: float = 25.0
    mog2_detect_shadows: bool = False
    absdiff_threshold: int = 18
    morph_kernel: int = 3
    morph_dilate_iterations: int = 2
    crop_size: int = 320
    merge_iou_threshold: float = 0.15
    merge_padding_px: int = 24
    sky_mask: SkyMaskConfig = field(default_factory=SkyMaskConfig)

    def __post_init__(self) -> None:
        if self.method not in VALID_MOTION_METHODS:
            raise ValueError(
                f"motion_roi.method must be one of {VALID_MOTION_METHODS}, got {self.method!r}"
            )
        if not (0.05 <= self.downscale_factor <= 1.0):
            raise ValueError(
                f"motion_roi.downscale_factor must be in [0.05, 1.0], got {self.downscale_factor}"
            )
        if self.crop_size < 32:
            raise ValueError(f"motion_roi.crop_size must be >= 32, got {self.crop_size}")
        if self.min_contour_area < 0 or self.max_contour_area <= self.min_contour_area:
            raise ValueError(
                "motion_roi requires 0 <= min_contour_area < max_contour_area"
            )
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("motion_roi.blur_kernel must be a positive odd integer")
        if self.morph_kernel < 1 or self.morph_kernel % 2 == 0:
            raise ValueError("motion_roi.morph_kernel must be a positive odd integer")


@dataclass(slots=True)
class TrackerConfig:
    """ByteTrack association and K-of-N temporal confirmation parameters."""

    track_high_thresh: float = 0.35
    track_low_thresh: float = 0.15
    new_track_thresh: float = 0.35
    match_iou_thresh: float = 0.25
    low_match_iou_thresh: float = 0.15
    max_age_frames: int = 20
    window_n: int = 10
    confirm_k: int = 5
    confirm_conf_threshold: float = 0.35
    sticky_confirmation: bool = False

    def __post_init__(self) -> None:
        if self.window_n < 1:
            raise ValueError(f"tracker.window_n must be >= 1, got {self.window_n}")
        if not (1 <= self.confirm_k <= self.window_n):
            raise ValueError(
                f"tracker.confirm_k must be in [1, window_n], got k={self.confirm_k}, n={self.window_n}"
            )
        if self.max_age_frames < 1:
            raise ValueError(
                f"tracker.max_age_frames must be >= 1, got {self.max_age_frames}"
            )
        if not (0.0 <= self.track_low_thresh <= self.track_high_thresh <= 1.0):
            raise ValueError(
                "tracker requires 0 <= track_low_thresh <= track_high_thresh <= 1"
            )
        if not (0.0 < self.confirm_conf_threshold <= 1.0):
            raise ValueError("tracker.confirm_conf_threshold must be in (0, 1]")


@dataclass(slots=True)
class CalibrationConfig:
    """Optional intrinsic camera calibration parameters for single-point undistortion."""

    file: str | None = None
    camera_matrix: list[list[float]] | None = None
    dist_coeffs: list[float] | None = None

    def __post_init__(self) -> None:
        if self.camera_matrix is not None:
            if len(self.camera_matrix) != 3 or any(
                len(row) != 3 for row in self.camera_matrix
            ):
                raise ValueError("calibration.camera_matrix must be a 3x3 nested list")


@dataclass(slots=True)
class CameraConfig:
    """Camera stream capture and mounting geometry configuration."""

    camera_id: str = "cam_0"
    source: int | str = 0
    source_type: CameraSourceType = "auto"
    backend: CameraBackend = "auto"
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    fourcc: str = "MJPG"
    buffer_size: int = 1
    loop_video: bool = False
    pace_video_to_fps: bool = False
    reconnect_delay_s: float = 1.0
    center_azimuth_deg: float = 0.0
    pitch_deg: float = 0.0
    hfov_deg: float = 100.0
    vfov_deg: float | None = None
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)

    def __post_init__(self) -> None:
        self.source_type = str(self.source_type).strip().lower()  # type: ignore[assignment]
        if self.source_type not in VALID_CAMERA_SOURCE_TYPES:
            raise ValueError(
                f"camera.source_type must be one of {VALID_CAMERA_SOURCE_TYPES}, "
                f"got {self.source_type!r}"
            )
        if self.backend not in VALID_CAMERA_BACKENDS:
            raise ValueError(
                f"camera.backend must be one of {VALID_CAMERA_BACKENDS}, got {self.backend!r}"
            )
        if not (0.0 < self.hfov_deg < 179.0):
            raise ValueError(f"camera.hfov_deg must be in (0, 179), got {self.hfov_deg}")
        if self.vfov_deg is not None and not (0.0 < self.vfov_deg < 179.0):
            raise ValueError(f"camera.vfov_deg must be in (0, 179), got {self.vfov_deg}")
        if self.buffer_size < 1:
            raise ValueError(f"camera.buffer_size must be >= 1, got {self.buffer_size}")


@dataclass(slots=True)
class UdpEmitterConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 5005


@dataclass(slots=True)
class SerialEmitterConfig:
    enabled: bool = False
    port: str | None = None
    baudrate: int = 115200
    timeout_s: float = 0.1


@dataclass(slots=True)
class EmitterConfig:
    stdout: bool = True
    emit_unconfirmed: bool = False
    udp: UdpEmitterConfig = field(default_factory=UdpEmitterConfig)
    serial: SerialEmitterConfig = field(default_factory=SerialEmitterConfig)


@dataclass(slots=True)
class DisplayConfig:
    enabled: bool = False
    window_name: str = "Drone Detection HUD"
    show_motion_rois: bool = True
    show_sky_mask: bool = True
    show_raw_tracks: bool = True
    show_polar_radar: bool = True
    max_panel_width: int = 640


@dataclass(slots=True)
class AppConfig:
    """Top-level configuration object for the Drone Object Detection pipeline."""

    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    motion_roi: MotionROIConfig = field(default_factory=MotionROIConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    cameras: list[CameraConfig] = field(default_factory=list)
    emitters: EmitterConfig = field(default_factory=EmitterConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)


def _parse_sky_mask(raw: dict[str, Any] | None) -> SkyMaskConfig:
    data = raw or {}
    raw_poly = data.get("polygon") or []
    polygon = [(float(pt[0]), float(pt[1])) for pt in raw_poly]
    return SkyMaskConfig(
        enabled=bool(data.get("enabled", True)),
        y_min_frac=float(data.get("y_min_frac", 0.0)),
        y_max_frac=float(data.get("y_max_frac", 0.78)),
        polygon=polygon,
    )


def _parse_calibration(raw: dict[str, Any] | None) -> CalibrationConfig:
    data = raw or {}
    raw_matrix = data.get("camera_matrix")
    camera_matrix = (
        [[float(v) for v in row] for row in raw_matrix]
        if raw_matrix is not None
        else None
    )
    raw_dist = data.get("dist_coeffs")
    dist_coeffs = [float(v) for v in raw_dist] if raw_dist is not None else None
    raw_file = data.get("file")
    return CalibrationConfig(
        file=str(raw_file) if raw_file is not None else None,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
    )


def _parse_camera(raw: dict[str, Any] | None) -> CameraConfig:
    data = raw or {}
    raw_source = data.get("source", 0)
    source: int | str = parse_source(raw_source)
    raw_vfov = data.get("vfov_deg")
    return CameraConfig(
        camera_id=str(data.get("camera_id", "cam_0")),
        source=source,
        source_type=str(data.get("source_type", "auto")).lower(),  # type: ignore[arg-type]
        backend=str(data.get("backend", "auto")).lower(),  # type: ignore[arg-type]
        width=int(data.get("width", 1280)),
        height=int(data.get("height", 720)),
        fps=float(data.get("fps", 30.0)),
        fourcc=str(data.get("fourcc", "MJPG")),
        buffer_size=int(data.get("buffer_size", 1)),
        loop_video=bool(data.get("loop_video", False)),
        pace_video_to_fps=bool(data.get("pace_video_to_fps", False)),
        reconnect_delay_s=float(data.get("reconnect_delay_s", 1.0)),
        center_azimuth_deg=float(data.get("center_azimuth_deg", 0.0)),
        pitch_deg=float(data.get("pitch_deg", 0.0)),
        hfov_deg=float(data.get("hfov_deg", 100.0)),
        vfov_deg=float(raw_vfov) if raw_vfov is not None else None,
        calibration=_parse_calibration(data.get("calibration")),
    )


def parse_source(value: int | str) -> int | str:
    """Convert numeric strings like '0' into integer camera indices, keeping paths as strings."""
    if isinstance(value, int):
        return value
    stripped = str(value).strip()
    if stripped.isdigit():
        return int(stripped)
    return stripped


def resolve_target_class_override(
    spec: str,
) -> tuple[list[int], list[str]]:
    """Parse a CLI ``--target-class`` override into (class_ids, class_names).

    Supports comma-separated integer IDs (e.g. ``"67"`` or ``"0,67"``) or
    case-insensitive class names (e.g. ``"drone"`` or ``"cell phone"``).
    """
    class_ids: list[int] = []
    class_names: list[str] = []
    for token in spec.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        if cleaned.lstrip("-").isdigit():
            class_id = int(cleaned)
            if class_id < 0:
                raise ValueError(f"Target class ID must be non-negative, got {class_id}")
            class_ids.append(class_id)
        else:
            class_names.append(cleaned.lower())
    if not class_ids and not class_names:
        raise ValueError(f"Empty --target-class specification: {spec!r}")
    return class_ids, class_names


def load_config(path: str | Path) -> AppConfig:
    """Load and validate an :class:`AppConfig` from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    proc_raw = raw.get("processing") or {}
    max_rois_val = proc_raw.get("max_rois_per_frame", proc_raw.get("max_rois_per_cycle", 6))
    processing = ProcessingConfig(
        mode=str(proc_raw.get("mode", "motion_gated")).lower(),  # type: ignore[arg-type]
        full_frame_sweep_interval=int(proc_raw.get("full_frame_sweep_interval", 0)),
        max_rois_per_frame=int(max_rois_val),
    )

    model_raw = raw.get("model") or {}
    raw_threads = model_raw.get("threads")
    raw_target_classes = model_raw.get("target_classes")
    target_classes_list = list(raw_target_classes) if raw_target_classes is not None else []
    model = ModelConfig(
        weights=str(model_raw.get("weights", "models/drone_yolo11n_v1.pt")),
        backend=str(model_raw.get("backend", "auto")).lower(),  # type: ignore[arg-type]
        imgsz=int(model_raw.get("imgsz", 320)),
        conf_threshold=float(model_raw.get("conf_threshold", 0.15)),
        iou_threshold=float(model_raw.get("iou_threshold", 0.45)),
        device=str(model_raw.get("device", "auto")),
        half=bool(model_raw.get("half", False)),
        threads=int(raw_threads) if raw_threads is not None else None,
        target_classes=target_classes_list,
        target_class_ids=[int(c) for c in (model_raw.get("target_class_ids") or [])],
        ignored_classes=[str(c).lower() for c in (model_raw.get("ignored_classes") or [])],
        cross_crop_nms_iou=float(model_raw.get("cross_crop_nms_iou", 0.45)),
    )

    roi_raw = raw.get("motion_roi") or {}
    motion_roi = MotionROIConfig(
        method=str(roi_raw.get("method", "mog2")).lower(),  # type: ignore[arg-type]
        downscale_factor=float(roi_raw.get("downscale_factor", 0.25)),
        blur_kernel=int(roi_raw.get("blur_kernel", 5)),
        min_contour_area=float(roi_raw.get("min_contour_area", 12.0)),
        max_contour_area=float(roi_raw.get("max_contour_area", 25000.0)),
        mog2_history=int(roi_raw.get("mog2_history", 200)),
        mog2_var_threshold=float(roi_raw.get("mog2_var_threshold", 25.0)),
        mog2_detect_shadows=bool(roi_raw.get("mog2_detect_shadows", False)),
        absdiff_threshold=int(roi_raw.get("absdiff_threshold", 18)),
        morph_kernel=int(roi_raw.get("morph_kernel", 3)),
        morph_dilate_iterations=int(roi_raw.get("morph_dilate_iterations", 2)),
        crop_size=int(roi_raw.get("crop_size", 320)),
        merge_iou_threshold=float(roi_raw.get("merge_iou_threshold", 0.15)),
        merge_padding_px=int(roi_raw.get("merge_padding_px", 24)),
        sky_mask=_parse_sky_mask(roi_raw.get("sky_mask")),
    )

    trk_raw = raw.get("tracker") or {}
    window_n_val = trk_raw.get("window_n", trk_raw.get("confirm_window", 10))
    confirm_k_val = trk_raw.get("confirm_k", trk_raw.get("confirm_hits", 5))
    tracker = TrackerConfig(
        track_high_thresh=float(trk_raw.get("track_high_thresh", 0.35)),
        track_low_thresh=float(trk_raw.get("track_low_thresh", 0.15)),
        new_track_thresh=float(trk_raw.get("new_track_thresh", 0.35)),
        match_iou_thresh=float(trk_raw.get("match_iou_thresh", 0.25)),
        low_match_iou_thresh=float(trk_raw.get("low_match_iou_thresh", 0.15)),
        max_age_frames=int(trk_raw.get("max_age_frames", 20)),
        window_n=int(window_n_val),
        confirm_k=int(confirm_k_val),
        confirm_conf_threshold=float(trk_raw.get("confirm_conf_threshold", 0.35)),
        sticky_confirmation=bool(trk_raw.get("sticky_confirmation", False)),
    )

    camera = _parse_camera(raw.get("camera"))
    cameras = [_parse_camera(item) for item in (raw.get("cameras") or [])]

    emit_raw = raw.get("emitters") or {}
    udp_raw = emit_raw.get("udp") or {}
    ser_raw = emit_raw.get("serial") or {}
    emitters = EmitterConfig(
        stdout=bool(emit_raw.get("stdout", True)),
        emit_unconfirmed=bool(emit_raw.get("emit_unconfirmed", False)),
        udp=UdpEmitterConfig(
            enabled=bool(udp_raw.get("enabled", False)),
            host=str(udp_raw.get("host", "127.0.0.1")),
            port=int(udp_raw.get("port", 5005)),
        ),
        serial=SerialEmitterConfig(
            enabled=bool(ser_raw.get("enabled", False)),
            port=str(ser_raw["port"]) if ser_raw.get("port") is not None else None,
            baudrate=int(ser_raw.get("baudrate", 115200)),
            timeout_s=float(ser_raw.get("timeout_s", 0.1)),
        ),
    )

    disp_raw = raw.get("display")
    if isinstance(disp_raw, bool):
        display = DisplayConfig(enabled=disp_raw)
    else:
        disp_dict = disp_raw or {}
        display = DisplayConfig(
            enabled=bool(disp_dict.get("enabled", False)),
            window_name=str(disp_dict.get("window_name", "Drone Detection HUD")),
            show_motion_rois=bool(disp_dict.get("show_motion_rois", True)),
            show_sky_mask=bool(disp_dict.get("show_sky_mask", True)),
            show_raw_tracks=bool(disp_dict.get("show_raw_tracks", True)),
            show_polar_radar=bool(disp_dict.get("show_polar_radar", True)),
            max_panel_width=int(disp_dict.get("max_panel_width", 640)),
        )

    return AppConfig(
        processing=processing,
        model=model,
        motion_roi=motion_roi,
        tracker=tracker,
        camera=camera,
        cameras=cameras,
        emitters=emitters,
        display=display,
    )
