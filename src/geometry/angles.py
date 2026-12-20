"""Global azimuth and elevation angle computation from bounding-box centers.

Performance guarantee:
    When intrinsic calibration matrices are supplied, undistortion is computed
    via ``cv2.undistortPoints`` on the single bounding-box center point ``(u, v)``
    ONLY — never via full-frame ``cv2.undistort`` or ``cv2.remap``.

Coordinate conventions:
    - Azimuth: 0 deg = straight ahead, negative = left, positive = right,
      normalized to (-180.0, 180.0]. For the 3-camera deployment (-100, 0, +100
      deg with 100 deg HFOV each), coverage spans [-150.0, +150.0] deg.
    - Elevation: 0 deg = horizon, positive = above horizon, negative = below.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.config import CalibrationConfig, CameraConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AngleResult:
    """Computed target angles in both global and camera-local frames."""

    azimuth_deg: float
    elevation_deg: float
    local_azimuth_deg: float
    local_elevation_deg: float
    method: str


def normalize_angle_deg(angle_deg: float) -> float:
    """Wrap any angle in degrees into ``(-180.0, 180.0]``."""
    wrapped = (angle_deg + 180.0) % 360.0 - 180.0
    if wrapped == -180.0:
        return 180.0
    return wrapped


def derive_vfov_deg(hfov_deg: float, width: int, height: int) -> float:
    """Derive vertical FOV in degrees from horizontal FOV and image aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions must be positive, got {width}x{height}")
    half_h_rad = math.radians(hfov_deg) * 0.5
    tan_half_v = math.tan(half_h_rad) * (float(height) / float(width))
    return math.degrees(2.0 * math.atan(tan_half_v))


def load_calibration(
    config: CalibrationConfig,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Load intrinsic camera matrix K (3x3) and distortion vector if configured."""
    if config.camera_matrix is not None:
        K = np.asarray(config.camera_matrix, dtype=np.float64).reshape((3, 3))
        dist = (
            np.asarray(config.dist_coeffs, dtype=np.float64).reshape((-1,))
            if config.dist_coeffs is not None
            else np.zeros(5, dtype=np.float64)
        )
        return K, dist

    if not config.file:
        return None

    path = Path(config.file)
    if not path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".npz":
        data = np.load(path)
        K = np.asarray(data["camera_matrix"], dtype=np.float64).reshape((3, 3))
        dist = (
            np.asarray(data["dist_coeffs"], dtype=np.float64).reshape((-1,))
            if "dist_coeffs" in data
            else np.zeros(5, dtype=np.float64)
        )
        return K, dist

    if suffix in (".yaml", ".yml"):
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        if "camera_matrix" not in raw:
            raise ValueError(f"Calibration YAML missing 'camera_matrix': {path}")
        K = np.asarray(raw["camera_matrix"], dtype=np.float64).reshape((3, 3))
        dist_raw = raw.get("dist_coeffs")
        dist = (
            np.asarray(dist_raw, dtype=np.float64).reshape((-1,))
            if dist_raw is not None
            else np.zeros(5, dtype=np.float64)
        )
        return K, dist

    raise ValueError(
        f"Unsupported calibration file extension {suffix!r}; expected .npz, .yaml, or .yml"
    )


class AngleEstimator:
    """Projects a bounding-box center ``(u, v)`` into global azimuth and elevation."""

    def __init__(self, camera_cfg: CameraConfig) -> None:
        self.camera_id = camera_cfg.camera_id
        self.center_azimuth_deg = camera_cfg.center_azimuth_deg
        self.pitch_deg = camera_cfg.pitch_deg
        self.hfov_deg = camera_cfg.hfov_deg
        self.vfov_deg = camera_cfg.vfov_deg

        calib = load_calibration(camera_cfg.calibration)
        if calib is not None:
            self._camera_matrix: np.ndarray | None = calib[0]
            self._dist_coeffs: np.ndarray | None = calib[1]
            logger.info(
                "[%s] AngleEstimator initialized with single-point cv2.undistortPoints",
                self.camera_id,
            )
        else:
            self._camera_matrix = None
            self._dist_coeffs = None
            logger.info(
                "[%s] AngleEstimator initialized with pinhole fallback (hfov=%.1f deg, center_az=%.1f deg)",
                self.camera_id,
                self.hfov_deg,
                self.center_azimuth_deg,
            )

        self._cos_pitch = math.cos(math.radians(self.pitch_deg))
        self._sin_pitch = math.sin(math.radians(self.pitch_deg))

    @property
    def uses_calibration(self) -> bool:
        return self._camera_matrix is not None

    def _pixel_to_normalized_ray(
        self, u: float, v: float, width: int, height: int
    ) -> tuple[float, float, str]:
        if self._camera_matrix is not None:
            pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
            undistorted = cv2.undistortPoints(pt, self._camera_matrix, self._dist_coeffs)
            x_norm = float(undistorted[0, 0, 0])
            y_norm = float(undistorted[0, 0, 1])
            return x_norm, y_norm, "undistort_points"

        if width <= 0 or height <= 0:
            raise ValueError(f"Frame dimensions must be positive, got {width}x{height}")

        cx = width * 0.5
        cy = height * 0.5
        fx = cx / math.tan(math.radians(self.hfov_deg) * 0.5)
        if self.vfov_deg is not None:
            fy = cy / math.tan(math.radians(self.vfov_deg) * 0.5)
        else:
            # Square pixels by default
            fy = fx

        x_norm = (float(u) - cx) / fx
        y_norm = (float(v) - cy) / fy
        return x_norm, y_norm, "pinhole_fov"

    def estimate(self, u: float, v: float, width: int, height: int) -> AngleResult:
        """Compute global and local azimuth/elevation from bbox center ``(u, v)``."""
        x_norm, y_norm, method = self._pixel_to_normalized_ray(u, v, width, height)

        # Camera ray in right-handed frame: +X right, +Y up, +Z forward
        x_c = x_norm
        y_c = -y_norm
        z_c = 1.0

        local_az_deg = math.degrees(math.atan2(x_c, z_c))
        local_el_deg = math.degrees(math.atan2(y_c, math.hypot(x_c, z_c)))

        if self.pitch_deg == 0.0:
            global_az_deg = normalize_angle_deg(self.center_azimuth_deg + local_az_deg)
            global_el_deg = local_el_deg
        else:
            # Rotate ray upward around +X by camera pitch_deg
            x_w = x_c
            y_w = y_c * self._cos_pitch + z_c * self._sin_pitch
            z_w = -y_c * self._sin_pitch + z_c * self._cos_pitch
            global_az_deg = normalize_angle_deg(
                self.center_azimuth_deg + math.degrees(math.atan2(x_w, z_w))
            )
            global_el_deg = math.degrees(math.atan2(y_w, math.hypot(x_w, z_w)))

        return AngleResult(
            azimuth_deg=global_az_deg,
            elevation_deg=global_el_deg,
            local_azimuth_deg=local_az_deg,
            local_elevation_deg=local_el_deg,
            method=method,
        )
