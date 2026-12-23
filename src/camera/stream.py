"""Multi-threaded latest-frame camera stream with USB and Picamera2 FrameSource backends.

Features:
- ``FrameSource`` abstraction + ``create_frame_source()`` factory supporting:
  - ``source_type: "picamera2"``: Raspberry Pi 4/5 CSI ribbon camera on
    Raspberry Pi OS Bookworm 64-bit, outputting BGR NumPy frames compatible with
    OpenCV (lazy-imports ``picamera2`` so Windows/desktop dev machines never fail).
  - ``source_type: "usb"``: OpenCV ``VideoCapture`` forcing ``MJPG`` fourcc
    (e.g. ``1280x720@15fps``) with ``CAP_PROP_BUFFERSIZE = 1``.
  - ``source_type: "auto" | "file" | "rtsp"``: OpenCV backend handling integer
    webcams, offline video files, and RTSP streams seamlessly.
- Dedicated background thread eliminates frame-buffer lag on live cameras.
- Uses 1-frame backpressure for unpaced offline video files so tests never skip frames.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import cv2
import numpy as np

from src.config import CameraBackend, CameraConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Thread-safe snapshot of a captured frame with monotonic timestamp."""

    frame: np.ndarray
    timestamp_s: float
    sequence_id: int
    camera_id: str


def resolve_cv_backend(
    backend: CameraBackend,
    is_camera_index: bool,
    platform: str | None = None,
) -> int:
    """Resolve OpenCV VideoCapture API backend constant."""
    plat = (platform if platform is not None else sys.platform).lower()
    if backend == "dshow":
        return cv2.CAP_DSHOW
    if backend == "v4l2":
        return cv2.CAP_V4L2
    if backend == "ffmpeg":
        return cv2.CAP_FFMPEG
    if backend == "default":
        return cv2.CAP_ANY

    # "auto" policy
    if is_camera_index:
        if plat.startswith("win"):
            return cv2.CAP_DSHOW
        if plat.startswith("linux"):
            return cv2.CAP_V4L2
    return cv2.CAP_ANY


def _is_network_stream(source: int | str) -> bool:
    if not isinstance(source, str):
        return False
    lower = source.lower()
    return lower.startswith(("rtsp://", "rtsps://", "http://", "https://"))


def _is_live_config(config: CameraConfig) -> bool:
    if config.source_type in ("picamera2", "usb", "rtsp"):
        return True
    if config.source_type == "file":
        return False
    return isinstance(config.source, int) or _is_network_stream(config.source)


class FrameSource(ABC):
    """Abstract low-level frame capture backend consumed by :class:`CameraStream`."""

    @abstractmethod
    def open(self) -> bool:
        """Open the underlying camera/file resource. Return True on success."""

    @abstractmethod
    def read(self) -> tuple[bool, np.ndarray | None]:
        """Read a single BGR NumPy frame. Return ``(ok, frame)``."""

    @abstractmethod
    def release(self) -> None:
        """Release underlying capture resources."""

    @property
    @abstractmethod
    def is_opened(self) -> bool:
        """Return True if the source is currently open."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Reported or configured source frame rate."""

    def rewind(self) -> bool:
        """Optional rewind hook for looping offline video files."""
        return False


class OpenCVFrameSource(FrameSource):
    """OpenCV ``VideoCapture`` backend for USB cameras, files, and RTSP streams."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._is_usb_or_cam = config.source_type == "usb" or isinstance(config.source, int)
        self._cap: cv2.VideoCapture | None = None
        self._reported_fps = config.fps

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def fps(self) -> float:
        return self._reported_fps

    def open(self) -> bool:
        self.release()
        api = resolve_cv_backend(self.config.backend, self._is_usb_or_cam)
        logger.info(
            "[%s] Opening OpenCV source=%r (type=%s, api=%d)",
            self.config.camera_id,
            self.config.source,
            self.config.source_type,
            api,
        )
        cap = cv2.VideoCapture(self.config.source, api)
        if not cap.isOpened() and api != cv2.CAP_ANY:
            logger.warning(
                "[%s] Failed opening source=%r with api=%d; retrying with CAP_ANY",
                self.config.camera_id,
                self.config.source,
                api,
            )
            cap.release()
            cap = cv2.VideoCapture(self.config.source)

        if not cap.isOpened():
            cap.release()
            logger.error(
                "[%s] Could not open OpenCV source=%r",
                self.config.camera_id,
                self.config.source,
            )
            return False

        # Eliminate internal frame buffering latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self.config.buffer_size))

        if self._is_usb_or_cam:
            fourcc = self.config.fourcc.strip().upper()
            if self.config.source_type == "usb" and not fourcc:
                fourcc = "MJPG"
            if len(fourcc) == 4:
                code = cv2.VideoWriter_fourcc(*fourcc)
                cap.set(cv2.CAP_PROP_FOURCC, float(code))
            if self.config.width > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
            if self.config.height > 0:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))
            if self.config.fps > 0:
                cap.set(cv2.CAP_PROP_FPS, float(self.config.fps))

        reported_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        reported_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_fps = float(cap.get(cv2.CAP_PROP_FPS))
        self._reported_fps = reported_fps if reported_fps > 1.0 else self.config.fps
        self._cap = cap
        logger.info(
            "[%s] Opened OpenCV %dx%d @ %.1f FPS (fourcc=%s, buffer=%d)",
            self.config.camera_id,
            reported_w,
            reported_h,
            self._reported_fps,
            self.config.fourcc if self._is_usb_or_cam else "file",
            self.config.buffer_size,
        )
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None:
            return False, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def rewind(self) -> bool:
        if self._cap is None:
            return False
        return bool(self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0))

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class Picamera2FrameSource(FrameSource):
    """Raspberry Pi 4/5 CSI ribbon camera backend via ``picamera2`` (Bookworm 64-bit).

    ``picamera2`` is imported lazily inside :meth:`open` so Windows and desktop
    environments without ``libcamera`` can import and test this module safely.
    """

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._cam: object | None = None
        self._opened = False

    @property
    def is_opened(self) -> bool:
        return self._opened

    @property
    def fps(self) -> float:
        return self.config.fps

    def open(self) -> bool:
        self.release()
        try:
            from picamera2 import Picamera2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "picamera2 is required for source_type='picamera2'. "
                "Install it on Raspberry Pi OS Bookworm with: sudo apt install python3-picamera2"
            ) from exc

        cam_num = int(self.config.source) if isinstance(self.config.source, int) else 0
        logger.info(
            "[%s] Opening Picamera2 CSI camera_num=%d (%dx%d @ %.1f FPS)",
            self.config.camera_id,
            cam_num,
            self.config.width,
            self.config.height,
            self.config.fps,
        )
        cam = Picamera2(camera_num=cam_num)
        controls: dict[str, object] = {}
        if self.config.fps > 0:
            controls["FrameRate"] = float(self.config.fps)

        # NOTE: In libcamera / Picamera2, format="RGB888" yields a (H, W, 3) array
        # in BGR memory order, which OpenCV consumes directly without channel swapping.
        video_cfg = cam.create_video_configuration(
            main={"size": (self.config.width, self.config.height), "format": "RGB888"},
            controls=controls,
            buffer_count=max(2, self.config.buffer_size + 1),
        )
        cam.configure(video_cfg)
        cam.start()
        self._cam = cam
        self._opened = True
        logger.info(
            "[%s] Opened Picamera2 CSI stream %dx%d @ %.1f FPS (BGR888-compatible)",
            self.config.camera_id,
            self.config.width,
            self.config.height,
            self.config.fps,
        )
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened or self._cam is None:
            return False, None
        try:
            arr = self._cam.capture_array("main")  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("[%s] Picamera2 capture_array failed: %s", self.config.camera_id, exc)
            return False, None
        if arr is None:
            return False, None
        frame = np.asarray(arr)
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return True, np.ascontiguousarray(frame)

    def release(self) -> None:
        if self._cam is not None:
            try:
                self._cam.stop()  # type: ignore[attr-defined]
            except Exception as exc:
                logger.warning("[%s] Picamera2 stop failed: %s", self.config.camera_id, exc)
            try:
                self._cam.close()  # type: ignore[attr-defined]
            except Exception as exc:
                logger.warning("[%s] Picamera2 close failed: %s", self.config.camera_id, exc)
            self._cam = None
        self._opened = False


def create_frame_source(config: CameraConfig) -> FrameSource:
    """Factory creating the appropriate :class:`FrameSource` for ``config.source_type``."""
    src_type = config.source_type
    if src_type == "picamera2":
        return Picamera2FrameSource(config)
    if src_type in ("usb", "file", "rtsp", "auto"):
        return OpenCVFrameSource(config)
    raise ValueError(f"Unsupported camera.source_type: {src_type!r}")


class CameraStream:
    """Threaded reader providing the latest frame from any :class:`FrameSource`."""

    def __init__(self, config: CameraConfig, source: FrameSource | None = None) -> None:
        self.config = config
        self._source: FrameSource = source if source is not None else create_frame_source(config)
        self._is_live = _is_live_config(config)
        self._drop_stale = self._is_live or config.pace_video_to_fps

        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()

        self._latest_packet: FramePacket | None = None
        self._sequence_id = 0
        self._ended = False
        self._source_fps = config.fps
        self._actual_fps = 0.0
        self._fps_t0 = 0.0
        self._fps_frames = 0
        self._consumed_seq = 0

    def __enter__(self) -> CameraStream:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    @property
    def is_live(self) -> bool:
        return self._is_live

    @property
    def is_ended(self) -> bool:
        with self._cond:
            return self._ended

    @property
    def capture_fps(self) -> float:
        return self._actual_fps

    def _open_source(self) -> bool:
        ok = self._source.open()
        if ok:
            self._source_fps = self._source.fps if self._source.fps > 1.0 else self.config.fps
        return ok

    def start(self) -> None:
        """Open the capture source and launch the background reader thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        with self._cond:
            self._ended = False
            self._latest_packet = None
            self._sequence_id = 0
            self._consumed_seq = 0
        self._fps_t0 = time.monotonic()
        self._fps_frames = 0

        if not self._open_source() and not self._is_live:
            raise RuntimeError(
                f"[{self.config.camera_id}] Failed to open video source: {self.config.source!r}"
            )

        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"cam-{self.config.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Signal the reader thread to exit and release capture resources."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._source.release()
        logger.info("[%s] CameraStream stopped", self.config.camera_id)

    def _update_fps_stat(self, now: float) -> None:
        self._fps_frames += 1
        elapsed = now - self._fps_t0
        if elapsed >= 1.0:
            self._actual_fps = self._fps_frames / elapsed
            self._fps_frames = 0
            self._fps_t0 = now

    def _reader_loop(self) -> None:
        frame_interval = (1.0 / self._source_fps) if self._source_fps > 0 else 0.0
        next_frame_t = time.monotonic()

        while not self._stop_event.is_set():
            if not self._source.is_opened:
                if not self._is_live:
                    break
                time.sleep(self.config.reconnect_delay_s)
                if self._stop_event.is_set():
                    break
                try:
                    self._open_source()
                except Exception as exc:
                    logger.warning(
                        "[%s] Reconnect failed (%s); retrying in %.1fs",
                        self.config.camera_id,
                        exc,
                        self.config.reconnect_delay_s,
                    )
                continue

            ok, frame = self._source.read()
            now = time.monotonic()

            if not ok or frame is None:
                if self._is_live:
                    logger.warning(
                        "[%s] Frame read failed; reconnecting in %.1fs",
                        self.config.camera_id,
                        self.config.reconnect_delay_s,
                    )
                    self._source.release()
                    time.sleep(self.config.reconnect_delay_s)
                    continue

                if self.config.loop_video and self._source.rewind():
                    continue

                logger.info("[%s] End of video file reached", self.config.camera_id)
                break

            self._update_fps_stat(now)

            with self._cond:
                if not self._drop_stale:
                    # Wait until consumer reads the previous packet (1-frame backpressure)
                    while (
                        not self._stop_event.is_set()
                        and self._latest_packet is not None
                        and self._consumed_seq < self._sequence_id
                    ):
                        self._cond.wait(timeout=0.05)
                    if self._stop_event.is_set():
                        break

                self._sequence_id += 1
                self._latest_packet = FramePacket(
                    frame=frame,
                    timestamp_s=now,
                    sequence_id=self._sequence_id,
                    camera_id=self.config.camera_id,
                )
                self._cond.notify_all()

            if not self._is_live and self.config.pace_video_to_fps and frame_interval > 0:
                next_frame_t += frame_interval
                sleep_s = next_frame_t - time.monotonic()
                if sleep_s > 0:
                    self._stop_event.wait(timeout=sleep_s)
                else:
                    next_frame_t = time.monotonic()

        with self._cond:
            self._ended = True
            self._cond.notify_all()

    def read(
        self,
        last_seq: int | None = None,
        timeout_s: float = 0.0,
    ) -> FramePacket | None:
        """Return the latest unread :class:`FramePacket`, or ``None`` if unavailable."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._cond:
            while True:
                pkt = self._latest_packet
                if pkt is not None and (last_seq is None or pkt.sequence_id != last_seq):
                    self._consumed_seq = pkt.sequence_id
                    self._cond.notify_all()
                    return pkt
                if self._ended or self._stop_event.is_set():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=remaining)
