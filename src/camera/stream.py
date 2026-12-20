"""Multi-threaded latest-frame camera stream with buffer size 1.

Features:
- Eliminates OpenCV frame-buffer lag by draining frames on a dedicated thread
  with ``CAP_PROP_BUFFERSIZE = 1``.
- Forces ``MJPG`` fourcc for USB cameras on Linux / Raspberry Pi to avoid USB
  bandwidth bottlenecks with uncompressed YUYV.
- Uses ``cv2.CAP_DSHOW`` automatically on Windows for fast integer webcam startup.
- Supports offline video files with optional looping and real-time FPS pacing;
  uses 1-frame backpressure when unpaced so offline tests never skip frames.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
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


class CameraStream:
    """Threaded reader providing the latest frame from a camera, stream URL, or video file."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._is_camera_index = isinstance(config.source, int)
        self._is_live = self._is_camera_index or _is_network_stream(config.source)
        self._drop_stale = self._is_live or config.pace_video_to_fps

        self._cap: cv2.VideoCapture | None = None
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

    def _open_capture(self) -> cv2.VideoCapture | None:
        api = resolve_cv_backend(self.config.backend, self._is_camera_index)
        logger.info(
            "[%s] Opening source=%r (api=%d, live=%s)",
            self.config.camera_id,
            self.config.source,
            api,
            self._is_live,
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
            logger.error("[%s] Could not open source=%r", self.config.camera_id, self.config.source)
            return None

        # Eliminate internal frame buffering latency
        cap.set(cv2.CAP_PROP_BUFFERSIZE, float(self.config.buffer_size))

        if self._is_camera_index:
            fourcc = self.config.fourcc.strip().upper()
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
        self._source_fps = reported_fps if reported_fps > 1.0 else self.config.fps
        logger.info(
            "[%s] Opened %dx%d @ %.1f FPS (fourcc=%s, buffer=%d)",
            self.config.camera_id,
            reported_w,
            reported_h,
            self._source_fps,
            self.config.fourcc if self._is_camera_index else "file",
            self.config.buffer_size,
        )
        return cap

    def start(self) -> None:
        """Open the capture device and launch the background reader thread."""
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

        self._cap = self._open_capture()
        if self._cap is None and not self._is_live:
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
        """Signal the reader thread to exit and release OpenCV capture resources."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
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
            if self._cap is None or not self._cap.isOpened():
                if not self._is_live:
                    break
                time.sleep(self.config.reconnect_delay_s)
                if self._stop_event.is_set():
                    break
                self._cap = self._open_capture()
                continue

            ok, frame = self._cap.read()
            now = time.monotonic()

            if not ok or frame is None:
                if self._is_live:
                    logger.warning(
                        "[%s] Frame read failed; reconnecting in %.1fs",
                        self.config.camera_id,
                        self.config.reconnect_delay_s,
                    )
                    self._cap.release()
                    self._cap = None
                    time.sleep(self.config.reconnect_delay_s)
                    continue

                if self.config.loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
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
