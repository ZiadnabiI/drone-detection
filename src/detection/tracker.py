"""Lightweight pure-NumPy ByteTrack tracker and K-of-N Temporal Confirmation Filter.

Decoupled from PyTorch/Ultralytics internals so tracking and confirmation behave
identically across .pt, .onnx, and .ncnn backends on Raspberry Pi and desktop.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from src.config import TrackerConfig
from src.detection.detector import Detection

try:
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
except ImportError:  # pragma: no cover - optional fallback for minimal Pi builds
    _linear_sum_assignment = None


@dataclass(frozen=True, slots=True)
class TrackState:
    """Public snapshot of a tracked object and its temporal confirmation status."""

    track_id: int
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    hits_in_window: int
    window_size: int
    is_confirmed: bool
    age: int
    misses: int
    timestamp_s: float
    matched_this_frame: bool

    @property
    def center_uv(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)


def _xyxy_to_cxcywh(box: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return np.array([x1 + w * 0.5, y1 + h * 0.5, w, h], dtype=np.float64)


def _cxcywh_to_xyxy(state: np.ndarray) -> tuple[float, float, float, float]:
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)


def compute_iou_matrix(
    boxes_a: list[tuple[float, float, float, float]],
    boxes_b: list[tuple[float, float, float, float]],
) -> np.ndarray:
    """Compute pairwise IoU matrix of shape ``(len(boxes_a), len(boxes_b))``."""
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)

    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0)


def _match_iou(
    iou_matrix: np.ndarray, iou_threshold: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Solve maximum-IoU assignment above ``iou_threshold``."""
    num_rows, num_cols = iou_matrix.shape
    if num_rows == 0 or num_cols == 0:
        return [], list(range(num_rows)), list(range(num_cols))

    cost = 1.0 - iou_matrix
    matched: list[tuple[int, int]] = []
    unmatched_rows = set(range(num_rows))
    unmatched_cols = set(range(num_cols))

    if _linear_sum_assignment is not None:
        row_ind, col_ind = _linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] >= iou_threshold:
                matched.append((int(r), int(c)))
                unmatched_rows.discard(int(r))
                unmatched_cols.discard(int(c))
    else:  # pragma: no cover - greedy fallback when scipy is absent
        flat_indices = np.argsort(-iou_matrix, axis=None)
        for flat_idx in flat_indices:
            r, c = divmod(int(flat_idx), num_cols)
            if iou_matrix[r, c] < iou_threshold:
                break
            if r in unmatched_rows and c in unmatched_cols:
                matched.append((r, c))
                unmatched_rows.discard(r)
                unmatched_cols.discard(c)

    return matched, sorted(unmatched_rows), sorted(unmatched_cols)


class _BoxKalmanFilter:
    """Constant-velocity 8-state Kalman filter on ``[cx, cy, w, h, vx, vy, vw, vh]``."""

    def __init__(self, box_xyxy: tuple[float, float, float, float]) -> None:
        self.mean = np.zeros(8, dtype=np.float64)
        self.mean[:4] = _xyxy_to_cxcywh(box_xyxy)

        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0

        self._H = np.eye(4, 8, dtype=np.float64)
        self._P = np.diag([10.0, 10.0, 10.0, 10.0, 25.0, 25.0, 25.0, 25.0])
        self._Q = np.diag([1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 2.0, 2.0])
        self._R = np.diag([4.0, 4.0, 4.0, 4.0])

    def predict(self) -> tuple[float, float, float, float]:
        self.mean = self._F @ self.mean
        self.mean[2] = max(1.0, self.mean[2])
        self.mean[3] = max(1.0, self.mean[3])
        self._P = self._F @ self._P @ self._F.T + self._Q
        return _cxcywh_to_xyxy(self.mean)

    def update(self, box_xyxy: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        z = _xyxy_to_cxcywh(box_xyxy)
        y = z - (self._H @ self.mean)
        S = self._H @ self._P @ self._H.T + self._R
        K = self._P @ self._H.T @ np.linalg.inv(S)
        self.mean = self.mean + K @ y
        self.mean[2] = max(1.0, self.mean[2])
        self.mean[3] = max(1.0, self.mean[3])
        I = np.eye(8, dtype=np.float64)
        self._P = (I - K @ self._H) @ self._P
        return _cxcywh_to_xyxy(self.mean)

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        return _cxcywh_to_xyxy(self.mean)


class _InternalTrack:
    __slots__ = (
        "track_id",
        "kf",
        "confidence",
        "class_id",
        "class_name",
        "age",
        "misses",
        "matched_this_frame",
        "timestamp_s",
    )

    def __init__(self, track_id: int, det: Detection, timestamp_s: float) -> None:
        self.track_id = track_id
        self.kf = _BoxKalmanFilter(det.bbox_xyxy)
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.age = 1
        self.misses = 0
        self.matched_this_frame = True
        self.timestamp_s = timestamp_s

    def predict(self) -> tuple[float, float, float, float]:
        self.age += 1
        self.matched_this_frame = False
        return self.kf.predict()

    def update(self, det: Detection, timestamp_s: float) -> None:
        self.kf.update(det.bbox_xyxy)
        self.confidence = det.confidence
        self.class_id = det.class_id
        self.class_name = det.class_name
        self.misses = 0
        self.matched_this_frame = True
        self.timestamp_s = timestamp_s


class ByteTrackCore:
    """Two-stage ByteTrack multi-object tracker using IoU + Kalman prediction."""

    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._next_id = 1
        self._tracks: list[_InternalTrack] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()

    def update(
        self, detections: list[Detection], timestamp_s: float
    ) -> list[_InternalTrack]:
        """Advance tracker one frame and return all active internal tracks."""
        high_dets = [d for d in detections if d.confidence >= self.config.track_high_thresh]
        low_dets = [
            d
            for d in detections
            if self.config.track_low_thresh <= d.confidence < self.config.track_high_thresh
        ]

        predicted_boxes = [t.predict() for t in self._tracks]

        # Stage 1: match active tracks with high-confidence detections
        matched_1, unmatched_track_idx, unmatched_high_idx = _match_iou(
            compute_iou_matrix(predicted_boxes, [d.bbox_xyxy for d in high_dets]),
            self.config.match_iou_thresh,
        )
        for trk_i, det_i in matched_1:
            self._tracks[trk_i].update(high_dets[det_i], timestamp_s)

        # Stage 2: match remaining unmatched tracks with low-confidence detections
        remaining_tracks = [self._tracks[i] for i in unmatched_track_idx]
        remaining_boxes = [predicted_boxes[i] for i in unmatched_track_idx]
        matched_2, still_unmatched_rel, _ = _match_iou(
            compute_iou_matrix(remaining_boxes, [d.bbox_xyxy for d in low_dets]),
            self.config.low_match_iou_thresh,
        )
        for rel_trk_i, det_i in matched_2:
            remaining_tracks[rel_trk_i].update(low_dets[det_i], timestamp_s)

        # Mark completely unmatched tracks as missed
        for rel_trk_i in still_unmatched_rel:
            remaining_tracks[rel_trk_i].misses += 1

        # Initialize new tracks from unmatched high-score detections
        for det_i in unmatched_high_idx:
            det = high_dets[det_i]
            if det.confidence >= self.config.new_track_thresh:
                new_trk = _InternalTrack(self._next_id, det, timestamp_s)
                self._next_id += 1
                self._tracks.append(new_trk)

        # Prune stale tracks
        self._tracks = [
            t for t in self._tracks if t.misses <= self.config.max_age_frames
        ]
        return list(self._tracks)


class TemporalConfirmFilter:
    """Sliding-window K-of-N confirmation filter preventing single-frame noise."""

    def __init__(
        self,
        window_n: int = 10,
        confirm_k: int = 5,
        confirm_conf_threshold: float = 0.35,
        sticky_confirmation: bool = False,
    ) -> None:
        if window_n < 1:
            raise ValueError("window_n must be >= 1")
        if not (1 <= confirm_k <= window_n):
            raise ValueError("confirm_k must satisfy 1 <= confirm_k <= window_n")
        self.window_n = window_n
        self.confirm_k = confirm_k
        self.confirm_conf_threshold = confirm_conf_threshold
        self.sticky_confirmation = sticky_confirmation
        self._histories: dict[int, deque[bool]] = {}
        self._confirmed_ids: set[int] = set()

    def reset(self) -> None:
        self._histories.clear()
        self._confirmed_ids.clear()

    def record(self, track_id: int, is_valid_hit: bool) -> tuple[int, bool]:
        """Record one frame observation for ``track_id`` and return ``(hits, confirmed)``."""
        hist = self._histories.get(track_id)
        if hist is None:
            hist = deque(maxlen=self.window_n)
            self._histories[track_id] = hist
        hist.append(bool(is_valid_hit))
        hits = sum(hist)
        confirmed = hits >= self.confirm_k
        if self.sticky_confirmation and track_id in self._confirmed_ids:
            confirmed = True
        if confirmed:
            self._confirmed_ids.add(track_id)
        else:
            self._confirmed_ids.discard(track_id)
        return hits, confirmed

    def prune(self, active_track_ids: set[int]) -> None:
        """Drop history for expired track IDs to keep memory bounded."""
        stale = [tid for tid in self._histories if tid not in active_track_ids]
        for tid in stale:
            del self._histories[tid]
            self._confirmed_ids.discard(tid)


class DroneTracker:
    """Combines ByteTrack association, ignored-class filtering, and K-of-N confirmation."""

    def __init__(
        self,
        config: TrackerConfig,
        ignored_classes: list[str] | set[str] | None = None,
    ) -> None:
        self.config = config
        self.ignored_classes = {
            c.strip().lower() for c in (ignored_classes if ignored_classes is not None else ["bird"])
        }
        self._bytetrack = ByteTrackCore(config)
        self._confirm = TemporalConfirmFilter(
            window_n=config.window_n,
            confirm_k=config.confirm_k,
            confirm_conf_threshold=config.confirm_conf_threshold,
            sticky_confirmation=config.sticky_confirmation,
        )

    def reset(self) -> None:
        self._bytetrack.reset()
        self._confirm.reset()

    def update(
        self,
        detections: list[Detection],
        timestamp_s: float | None = None,
    ) -> list[TrackState]:
        """Update tracks with current-frame detections and evaluate K-of-N confirmation."""
        ts = timestamp_s if timestamp_s is not None else time.monotonic()

        # Defense-in-depth: drop explicitly ignored classes (e.g. birds) before tracking.
        filtered_dets = [
            det
            for det in detections
            if det.class_name.strip().lower() not in self.ignored_classes
        ]

        active_tracks = self._bytetrack.update(filtered_dets, timestamp_s=ts)
        active_ids = {t.track_id for t in active_tracks}
        self._confirm.prune(active_ids)

        states: list[TrackState] = []
        for trk in active_tracks:
            valid_hit = (
                trk.matched_this_frame
                and trk.confidence >= self.config.confirm_conf_threshold
            )
            hits, confirmed = self._confirm.record(trk.track_id, valid_hit)
            states.append(
                TrackState(
                    track_id=trk.track_id,
                    bbox_xyxy=trk.kf.bbox_xyxy,
                    confidence=trk.confidence,
                    class_id=trk.class_id,
                    class_name=trk.class_name,
                    hits_in_window=hits,
                    window_size=self.config.window_n,
                    is_confirmed=confirmed,
                    age=trk.age,
                    misses=trk.misses,
                    timestamp_s=trk.timestamp_s,
                    matched_this_frame=trk.matched_this_frame,
                )
            )

        return states

    @staticmethod
    def confirmed_tracks(tracks: list[TrackState]) -> list[TrackState]:
        """Return only tracks that currently satisfy K-of-N confirmation."""
        return [t for t in tracks if t.is_confirmed]
