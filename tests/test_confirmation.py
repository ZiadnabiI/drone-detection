"""Unit tests for ByteTrack association and K-of-N temporal confirmation logic."""

from __future__ import annotations

from src.config import TrackerConfig
from src.detection.detector import Detection
from src.detection.tracker import DroneTracker, TemporalConfirmFilter


def _det(
    box: tuple[float, float, float, float],
    conf: float = 0.8,
    class_id: int = 1,
    class_name: str = "Drone",
) -> Detection:
    return Detection(
        bbox_xyxy=box,
        confidence=conf,
        class_id=class_id,
        class_name=class_name,
    )


def test_single_frame_noise_never_confirms() -> None:
    cfg = TrackerConfig(window_n=10, confirm_k=5, confirm_conf_threshold=0.35)
    tracker = DroneTracker(cfg)

    tracks = tracker.update([_det((100, 100, 140, 140), conf=0.92)], timestamp_s=0.0)
    assert len(tracks) == 1
    assert tracks[0].is_confirmed is False
    assert tracks[0].hits_in_window == 1
    assert tracker.confirmed_tracks(tracks) == []

    # Subsequent empty frames must never confirm the noise track
    for i in range(1, 10):
        tracks = tracker.update([], timestamp_s=float(i) * 0.033)
        assert all(not t.is_confirmed for t in tracks)


def test_k_of_n_confirmation_and_sliding_window_drop() -> None:
    cfg = TrackerConfig(
        window_n=6,
        confirm_k=4,
        confirm_conf_threshold=0.40,
        track_high_thresh=0.35,
        track_low_thresh=0.15,
        new_track_thresh=0.35,
        max_age_frames=10,
        sticky_confirmation=False,
    )
    tracker = DroneTracker(cfg)
    box = (200.0, 150.0, 240.0, 190.0)

    # First 3 hits: still tentative
    for i in range(3):
        tracks = tracker.update([_det(box, conf=0.75)], timestamp_s=i * 0.05)
        assert len(tracks) == 1
        assert tracks[0].hits_in_window == i + 1
        assert tracks[0].is_confirmed is False

    # 4th hit confirms the track
    tracks = tracker.update([_det(box, conf=0.75)], timestamp_s=0.15)
    assert len(tracks) == 1
    assert tracks[0].hits_in_window == 4
    assert tracks[0].is_confirmed is True
    track_id = tracks[0].track_id

    # 2 missed frames keep 4 hits in last 6 -> still confirmed
    for step in range(2):
        tracks = tracker.update([], timestamp_s=0.20 + step * 0.05)
        assert tracks[0].track_id == track_id
        assert tracks[0].hits_in_window == 4
        assert tracks[0].is_confirmed is True

    # 3rd missed frame drops oldest hit -> 3 of 6 -> unconfirmed
    tracks = tracker.update([], timestamp_s=0.30)
    assert tracks[0].track_id == track_id
    assert tracks[0].hits_in_window == 3
    assert tracks[0].is_confirmed is False


def test_low_conf_keeps_track_alive_without_counting_as_confirm_hit() -> None:
    cfg = TrackerConfig(
        window_n=5,
        confirm_k=3,
        track_high_thresh=0.35,
        track_low_thresh=0.15,
        new_track_thresh=0.35,
        confirm_conf_threshold=0.50,
    )
    tracker = DroneTracker(cfg)
    box = (50.0, 50.0, 90.0, 90.0)

    # Seed track with high score
    tracks = tracker.update([_det(box, conf=0.80)], timestamp_s=0.0)
    tid = tracks[0].track_id
    assert tracks[0].hits_in_window == 1

    # Low-score ByteTrack pass matches the track (misses == 0) but below confirm_conf_threshold
    tracks = tracker.update([_det(box, conf=0.25)], timestamp_s=0.05)
    assert tracks[0].track_id == tid
    assert tracks[0].misses == 0
    assert tracks[0].hits_in_window == 1
    assert tracks[0].is_confirmed is False


def test_bird_class_is_strictly_ignored() -> None:
    cfg = TrackerConfig(window_n=5, confirm_k=2, confirm_conf_threshold=0.3)
    tracker = DroneTracker(cfg, ignored_classes=["bird"])

    for i in range(6):
        tracks = tracker.update(
            [
                _det((10, 10, 40, 40), conf=0.95, class_id=14, class_name="bird"),
                _det((80, 80, 110, 110), conf=0.95, class_id=14, class_name="Bird"),
            ],
            timestamp_s=i * 0.03,
        )
        assert tracks == []


def test_sticky_confirmation_and_history_pruning() -> None:
    filt = TemporalConfirmFilter(window_n=4, confirm_k=2, sticky_confirmation=True)
    assert filt.record(1, True) == (1, False)
    assert filt.record(1, True) == (2, True)
    for _ in range(4):
        hits, confirmed = filt.record(1, False)
    assert hits == 0
    assert confirmed is True

    filt.prune(active_track_ids=set())
    assert filt.record(1, False) == (0, False)


def test_multi_track_isolation_and_expiration() -> None:
    cfg = TrackerConfig(window_n=5, confirm_k=3, max_age_frames=2)
    tracker = DroneTracker(cfg)

    box_a = (10.0, 20.0, 50.0, 60.0)
    box_b = (400.0, 300.0, 440.0, 340.0)

    for i in range(3):
        tracks = tracker.update(
            [_det(box_a, conf=0.8), _det(box_b, conf=0.8)],
            timestamp_s=i * 0.03,
        )
        assert len(tracks) == 2

    ids = {t.track_id for t in tracks}
    assert len(ids) == 2
    assert all(t.is_confirmed for t in tracks)

    # Drop box_b until expired while keeping box_a active
    id_a = next(t.track_id for t in tracks if t.bbox_xyxy[0] < 100)
    for i in range(3, 7):
        tracks = tracker.update([_det(box_a, conf=0.8)], timestamp_s=i * 0.03)

    assert len(tracks) == 1
    assert tracks[0].track_id == id_a
    assert tracks[0].is_confirmed is True
