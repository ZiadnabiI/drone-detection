"""Detection, motion-gated ROI proposal, tracking, and confirmation modules."""

from src.detection.detector import Detection, DroneDetector, detect_backend, nms_xyxy
from src.detection.motion_roi import MotionROI, MotionROIGenerator
from src.detection.tracker import (
    ByteTrackCore,
    DroneTracker,
    TemporalConfirmFilter,
    TrackState,
)

__all__ = [
    "ByteTrackCore",
    "Detection",
    "DroneDetector",
    "DroneTracker",
    "MotionROI",
    "MotionROIGenerator",
    "TemporalConfirmFilter",
    "TrackState",
    "detect_backend",
    "nms_xyxy",
]
