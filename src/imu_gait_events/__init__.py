"""Detect gait events from a thigh-worn IMU and evaluate them on public data."""

from imu_gait_events.detect import DetectionResult, detect
from imu_gait_events.metrics import EventScores, match_events

__version__ = "0.1.1"

__all__ = [
    "DetectionResult",
    "EventScores",
    "detect",
    "match_events",
    "__version__",
]
