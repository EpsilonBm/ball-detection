"""Core utilities for detection, filtering and association."""

from .color_filter import filter_detections_by_color, verify_color
from .types import Detection, TrackSnapshot

__all__ = [
    "Detection",
    "TrackSnapshot",
    "verify_color",
    "filter_detections_by_color",
]
