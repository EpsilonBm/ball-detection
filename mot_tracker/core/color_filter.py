"""HSV based color filtering for decoupled detector validation."""

from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np

from .types import BBox, Detection


def _clip_bbox(bbox: BBox, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(int(x1), width - 1))
    y1 = max(0, min(int(y1), height - 1))
    x2 = max(0, min(int(x2), width - 1))
    y2 = max(0, min(int(y2), height - 1))
    return x1, y1, x2, y2


def verify_color(
    frame_bgr: np.ndarray,
    bbox: BBox,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    threshold_ratio: float = 0.4,
) -> bool:
    """Validate whether enough pixels in bbox fall into HSV range."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _clip_bbox(bbox, w, h)

    if x2 <= x1 or y2 <= y1:
        return False

    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False

    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8)
    upper = np.array(hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(roi_hsv, lower, upper)

    positive_ratio = float(np.count_nonzero(mask)) / float(mask.shape[0] * mask.shape[1])
    return positive_ratio >= threshold_ratio


def filter_detections_by_color(
    frame_bgr: np.ndarray,
    detections: Iterable[Detection],
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    threshold_ratio: float = 0.4,
) -> list[Detection]:
    """Filter detections with HSV occupancy ratio threshold."""
    kept: list[Detection] = []
    for det in detections:
        if verify_color(frame_bgr, det.bbox, hsv_lower, hsv_upper, threshold_ratio=threshold_ratio):
            kept.append(det)
    return kept
