from __future__ import annotations

import cv2
import numpy as np

from .box_ops import clip_bbox_xyxy
from .types import BBoxXYXY


def verify_color_ratio(
    frame_bgr: np.ndarray,
    bbox_xyxy: BBoxXYXY,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
) -> float:
    """返回检测框内颜色掩码占比（0~1）。"""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = clip_bbox_xyxy(bbox_xyxy, width=w, height=h)
    ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    roi = frame_bgr[iy1:iy2, ix1:ix2]
    if roi.size == 0:
        return 0.0

    roi_hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(roi_hsv, np.array(hsv_lower), np.array(hsv_upper))
    positive = float(np.count_nonzero(mask))
    total = float(mask.shape[0] * mask.shape[1])
    if total <= 1e-12:
        return 0.0
    return positive / total


def passes_color_threshold(
    frame_bgr: np.ndarray,
    bbox_xyxy: BBoxXYXY,
    hsv_lower: tuple[int, int, int],
    hsv_upper: tuple[int, int, int],
    min_ratio: float,
) -> tuple[bool, float]:
    ratio = verify_color_ratio(frame_bgr, bbox_xyxy, hsv_lower, hsv_upper)
    return ratio >= min_ratio, ratio
