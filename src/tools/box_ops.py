from __future__ import annotations

from .types import BBoxXYXY


def clip_bbox_xyxy(bbox: BBoxXYXY, width: int, height: int) -> BBoxXYXY:
    x1, y1, x2, y2 = bbox
    x1 = float(min(max(x1, 0.0), max(width - 1, 0)))
    y1 = float(min(max(y1, 0.0), max(height - 1, 0)))
    x2 = float(min(max(x2, 0.0), max(width - 1, 0)))
    y2 = float(min(max(y2, 0.0), max(height - 1, 0)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def bbox_center(bbox: BBoxXYXY) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def bbox_from_center_wh(center_uv: tuple[float, float], width: float, height: float) -> BBoxXYXY:
    cx, cy = center_uv
    half_w = max(width, 1e-6) * 0.5
    half_h = max(height, 1e-6) * 0.5
    return (
        float(cx - half_w),
        float(cy - half_h),
        float(cx + half_w),
        float(cy + half_h),
    )


def bbox_iou(box_a: BBoxXYXY, box_b: BBoxXYXY) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 1e-12:
        return 0.0
    return float(inter_area / union)
