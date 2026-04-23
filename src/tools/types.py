from __future__ import annotations

from dataclasses import dataclass

import numpy as np


type BBoxXYXY = tuple[float, float, float, float]


@dataclass(slots=True)
class Detection:
    """单个检测结果。"""

    bbox_xyxy: BBoxXYXY
    confidence: float
    class_id: int = 0
    color_ratio: float | None = None

    @property
    def center_uv(self) -> np.ndarray:
        x1, y1, x2, y2 = self.bbox_xyxy
        return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float64)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])


@dataclass(slots=True)
class TrackState:
    """用于可视化/输出的轻量轨迹快照。"""

    track_id: int
    bbox_xyxy: BBoxXYXY
    uv: tuple[float, float]
    velocity_uv: tuple[float, float]
    confidence: float
    age: int
    hits: int
    time_since_update: int
