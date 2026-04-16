"""Track entity class."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mot_tracker.core.types import BBox, Detection, TrackSnapshot
from mot_tracker.filter.ukf_wrapper import CVUKF


def _bbox_center(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5


def _bbox_wh(bbox: BBox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return max(1.0, x2 - x1), max(1.0, y2 - y1)


def _bbox_from_center_wh(center_u: float, center_v: float, width: float, height: float) -> BBox:
    half_w = width * 0.5
    half_h = height * 0.5
    return (center_u - half_w, center_v - half_h, center_u + half_w, center_v + half_h)


@dataclass(slots=True)
class Track:
    """Single-target state holder."""

    track_id: int
    ukf: CVUKF
    bbox: BBox
    label: str | None = None
    confidence: float = 0.0
    age: int = 0
    hits: int = 0
    time_since_update: int = 0

    @classmethod
    def from_detection(cls, track_id: int, detection: Detection) -> "Track":
        ukf = CVUKF(initial_uv=detection.center)
        return cls(
            track_id=track_id,
            ukf=ukf,
            bbox=detection.bbox,
            label=detection.class_name,
            confidence=detection.confidence,
            age=1,
            hits=1,
            time_since_update=0,
        )

    def predict(self, dt: float) -> None:
        self.ukf.predict(dt=dt)
        self.age += 1
        self.time_since_update += 1

        u, v = self.ukf.predicted_measurement
        w, h = _bbox_wh(self.bbox)
        self.bbox = _bbox_from_center_wh(center_u=float(u), center_v=float(v), width=w, height=h)

    def update(self, detection: Detection) -> None:
        self.ukf.update(detection.center)
        self.bbox = detection.bbox
        self.label = detection.class_name
        self.confidence = detection.confidence
        self.time_since_update = 0
        self.hits += 1

    def snapshot(self) -> TrackSnapshot:
        return TrackSnapshot(
            track_id=self.track_id,
            bbox=self.bbox,
            predicted_measurement=self.ukf.predicted_measurement,
            innovation_cov=self.ukf.innovation_cov,
        )

    def to_dict(self) -> dict:
        u, v = _bbox_center(self.bbox)
        return {
            "id": self.track_id,
            "bbox": self.bbox,
            "center": (u, v),
            "label": self.label,
            "confidence": self.confidence,
            "age": self.age,
            "hits": self.hits,
            "time_since_update": self.time_since_update,
            "state": self.ukf.state.tolist(),
        }
