"""Shared data structures for the tracking pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


BBox = Tuple[float, float, float, float]


@dataclass(slots=True)
class Detection:
    """A detector output record."""

    bbox: BBox
    confidence: float
    class_id: int | None = None
    class_name: str | None = None

    @property
    def center(self) -> np.ndarray:
        x1, y1, x2, y2 = self.bbox
        return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=float)


@dataclass(slots=True)
class TrackSnapshot:
    """Prediction view used in data association."""

    track_id: int
    bbox: BBox
    predicted_measurement: np.ndarray
    innovation_cov: np.ndarray
