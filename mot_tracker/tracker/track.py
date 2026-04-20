"""Track entity class."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from filterpy.kalman import MerweScaledSigmaPoints
from filterpy.kalman import UnscentedKalmanFilter as UKF

from mot_tracker.core.types import BBox, Detection, TrackSnapshot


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


def _fx_cv(x: np.ndarray, dt: float) -> np.ndarray:
    f = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return f @ x


def _hx_cv(x: np.ndarray) -> np.ndarray:
    return np.array([x[0], x[1]], dtype=float)


def _build_q_cv(dt: float, sigma_a: float = 5.0) -> np.ndarray:
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt3 * dt
    q = np.array(
        [
            [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
            [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
            [dt3 / 2.0, 0.0, dt2, 0.0],
            [0.0, dt3 / 2.0, 0.0, dt2],
        ],
        dtype=float,
    )
    return (sigma_a**2) * q


def _create_ukf(
    initial_uv: np.ndarray,
    dt: float = 1.0,
    sigma_a: float = 5.0,
    measurement_std: float = 10.0,
) -> tuple[Any, float]:
    points = MerweScaledSigmaPoints(n=4, alpha=0.1, beta=2.0, kappa=0.0)
    ukf = UKF(dim_x=4, dim_z=2, dt=dt, fx=_fx_cv, hx=_hx_cv, points=points)

    ukf.x = np.array([initial_uv[0], initial_uv[1], 0.0, 0.0], dtype=float)
    ukf.P = np.diag([100.0, 100.0, 400.0, 400.0]).astype(float)
    ukf.R = np.diag([measurement_std**2, measurement_std**2]).astype(float)
    ukf.Q = _build_q_cv(dt=dt, sigma_a=sigma_a)
    return ukf, sigma_a


@dataclass(slots=True)
class Track:
    """Single-target state holder."""

    track_id: int
    ukf: Any
    sigma_a: float
    bbox: BBox
    label: str | None = None
    confidence: float = 0.0
    age: int = 0
    hits: int = 0
    time_since_update: int = 0

    @classmethod
    def from_detection(cls, track_id: int, detection: Detection) -> "Track":
        ukf, sigma_a = _create_ukf(initial_uv=detection.center)
        return cls(
            track_id=track_id,
            ukf=ukf,
            sigma_a=sigma_a,
            bbox=detection.bbox,
            label=detection.class_name,
            confidence=detection.confidence,
            age=1,
            hits=1,
            time_since_update=0,
        )

    def predict(self, dt: float) -> None:
        self.ukf.Q = _build_q_cv(dt=dt, sigma_a=self.sigma_a)
        self.ukf.predict(dt=dt)
        self.age += 1
        self.time_since_update += 1

        u, v = self.predicted_measurement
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
            predicted_measurement=self.predicted_measurement,
            innovation_cov=self.innovation_cov,
        )

    @property
    def predicted_measurement(self) -> np.ndarray:
        return _hx_cv(self.ukf.x)

    @property
    def innovation_cov(self) -> np.ndarray:
        h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
        return h @ self.ukf.P @ h.T + self.ukf.R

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
            "state": self.ukf.x.tolist(),
        }
