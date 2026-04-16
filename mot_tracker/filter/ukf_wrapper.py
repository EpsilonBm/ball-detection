"""Unscented Kalman Filter wrapper for constant-velocity image-plane tracking."""

from __future__ import annotations

import numpy as np

try:
    from filterpy.kalman import MerweScaledSigmaPoints
    from filterpy.kalman import UnscentedKalmanFilter as UKF
except ImportError:  # pragma: no cover
    UKF = None
    MerweScaledSigmaPoints = None


def fx_cv(x: np.ndarray, dt: float) -> np.ndarray:
    """Constant-velocity state transition."""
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


def hx_cv(x: np.ndarray) -> np.ndarray:
    """Project state to measurement [u, v]."""
    return np.array([x[0], x[1]], dtype=float)


def build_q_cv(dt: float, sigma_a: float = 5.0) -> np.ndarray:
    """Process noise from white-acceleration model."""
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


class CVUKF:
    """A thin UKF wrapper exposing MOT-friendly properties and methods."""

    def __init__(
        self,
        initial_uv: np.ndarray,
        dt: float = 1.0,
        sigma_a: float = 5.0,
        measurement_std: float = 10.0,
    ) -> None:
        if UKF is None or MerweScaledSigmaPoints is None:
            raise ImportError(
                "filterpy is not installed. Please install dependencies first, "
                "e.g. pip install -r requirements.txt"
            )

        sigma_points = MerweScaledSigmaPoints(n=4, alpha=0.1, beta=2.0, kappa=0.0)
        self.ukf = UKF(dim_x=4, dim_z=2, dt=dt, fx=fx_cv, hx=hx_cv, points=sigma_points)

        self.ukf.x = np.array([initial_uv[0], initial_uv[1], 0.0, 0.0], dtype=float)
        self.ukf.P = np.diag([100.0, 100.0, 400.0, 400.0]).astype(float)
        self.ukf.R = np.diag([measurement_std**2, measurement_std**2]).astype(float)
        self.ukf.Q = build_q_cv(dt=dt, sigma_a=sigma_a)

        self._sigma_a = sigma_a

    def predict(self, dt: float = 1.0) -> None:
        self.ukf.Q = build_q_cv(dt=dt, sigma_a=self._sigma_a)
        self.ukf.predict(dt=dt)

    def update(self, uv: np.ndarray) -> None:
        self.ukf.update(np.asarray(uv, dtype=float))

    @property
    def state(self) -> np.ndarray:
        return self.ukf.x.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self.ukf.P.copy()

    @property
    def predicted_measurement(self) -> np.ndarray:
        return hx_cv(self.ukf.x)

    @property
    def innovation_cov(self) -> np.ndarray:
        h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
        return h @ self.ukf.P @ h.T + self.ukf.R
