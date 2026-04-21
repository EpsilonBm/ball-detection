from __future__ import annotations

import numpy as np
from filterpy.kalman import MerweScaledSigmaPoints, UnscentedKalmanFilter


def fx_cv(x: np.ndarray, dt: float) -> np.ndarray:
	"""恒速模型状态转移: x=[u, v, u_dot, v_dot]."""
	f = np.array(
		[[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
		dtype=np.float64,
	)
	return f @ x


def hx_cv(x: np.ndarray) -> np.ndarray:
	"""观测模型: z=[u, v]."""
	return np.array([x[0], x[1]], dtype=np.float64)


def build_q_cv(dt: float, sigma_a2: float) -> np.ndarray:
	"""分段白噪声恒速模型过程噪声矩阵。"""
	dt2 = dt * dt
	dt3 = dt2 * dt
	dt4 = dt2 * dt2
	q = np.array(
		[
			[dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
			[0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
			[dt3 / 2.0, 0.0, dt2, 0.0],
			[0.0, dt3 / 2.0, 0.0, dt2],
		],
		dtype=np.float64,
	)
	return sigma_a2 * q


class UKFMotionFilter:
	"""基于 FilterPy UKF 的二维目标运动滤波器。"""

	def __init__(
		self,
		initial_uv: tuple[float, float],
		initial_velocity_uv: tuple[float, float] = (0.0, 0.0),
		position_var: float = 50.0,
		velocity_var: float = 100.0,
		measurement_var: float = 20.0,
		process_noise_sigma: float = 2.5,
	) -> None:
		self.process_noise_sigma = float(process_noise_sigma)

		points = MerweScaledSigmaPoints(
			n=4,
			alpha=0.1,
			beta=2.0,
			kappa=0.0,
		)
		self.ukf = UnscentedKalmanFilter(
			dim_x=4,
			dim_z=2,
			dt=1.0,
			fx=fx_cv,
			hx=hx_cv,
			points=points,
		)

		self.ukf.x = np.array(
			[initial_uv[0], initial_uv[1], initial_velocity_uv[0], initial_velocity_uv[1]],
			dtype=np.float64,
		)
		self.ukf.P = np.diag([position_var, position_var, velocity_var, velocity_var]).astype(np.float64)
		self.ukf.R = np.eye(2, dtype=np.float64) * float(measurement_var)
		self.ukf.Q = build_q_cv(1.0, self.process_noise_sigma**2)

	def predict(self, dt: float) -> None:
		dt = max(float(dt), 1e-3)
		self.ukf.Q = build_q_cv(dt, self.process_noise_sigma**2)
		self.ukf.predict(dt=dt)

	def update(self, measurement_uv: np.ndarray | tuple[float, float]) -> None:
		z = np.asarray(measurement_uv, dtype=np.float64).reshape(2)
		self.ukf.update(z)

	@property
	def uv(self) -> tuple[float, float]:
		return float(self.ukf.x[0]), float(self.ukf.x[1])

	@property
	def velocity_uv(self) -> tuple[float, float]:
		return float(self.ukf.x[2]), float(self.ukf.x[3])

	@property
	def measurement_covariance(self) -> np.ndarray:
		h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
		return h @ self.ukf.P @ h.T + self.ukf.R

