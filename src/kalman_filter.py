from __future__ import annotations

import numpy as np


def build_f_cv8(dt: float) -> np.ndarray:
	"""8维恒速状态转移矩阵。

	状态定义: [u, v, w, h, u_dot, v_dot, w_dot, h_dot]
	"""
	f = np.eye(8, dtype=np.float64)
	f[0, 4] = dt
	f[1, 5] = dt
	f[2, 6] = dt
	f[3, 7] = dt
	return f


def build_h_xywh() -> np.ndarray:
	"""测量矩阵: z=[u, v, w, h]。"""
	h = np.zeros((4, 8), dtype=np.float64)
	h[0, 0] = 1.0
	h[1, 1] = 1.0
	h[2, 2] = 1.0
	h[3, 3] = 1.0
	return h


def build_q_cv8(dt: float, sigma_a2: float) -> np.ndarray:
	"""8维恒速模型过程噪声矩阵（分段白噪声）。"""
	dt2 = dt * dt
	dt3 = dt2 * dt
	dt4 = dt2 * dt2
	q1 = np.array([[dt4 / 4.0, dt3 / 2.0], [dt3 / 2.0, dt2]], dtype=np.float64) * sigma_a2

	q = np.zeros((8, 8), dtype=np.float64)
	for pos_idx, vel_idx in ((0, 4), (1, 5), (2, 6), (3, 7)):
		q[pos_idx, pos_idx] = q1[0, 0]
		q[pos_idx, vel_idx] = q1[0, 1]
		q[vel_idx, pos_idx] = q1[1, 0]
		q[vel_idx, vel_idx] = q1[1, 1]
	return q


_MIN_P_DIAG = np.array([25, 25, 10, 10, 50, 50, 25, 25], dtype=np.float64)


class KFMotionFilter:
	"""8维线性KF运动滤波器（SORT风格xywh+velocity）。"""

	def __init__(
		self,
		initial_uvwh: tuple[float, float, float, float],
		initial_velocity_uvwh: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
		position_var: float = 50.0,
		size_var: float | None = None,
		velocity_var: float = 100.0,
		size_velocity_var: float | None = None,
		measurement_var: float = 20.0,
		measurement_var_size: float | None = None,
		process_noise_sigma: float = 2.5,
	) -> None:
		self.process_noise_sigma = float(process_noise_sigma)
		self.h = build_h_xywh()

		size_var = float(position_var if size_var is None else size_var)
		size_velocity_var = float(velocity_var if size_velocity_var is None else size_velocity_var)
		measurement_var_size = float(measurement_var if measurement_var_size is None else measurement_var_size)

		u, v, w, h = initial_uvwh
		ud, vd, wd, hd = initial_velocity_uvwh
		self.x = np.array([u, v, w, h, ud, vd, wd, hd], dtype=np.float64)
		self.p = np.diag(
			[
				float(position_var),
				float(position_var),
				size_var,
				size_var,
				float(velocity_var),
				float(velocity_var),
				size_velocity_var,
				size_velocity_var,
			]
		).astype(np.float64)
		self.r = np.diag(
			[
				float(measurement_var),
				float(measurement_var),
				measurement_var_size,
				measurement_var_size,
			]
		).astype(np.float64)
		self.q = build_q_cv8(1.0, self.process_noise_sigma**2)

	def predict(self, dt: float) -> None:
		dt = max(float(dt), 1e-3)
		f = build_f_cv8(dt)
		self.q = build_q_cv8(dt, self.process_noise_sigma**2)
		self.x = f @ self.x
		self.p = f @ self.p @ f.T + self.q

		self.x[2] = max(self.x[2], 1.0)
		self.x[3] = max(self.x[3], 1.0)
		self._clamp_p()

	def update(self, measurement_uvwh: np.ndarray | tuple[float, float, float, float]) -> None:
		z = np.asarray(measurement_uvwh, dtype=np.float64).reshape(4)
		z[2] = max(z[2], 1.0)
		z[3] = max(z[3], 1.0)

		y = z - self.h @ self.x
		s = self.h @ self.p @ self.h.T + self.r
		k = self.p @ self.h.T @ np.linalg.pinv(s)

		self.x = self.x + k @ y
		i = np.eye(8, dtype=np.float64)
		self.p = (i - k @ self.h) @ self.p

		self.x[2] = max(self.x[2], 1.0)
		self.x[3] = max(self.x[3], 1.0)
		self._clamp_p()

	def _clamp_p(self) -> None:
		idx = np.arange(8)
		self.p[idx, idx] = np.maximum(self.p[idx, idx], _MIN_P_DIAG)

	@property
	def uv(self) -> tuple[float, float]:
		return float(self.x[0]), float(self.x[1])

	@property
	def wh(self) -> tuple[float, float]:
		return float(self.x[2]), float(self.x[3])

	@property
	def uvwh(self) -> tuple[float, float, float, float]:
		return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])

	@property
	def velocity_uv(self) -> tuple[float, float]:
		return float(self.x[4]), float(self.x[5])

	@property
	def measurement_covariance(self) -> np.ndarray:
		h_uv = np.zeros((2, 8), dtype=np.float64)
		h_uv[0, 0] = 1.0
		h_uv[1, 1] = 1.0
		r_uv = self.r[:2, :2]
		return h_uv @ self.p @ h_uv.T + r_uv


# 为了兼容历史调用，保留别名
UKFMotionFilter = KFMotionFilter

