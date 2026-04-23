from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .kalman_filter import KFMotionFilter
from .tools import Detection, TrackState, bbox_from_center_wh


@dataclass(slots=True)
class TrackHyperParams:
	process_noise_sigma: float = 5.0
	initial_position_var: float = 50.0
	initial_size_var: float | None = None
	initial_velocity_var: float = 100.0
	initial_size_velocity_var: float | None = None
	measurement_var: float = 10.0
	measurement_var_size: float | None = None
	size_momentum: float = 0.9


class Track:
	"""单目标轨迹实体：维护8维KF与生命周期。"""

	def __init__(self, track_id: int, detection: Detection, hyper: TrackHyperParams | None = None) -> None:
		self.track_id = int(track_id)
		self.hyper = hyper or TrackHyperParams()

		init_uv = tuple(detection.center_uv.tolist())
		self.filter = KFMotionFilter(
			initial_uvwh=(
				float(init_uv[0]),
				float(init_uv[1]),
				max(float(detection.width), 1.0),
				max(float(detection.height), 1.0),
			),
			position_var=self.hyper.initial_position_var,
			size_var=self.hyper.initial_size_var,
			velocity_var=self.hyper.initial_velocity_var,
			size_velocity_var=self.hyper.initial_size_velocity_var,
			measurement_var=self.hyper.measurement_var,
			measurement_var_size=self.hyper.measurement_var_size,
			process_noise_sigma=self.hyper.process_noise_sigma,
		)

		self.last_confidence = float(detection.confidence)

		self.age = 1
		self.hits = 1
		self.time_since_update = 0

	def predict(self, dt: float) -> None:
		self.filter.predict(dt)
		self.age += 1
		self.time_since_update += 1

	def update(self, detection: Detection) -> None:
		uv = detection.center_uv
		self.filter.update(
			(
				float(uv[0]),
				float(uv[1]),
				max(float(detection.width), 1.0),
				max(float(detection.height), 1.0),
			)
		)

		self.last_confidence = float(detection.confidence)
		self.hits += 1
		self.time_since_update = 0

	@property
	def uv(self) -> tuple[float, float]:
		return self.filter.uv

	@property
	def velocity_uv(self) -> tuple[float, float]:
		return self.filter.velocity_uv

	@property
	def measurement_uv(self) -> tuple[float, float]:
		return self.filter.uv

	@property
	def measurement_covariance(self) -> np.ndarray:
		return self.filter.measurement_covariance

	@property
	def predicted_bbox(self) -> tuple[float, float, float, float]:
		u, v, w, h = self.filter.uvwh
		return bbox_from_center_wh((u, v), w, h)

	def is_dead(self, max_coast_frames: int) -> bool:
		return self.time_since_update > max_coast_frames

	def snapshot(self) -> TrackState:
		return TrackState(
			track_id=self.track_id,
			bbox_xyxy=self.predicted_bbox,
			uv=self.uv,
			velocity_uv=self.velocity_uv,
			confidence=self.last_confidence,
			age=self.age,
			hits=self.hits,
			time_since_update=self.time_since_update,
		)

