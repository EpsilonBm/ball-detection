from __future__ import annotations

from dataclasses import dataclass, field

from .data_association import AssociationConfig, associate_detections_to_tracks
from .tools import Detection, TrackState
from .track import Track, TrackHyperParams


@dataclass(slots=True)
class TrackerConfig:
	max_coast_frames: int = 30
	min_confirm_hits: int = 2
	association: AssociationConfig = field(default_factory=AssociationConfig)
	track_hyper: TrackHyperParams = field(default_factory=TrackHyperParams)


class MultiObjectTracker:
	"""多目标追踪调度器：维护轨迹生命周期。"""

	def __init__(self, config: TrackerConfig | None = None) -> None:
		self.config = config or TrackerConfig()
		self.tracks: list[Track] = []
		self._next_track_id = 1

	def update(self, detections: list[Detection], dt: float) -> list[TrackState]:
		dt = max(float(dt), 1e-3)

		# 1) 预测
		for trk in self.tracks:
			trk.predict(dt)

		# 2) 关联
		matches, unmatched_dets, _unmatched_tracks = associate_detections_to_tracks(
			tracks=self.tracks,
			detections=detections,
			config=self.config.association,
		)

		# 3) 更新已匹配
		for trk_idx, det_idx in matches:
			self.tracks[trk_idx].update(detections[det_idx])

		# 4) 为未匹配检测创建新轨迹
		for det_idx in unmatched_dets:
			self._create_track(detections[det_idx])

		# 5) 删除超时轨迹
		self.tracks = [t for t in self.tracks if not t.is_dead(self.config.max_coast_frames)]

		return self.get_track_states(only_confirmed=True)

	def get_track_states(self, only_confirmed: bool = True) -> list[TrackState]:
		snapshots: list[TrackState] = []
		for trk in self.tracks:
			if only_confirmed:
				is_confirmed = trk.hits >= self.config.min_confirm_hits
				# 允许刚更新的新轨迹提前可见，避免“首帧看不到框”。
				if not is_confirmed and trk.time_since_update > 0:
					continue
			snapshots.append(trk.snapshot())
		return snapshots

	def _create_track(self, detection: Detection) -> None:
		trk = Track(track_id=self._next_track_id, detection=detection, hyper=self.config.track_hyper)
		self.tracks.append(trk)
		self._next_track_id += 1

