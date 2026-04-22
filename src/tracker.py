# -*- coding: utf-8 -*-
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data_association import AssociationConfig, associate_detections_to_tracks, euclidean_second_match
from .tools import Detection, TrackState, bbox_center, bbox_iou
from .track import Track, TrackHyperParams


@dataclass(slots=True)
class TrackerConfig:
	max_coast_frames: int = 10
	min_confirm_hits: int = 2
	high_conf_threshold: float = 0.5
	enable_cascade_association: bool = True
	enable_duplicate_suppression: bool = True
	suppress_duplicates_pre_association: bool = True
	duplicate_iou_threshold: float = 0.75
	duplicate_center_dist_ratio: float = 0.45
	min_birth_confidence: float = 0.45
	birth_block_iou_threshold: float = 0.2
	birth_block_center_dist_ratio: float = 0.6
	birth_block_max_time_since_update: int = 5
	association: AssociationConfig = field(default_factory=AssociationConfig)
	track_hyper: TrackHyperParams = field(default_factory=TrackHyperParams)


class MultiObjectTracker:
	"""多目标追踪调度器：维护轨迹生命周期。"""

	def __init__(self, config: TrackerConfig | None = None) -> None:
		self.config = config or TrackerConfig()
		self.tracks: list[Track] = []
		self._last_matched_track_ids: set[int] = set()
		self._next_track_id = 1

	def update(self, detections: list[Detection], dt: float) -> list[TrackState]:
		"""Execute per-frame tracking update, return matched track snapshots."""
		dt = max(float(dt), 1e-3)

		# 1) 预测
		for trk in self.tracks:
			trk.predict(dt)

		# 1.5) 关联前先去重
		if self.config.enable_duplicate_suppression and self.config.suppress_duplicates_pre_association:
			self._suppress_duplicate_tracks()

		# 1.8) ByteTrack 式分组：高置信度 / 低置信度
		high_conf_threshold = self.config.high_conf_threshold
		high_dets: list[Detection] = []
		high_det_map: list[int] = []
		low_dets: list[Detection] = []
		low_det_map: list[int] = []
		for i, det in enumerate(detections):
			if det.confidence >= high_conf_threshold:
				high_det_map.append(i)
				high_dets.append(det)
			else:
				low_det_map.append(i)
				low_dets.append(det)

		# 2) 一次关联：高置信度检测 vs 所有轨迹
		if self.config.enable_cascade_association:
			matches_local, unmatched_high_local, unmatched_tracks = self._cascade_association(high_dets)
		else:
			matches_local, unmatched_high_local, unmatched_tracks = associate_detections_to_tracks(
				tracks=self.tracks,
				detections=high_dets,
				config=self.config.association,
			)

		# 映射回全局 detection 索引
		matches: list[tuple[int, int]] = [(ti, high_det_map[di]) for ti, di in matches_local]
		unmatched_high_global = [high_det_map[di] for di in unmatched_high_local]

		matched_track_ids = {self.tracks[ti].track_id for ti, _ in matches}

		# 2.5) 欧氏距离二次匹配：高置信度剩余
		if unmatched_high_global and unmatched_tracks:
			m2, unmatched_high_global, unmatched_tracks = euclidean_second_match(
				tracks=self.tracks,
				unmatched_track_indices=unmatched_tracks,
				detections=detections,
				unmatched_det_indices=unmatched_high_global,
				gate_ratio=self.config.association.second_match_euclidean_gate,
			)
			matches.extend(m2)
			matched_track_ids.update(self.tracks[ti].track_id for ti, _ in m2)

		# 2.8) ByteTrack 三次匹配：低置信度检测 vs 仍未匹配的轨迹
		if low_dets and unmatched_tracks:
			low_global = [low_det_map[i] for i in range(len(low_dets))]
			m3, _remaining_low, unmatched_tracks = euclidean_second_match(
				tracks=self.tracks,
				unmatched_track_indices=unmatched_tracks,
				detections=detections,
				unmatched_det_indices=low_global,
				gate_ratio=self.config.association.second_match_euclidean_gate,
			)
			matches.extend(m3)
			matched_track_ids.update(self.tracks[ti].track_id for ti, _ in m3)

		# 3) 更新已匹配
		for trk_idx, det_idx in matches:
			self.tracks[trk_idx].update(detections[det_idx])

		# 4) 仅高置信度未匹配检测可创建新轨迹
		for det_idx in unmatched_high_global:
			det = detections[det_idx]
			if self._should_spawn_track(det):
				self._create_track(det)

		# 5) 删除超时轨迹
		self.tracks = [t for t in self.tracks if not t.is_dead(self.config.max_coast_frames)]

		# 6) 去除重复轨迹
		if self.config.enable_duplicate_suppression:
			self._suppress_duplicate_tracks()

		alive_track_ids = {trk.track_id for trk in self.tracks}
		self._last_matched_track_ids = matched_track_ids & alive_track_ids

		return self.get_matched_track_states(only_confirmed=False)

	def get_track_states(self, only_confirmed: bool = True) -> list[TrackState]:
		"""获取当前存活轨迹快照。"""
		snapshots: list[TrackState] = []
		for trk in self.tracks:
			if only_confirmed:
				is_confirmed = trk.hits >= self.config.min_confirm_hits
				# 允许刚更新的新轨迹提前可见，避免"首帧看不到框"。
				if not is_confirmed and trk.time_since_update > 0:
					continue
			snapshots.append(trk.snapshot())
		return snapshots

	def get_alive_track_states(self, only_confirmed: bool = False) -> list[TrackState]:
		"""当前仍存活的轨迹（可选仅 confirmed）。"""
		return self.get_track_states(only_confirmed=only_confirmed)

	def get_matched_track_states(self, only_confirmed: bool = False) -> list[TrackState]:
		"""仅返回本帧匹配成功的轨迹。"""
		snapshots: list[TrackState] = []
		for trk in self.tracks:
			if trk.track_id not in self._last_matched_track_ids:
				continue
			if only_confirmed and trk.hits < self.config.min_confirm_hits:
				continue
			snapshots.append(trk.snapshot())
		return snapshots

	def _create_track(self, detection: Detection) -> None:
		trk = Track(track_id=self._next_track_id, detection=detection, hyper=self.config.track_hyper)
		self.tracks.append(trk)
		self._next_track_id += 1

	def _cascade_association(
		self,
		detections: list[Detection],
	) -> tuple[list[tuple[int, int]], list[int], list[int]]:
		"""级联关联：先关联 confirmed 轨迹，再关联 tentative 轨迹。"""
		remaining_det_indices = list(range(len(detections)))
		confirmed_track_indices = [
			i for i, trk in enumerate(self.tracks) if trk.hits >= self.config.min_confirm_hits
		]
		tentative_track_indices = [
			i for i, trk in enumerate(self.tracks) if trk.hits < self.config.min_confirm_hits
		]

		matches: list[tuple[int, int]] = []

		m1, remaining_det_indices, unmatched_confirmed = self._associate_subset(
			track_indices=confirmed_track_indices,
			detection_indices=remaining_det_indices,
			detections=detections,
		)
		matches.extend(m1)

		m2, remaining_det_indices, unmatched_tentative = self._associate_subset(
			track_indices=tentative_track_indices,
			detection_indices=remaining_det_indices,
			detections=detections,
		)
		matches.extend(m2)

		unmatched_tracks = sorted(unmatched_confirmed + unmatched_tentative)
		return matches, remaining_det_indices, unmatched_tracks

	def _associate_subset(
		self,
		track_indices: list[int],
		detection_indices: list[int],
		detections: list[Detection],
	) -> tuple[list[tuple[int, int]], list[int], list[int]]:
		if not track_indices:
			return [], detection_indices.copy(), []
		if not detection_indices:
			return [], [], track_indices.copy()

		sub_tracks = [self.tracks[i] for i in track_indices]
		sub_dets = [detections[i] for i in detection_indices]

		sub_matches, sub_unmatched_dets, sub_unmatched_tracks = associate_detections_to_tracks(
			tracks=sub_tracks,
			detections=sub_dets,
			config=self.config.association,
		)

		global_matches = [
			(track_indices[sub_track_idx], detection_indices[sub_det_idx])
			for sub_track_idx, sub_det_idx in sub_matches
		]
		global_unmatched_dets = [detection_indices[sub_det_idx] for sub_det_idx in sub_unmatched_dets]
		global_unmatched_tracks = [track_indices[sub_track_idx] for sub_track_idx in sub_unmatched_tracks]

		return global_matches, global_unmatched_dets, global_unmatched_tracks

	def _track_priority(self, trk: Track) -> tuple[int, int, int, int, int]:
		"""轨迹优先级：更成熟、命中更多、丢失更少、年龄更大、ID更小优先。"""
		is_confirmed = 1 if trk.hits >= self.config.min_confirm_hits else 0
		return (
			is_confirmed,
			trk.hits,
			-trk.time_since_update,
			trk.age,
			-trk.track_id,
		)

	def _bbox_diag(self, bbox: tuple[float, float, float, float]) -> float:
		x1, y1, x2, y2 = bbox
		w = max(1e-6, x2 - x1)
		h = max(1e-6, y2 - y1)
		return float(math.hypot(w, h))

	def _is_spatial_duplicate(
		self,
		bbox_a: tuple[float, float, float, float],
		bbox_b: tuple[float, float, float, float],
	) -> bool:
		iou = bbox_iou(bbox_a, bbox_b)
		if iou >= float(self.config.duplicate_iou_threshold):
			return True

		ca = bbox_center(bbox_a)
		cb = bbox_center(bbox_b)
		dist = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
		diag_a = self._bbox_diag(bbox_a)
		diag_b = self._bbox_diag(bbox_b)
		scale = 0.5 * (diag_a + diag_b)
		return dist <= float(self.config.duplicate_center_dist_ratio) * scale

	def _should_spawn_track(self, detection: Detection) -> bool:
		"""出生门控：降低重复轨迹出生概率。"""
		if detection.confidence < float(self.config.min_birth_confidence):
			return False

		for trk in self.tracks:
			# 仅用"近期活跃"的轨迹阻挡出生，避免陈旧轨迹长期压制新目标
			if trk.time_since_update > int(self.config.birth_block_max_time_since_update):
				continue

			iou = bbox_iou(trk.predicted_bbox, detection.bbox_xyxy)
			if iou >= float(self.config.birth_block_iou_threshold):
				return False

			ct = bbox_center(trk.predicted_bbox)
			cd = bbox_center(detection.bbox_xyxy)
			dist = math.hypot(ct[0] - cd[0], ct[1] - cd[1])
			scale = max(self._bbox_diag(trk.predicted_bbox), self._bbox_diag(detection.bbox_xyxy))
			if dist <= float(self.config.birth_block_center_dist_ratio) * scale:
				return False

		return True

	def _suppress_duplicate_tracks(self) -> None:
		if len(self.tracks) <= 1:
			return

		remove_indices: set[int] = set()

		for i in range(len(self.tracks)):
			if i in remove_indices:
				continue
			for j in range(i + 1, len(self.tracks)):
				if j in remove_indices:
					continue

				if not self._is_spatial_duplicate(self.tracks[i].predicted_bbox, self.tracks[j].predicted_bbox):
					continue

				pri_i = self._track_priority(self.tracks[i])
				pri_j = self._track_priority(self.tracks[j])
				if pri_i >= pri_j:
					remove_indices.add(j)
				else:
					remove_indices.add(i)

		if remove_indices:
			self.tracks = [trk for idx, trk in enumerate(self.tracks) if idx not in remove_indices]

