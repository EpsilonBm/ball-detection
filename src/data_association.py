from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tools import Detection
from .track import Track


@dataclass(slots=True)
class AssociationConfig:
	mahalanobis_gate: float = 16.0
	second_match_euclidean_gate: float = 1.5
	invalid_cost: float = 1e6


def mahalanobis_squared(
	measurement_uv: np.ndarray,
	predicted_uv: np.ndarray,
	covariance: np.ndarray,
) -> float:
	d = (measurement_uv - predicted_uv).reshape(2, 1)
	inv_cov = np.linalg.pinv(covariance)
	return float((d.T @ inv_cov @ d).squeeze())


def build_cost_matrix(
	tracks: list[Track],
	detections: list[Detection],
	config: AssociationConfig,
) -> np.ndarray:
	n_tracks = len(tracks)
	n_dets = len(detections)

	if n_tracks == 0 or n_dets == 0:
		return np.zeros((n_tracks, n_dets), dtype=np.float64)

	cost = np.full((n_tracks, n_dets), fill_value=config.invalid_cost, dtype=np.float64)

	for ti, track in enumerate(tracks):
		pred_uv = np.asarray(track.measurement_uv, dtype=np.float64)
		cov = np.asarray(track.measurement_covariance, dtype=np.float64)

		for di, det in enumerate(detections):
			m2 = mahalanobis_squared(det.center_uv, pred_uv, cov)
			if m2 > config.mahalanobis_gate:
				continue
			cost[ti, di] = m2

	return cost


def associate_detections_to_tracks(
	tracks: list[Track],
	detections: list[Detection],
	config: AssociationConfig,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
	"""返回 (matches, unmatched_detections, unmatched_tracks)。

	- matches 元素是 (track_index, det_index)
	"""
	n_tracks = len(tracks)
	n_dets = len(detections)

	if n_tracks == 0:
		return [], list(range(n_dets)), []
	if n_dets == 0:
		return [], [], list(range(n_tracks))

	cost = build_cost_matrix(tracks, detections, config)
	track_indices, det_indices = linear_sum_assignment(cost)

	unmatched_tracks = set(range(n_tracks))
	unmatched_dets = set(range(n_dets))
	matches: list[tuple[int, int]] = []

	for ti, di in zip(track_indices.tolist(), det_indices.tolist()):
		if cost[ti, di] >= config.invalid_cost:
			continue
		matches.append((ti, di))
		unmatched_tracks.discard(ti)
		unmatched_dets.discard(di)

	return matches, sorted(unmatched_dets), sorted(unmatched_tracks)


def _bbox_diag(bbox: tuple[float, float, float, float]) -> float:
	x1, y1, x2, y2 = bbox
	w = max(1e-6, x2 - x1)
	h = max(1e-6, y2 - y1)
	return float((w**2 + h**2) ** 0.5)


def euclidean_second_match(
	tracks: list[Track],
	unmatched_track_indices: list[int],
	detections: list[Detection],
	unmatched_det_indices: list[int],
	gate_ratio: float = 1.5,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
	"""对一次匹配剩余的 track 和 detection 用欧氏距离做二次匹配。

	gate_ratio: 中心距离 / 框对角线均值 的阈值。
	"""
	n_t = len(unmatched_track_indices)
	n_d = len(unmatched_det_indices)
	if n_t == 0 or n_d == 0:
		return [], unmatched_det_indices.copy(), unmatched_track_indices.copy()

	INF = 1e6
	cost = np.full((n_t, n_d), fill_value=INF, dtype=np.float64)

	for si, ti in enumerate(unmatched_track_indices):
		trk = tracks[ti]
		pred_uv = np.asarray(trk.measurement_uv, dtype=np.float64)
		trk_diag = _bbox_diag(trk.predicted_bbox)

		for sj, di in enumerate(unmatched_det_indices):
			det = detections[di]
			det_diag = _bbox_diag(det.bbox_xyxy)
			scale = 0.5 * (trk_diag + det_diag)

			dist = float(np.linalg.norm(det.center_uv - pred_uv))
			if dist > gate_ratio * scale:
				continue
			cost[si, sj] = dist

	row_ind, col_ind = linear_sum_assignment(cost)

	matches: list[tuple[int, int]] = []
	remaining_tracks = set(range(n_t))
	remaining_dets = set(range(n_d))

	for r, c in zip(row_ind.tolist(), col_ind.tolist()):
		if cost[r, c] >= INF:
			continue
		matches.append((unmatched_track_indices[r], unmatched_det_indices[c]))
		remaining_tracks.discard(r)
		remaining_dets.discard(c)

	still_unmatched_tracks = [unmatched_track_indices[i] for i in sorted(remaining_tracks)]
	still_unmatched_dets = [unmatched_det_indices[i] for i in sorted(remaining_dets)]
	return matches, still_unmatched_dets, still_unmatched_tracks

