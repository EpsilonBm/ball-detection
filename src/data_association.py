from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tools import Detection, bbox_iou
from .track import Track


@dataclass(slots=True)
class AssociationConfig:
	w_mahalanobis: float = 0.8
	w_iou: float = 0.2
	mahalanobis_gate: float = 9.48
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
		pred_box = track.predicted_bbox

		for di, det in enumerate(detections):
			m2 = mahalanobis_squared(det.center_uv, pred_uv, cov)
			if m2 > config.mahalanobis_gate:
				continue

			iou = bbox_iou(pred_box, det.bbox_xyxy)

			normalized_mahal = min(m2, config.mahalanobis_gate) / max(config.mahalanobis_gate, 1e-12)
			iou_cost = 1.0 - iou
			fused = config.w_mahalanobis * normalized_mahal + config.w_iou * iou_cost

			cost[ti, di] = float(fused)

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

