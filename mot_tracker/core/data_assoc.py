"""Data association via Hungarian matching + Mahalanobis gating."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import BBox, Detection, TrackSnapshot


def iou_xyxy(box_a: BBox, box_b: BBox) -> float:
    """Compute IoU between two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def mahalanobis_squared(z: np.ndarray, z_hat: np.ndarray, innovation_cov: np.ndarray) -> float:
    """Compute squared Mahalanobis distance."""
    d = (z - z_hat).reshape(2, 1)
    try:
        inv_cov = np.linalg.inv(innovation_cov)
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(innovation_cov)
    value = float((d.T @ inv_cov @ d).squeeze())
    return max(0.0, value)


def associate_detections_to_tracks(
    tracks: list[TrackSnapshot],
    detections: list[Detection],
    mahalanobis_weight: float = 0.8,
    iou_weight: float = 0.2,
    max_mahalanobis_sq: float = 9.48,
    invalid_cost: float = 1e6,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Associate detections to tracks using weighted costs + gating.

    Returns:
        matches: list[(track_index, detection_index)]
        unmatched_track_indices
        unmatched_detection_indices
    """
    if not tracks:
        return [], [], list(range(len(detections)))
    if not detections:
        return [], list(range(len(tracks))), []

    n_t, n_d = len(tracks), len(detections)
    cost = np.full((n_t, n_d), invalid_cost, dtype=float)

    for ti, t in enumerate(tracks):
        for di, d in enumerate(detections):
            z = d.center
            md2 = mahalanobis_squared(z, t.predicted_measurement, t.innovation_cov)
            if math.isnan(md2) or md2 > max_mahalanobis_sq:
                continue

            iou_cost = 1.0 - iou_xyxy(t.bbox, d.bbox)
            cost[ti, di] = mahalanobis_weight * md2 + iou_weight * iou_cost

    track_indices, det_indices = linear_sum_assignment(cost)

    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for ti, di in zip(track_indices.tolist(), det_indices.tolist()):
        if cost[ti, di] >= invalid_cost:
            continue
        matches.append((ti, di))
        matched_tracks.add(ti)
        matched_dets.add(di)

    unmatched_tracks = [i for i in range(n_t) if i not in matched_tracks]
    unmatched_dets = [i for i in range(n_d) if i not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets
