from __future__ import annotations

import cv2
import numpy as np

from .types import Detection, TrackState


def _id_color(track_id: int) -> tuple[int, int, int]:
    # 稳定伪随机颜色
    r = (37 * track_id + 97) % 255
    g = (17 * track_id + 53) % 255
    b = (29 * track_id + 193) % 255
    return int(b), int(g), int(r)


def draw_tracking_overlay(
    frame_bgr: np.ndarray,
    track_states: list[TrackState],
    detections: list[Detection] | None = None,
    draw_detections: bool = True,
) -> np.ndarray:
    canvas = frame_bgr.copy()

    if draw_detections and detections is not None:
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox_xyxy]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (160, 160, 160), 1)

    for state in track_states:
        color = _id_color(state.track_id)
        x1, y1, x2, y2 = [int(v) for v in state.bbox_xyxy]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        text = f"ID {state.track_id} | hits={state.hits} | miss={state.time_since_update}"
        cv2.putText(
            canvas,
            text,
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    return canvas
