"""Main pipeline runtime for video MOT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2

from mot_tracker.core.color_filter import filter_detections_by_color
from mot_tracker.core.yolo_infer import YOLODetector
from mot_tracker.tracker.multi_tracker import MultiObjectTracker


@dataclass(slots=True)
class PipelineConfig:
    video_source: str | int
    model_path: str = "yolo26n.pt"
    dt: float = 1.0
    show_window: bool = True
    conf_thres: float = 0.25
    iou_thres: float = 0.7
    max_coast_frames: int = 30
    min_confirmed_hits: int = 2
    enable_color_filter: bool = True
    hsv_lower: tuple[int, int, int] = (35, 50, 50)
    hsv_upper: tuple[int, int, int] = (85, 255, 255)
    color_ratio_thres: float = 0.4


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_project_path(value: str) -> str:
    """Resolve path with project root as fallback."""
    path = Path(value)
    if path.is_absolute() or path.exists():
        return str(path)
    return str(PROJECT_ROOT / value)


def _normalize_video_source(video_source: str | int) -> str | int:
    if isinstance(video_source, int):
        return video_source
    if isinstance(video_source, str) and video_source.isdigit():
        return int(video_source)
    return _resolve_project_path(str(video_source))


def _draw_track(frame, track) -> None:
    x1, y1, x2, y2 = [int(v) for v in track.bbox]
    color = (0, 255, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame,
        f"ID {track.track_id}",
        (x1, max(0, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        1,
        cv2.LINE_AA,
    )


def run_pipeline(cfg: PipelineConfig) -> None:
    model_path = _resolve_project_path(cfg.model_path)
    video_source = _normalize_video_source(cfg.video_source)

    detector = YOLODetector(model_path=model_path, conf=cfg.conf_thres, iou=cfg.iou_thres)
    tracker = MultiObjectTracker(
        max_coast_frames=cfg.max_coast_frames,
        min_confirmed_hits=cfg.min_confirmed_hits,
    )

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {video_source}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detector.infer(frame)
        if cfg.enable_color_filter:
            detections = filter_detections_by_color(
                frame,
                detections,
                hsv_lower=cfg.hsv_lower,
                hsv_upper=cfg.hsv_upper,
                threshold_ratio=cfg.color_ratio_thres,
            )

        active_tracks = tracker.step(detections=detections, dt=cfg.dt)

        for track in active_tracks:
            _draw_track(frame, track)

        if cfg.show_window:
            cv2.imshow("Ball MOT", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if cfg.show_window:
        cv2.destroyAllWindows()
