from __future__ import annotations

from pathlib import Path

import cv2

from src.data_association import AssociationConfig
from src.detection import BallDetector, DetectorConfig
from src.tools import draw_tracking_overlay
from src.tools.yolo_infer import YOLOInferConfig
from src.track import TrackHyperParams
from src.tracker import MultiObjectTracker, TrackerConfig

# 运行配置
PROJECT_ROOT = Path(__file__).resolve().parent

VIDEO_PATH = PROJECT_ROOT / "datasets" / "test0.mp4"
MODEL_PATH = PROJECT_ROOT / "runs" / "train" / "ballon_1280x720_gpu" / "weights" / "best.pt"

SHOW_WINDOW = True
WINDOW_NAME = "Ball Detection & Tracking"
SAVE_VIDEO = False
OUTPUT_VIDEO_PATH = PROJECT_ROOT / "runs" / "track" / "track_result.mp4"

# 检测参数
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
IMG_SIZE = 1280
DEVICE = "0"
MAX_DET = 100

# 跟踪参数
MAX_COAST_FRAMES = 10
MIN_CONFIRM_HITS = 3
W_MAHALANOBIS = 0.4
W_IOU = 0.6
MAHALANOBIS_GATE = 9.48

# UKF参数
PROCESS_NOISE_SIGMA = 6
INITIAL_POSITION_VAR = 50.0
INITIAL_VELOCITY_VAR = 100.0
MEASUREMENT_VAR = 20.0
SIZE_MOMENTUM = 0.9


def build_detector() -> BallDetector:
	detector_cfg = DetectorConfig(
		yolo=YOLOInferConfig(
			model_path=str(MODEL_PATH),
			conf_threshold=CONF_THRESHOLD,
			iou_threshold=IOU_THRESHOLD,
			imgsz=IMG_SIZE,
			device=DEVICE,
			max_det=MAX_DET,
			class_ids=[0],
			verbose=False,
		),
		run_yolo_on_gray=False,
	)
	return BallDetector(detector_cfg)


def build_tracker() -> MultiObjectTracker:
	tracker_cfg = TrackerConfig(
		max_coast_frames=MAX_COAST_FRAMES,
		min_confirm_hits=MIN_CONFIRM_HITS,
		association=AssociationConfig(
			w_mahalanobis=W_MAHALANOBIS,
			w_iou=W_IOU,
			mahalanobis_gate=MAHALANOBIS_GATE,
		),
		track_hyper=TrackHyperParams(
			process_noise_sigma=PROCESS_NOISE_SIGMA,
			initial_position_var=INITIAL_POSITION_VAR,
			initial_velocity_var=INITIAL_VELOCITY_VAR,
			measurement_var=MEASUREMENT_VAR,
			size_momentum=SIZE_MOMENTUM,
		),
	)
	return MultiObjectTracker(tracker_cfg)


def _build_video_writer(width: int, height: int, fps: float) -> cv2.VideoWriter:
	OUTPUT_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	return cv2.VideoWriter(str(OUTPUT_VIDEO_PATH), fourcc, fps, (width, height))


def main() -> None:
	if not VIDEO_PATH.exists():
		raise FileNotFoundError(f"输入视频不存在: {VIDEO_PATH}")
	if not MODEL_PATH.exists():
		raise FileNotFoundError(f"模型权重不存在: {MODEL_PATH}")

	detector = build_detector()
	tracker = build_tracker()

	cap = cv2.VideoCapture(str(VIDEO_PATH))
	if not cap.isOpened():
		raise RuntimeError(f"无法打开视频: {VIDEO_PATH}")

	fps = float(cap.get(cv2.CAP_PROP_FPS))
	if fps <= 1e-6:
		fps = 30.0
	dt = 1.0 / fps

	frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
	frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

	writer = _build_video_writer(frame_w, frame_h, fps) if SAVE_VIDEO else None

	frame_idx = 0
	while True:
		ok, frame = cap.read()
		if not ok:
			break

		detections = detector.detect(frame)
		track_states = tracker.update(detections=detections, dt=dt)

		vis = draw_tracking_overlay(frame, track_states=track_states, detections=detections)
		cv2.putText(
			vis,
			f"frame={frame_idx} det={len(detections)} tracks={len(track_states)}",
			(12, 28),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.8,
			(30, 220, 220),
			2,
			cv2.LINE_AA,
		)

		if SHOW_WINDOW:
			cv2.imshow(WINDOW_NAME, vis)
			key = cv2.waitKey(1) & 0xFF
			if key in (27, ord("q")):
				break

		if writer is not None:
			writer.write(vis)

		frame_idx += 1

	cap.release()
	if writer is not None:
		writer.release()
	if SHOW_WINDOW:
		cv2.destroyAllWindows()


if __name__ == "__main__":
	main()

