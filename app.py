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

VIDEO_PATH = PROJECT_ROOT / "datasets" / "test1.mp4"
MODEL_PATH = PROJECT_ROOT / "runs" / "train" / "ballon_1280x720_gpu" / "weights" / "best.pt"

SHOW_WINDOW = True
WINDOW_NAME = "Ball Detection & Tracking"
SAVE_VIDEO = True
TRACK_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "track"
OUTPUT_FILENAME_ALL_TRACKS = "track_all_alive.mp4"
OUTPUT_FILENAME_MATCHED_TRACKS = "track_matched_only.mp4"

# 检测参数
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
IMG_SIZE = 1280
DEVICE = "0"
MAX_DET = 10

# 跟踪参数
MAX_COAST_FRAMES = 10
MIN_CONFIRM_HITS = 3
ENABLE_CASCADE_ASSOCIATION = True
ENABLE_DUPLICATE_SUPPRESSION = True
SUPPRESS_DUPLICATES_PRE_ASSOCIATION = True
DUPLICATE_IOU_THRESHOLD = 0.75
DUPLICATE_CENTER_DIST_RATIO = 0.45
MIN_BIRTH_CONFIDENCE = 0.35
BIRTH_BLOCK_IOU_THRESHOLD = 0.2
BIRTH_BLOCK_CENTER_DIST_RATIO = 0.6
BIRTH_BLOCK_MAX_TIME_SINCE_UPDATE = 5
MAHALANOBIS_GATE = 9.49
SECOND_MATCH_EUCLIDEAN_GATE = 1.5

# KF参数（8维: [u,v,w,h,du,dv,dw,dh]）
PROCESS_NOISE_SIGMA = 30.0
INITIAL_POSITION_VAR = 100.0
INITIAL_SIZE_VAR = 100.0
INITIAL_VELOCITY_VAR = 200.0
INITIAL_SIZE_VELOCITY_VAR = 200.0
MEASUREMENT_VAR = 4.0
MEASUREMENT_VAR_SIZE = 8.0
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
		enable_cascade_association=ENABLE_CASCADE_ASSOCIATION,
		enable_duplicate_suppression=ENABLE_DUPLICATE_SUPPRESSION,
		suppress_duplicates_pre_association=SUPPRESS_DUPLICATES_PRE_ASSOCIATION,
		duplicate_iou_threshold=DUPLICATE_IOU_THRESHOLD,
		duplicate_center_dist_ratio=DUPLICATE_CENTER_DIST_RATIO,
		min_birth_confidence=MIN_BIRTH_CONFIDENCE,
		birth_block_iou_threshold=BIRTH_BLOCK_IOU_THRESHOLD,
		birth_block_center_dist_ratio=BIRTH_BLOCK_CENTER_DIST_RATIO,
		birth_block_max_time_since_update=BIRTH_BLOCK_MAX_TIME_SINCE_UPDATE,
		association=AssociationConfig(
			mahalanobis_gate=MAHALANOBIS_GATE,
			second_match_euclidean_gate=SECOND_MATCH_EUCLIDEAN_GATE,
		),
		track_hyper=TrackHyperParams(
			process_noise_sigma=PROCESS_NOISE_SIGMA,
			initial_position_var=INITIAL_POSITION_VAR,
			initial_size_var=INITIAL_SIZE_VAR,
			initial_velocity_var=INITIAL_VELOCITY_VAR,
			initial_size_velocity_var=INITIAL_SIZE_VELOCITY_VAR,
			measurement_var=MEASUREMENT_VAR,
			measurement_var_size=MEASUREMENT_VAR_SIZE,
			size_momentum=SIZE_MOMENTUM,
		),
	)
	return MultiObjectTracker(tracker_cfg)


def _build_video_writer(output_path: Path, width: int, height: int, fps: float) -> cv2.VideoWriter:
	output_path.parent.mkdir(parents=True, exist_ok=True)
	fourcc = cv2.VideoWriter_fourcc(*"mp4v")
	return cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))


def _next_test_output_dir(root_dir: Path) -> Path:
	"""返回下一个不覆盖的输出目录: test_x（x=当前最大+1）。"""
	root_dir.mkdir(parents=True, exist_ok=True)

	max_index = 0
	for child in root_dir.iterdir():
		if not child.is_dir():
			continue
		name = child.name
		if not name.startswith("test_"):
			continue
		suffix = name[5:]
		if suffix.isdigit():
			max_index = max(max_index, int(suffix))

	next_dir = root_dir / f"test_{max_index + 1}"
	next_dir.mkdir(parents=True, exist_ok=False)
	return next_dir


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

	writer_all = None
	writer_matched = None
	if SAVE_VIDEO:
		output_dir = _next_test_output_dir(TRACK_OUTPUT_ROOT)
		output_all_path = output_dir / OUTPUT_FILENAME_ALL_TRACKS
		output_matched_path = output_dir / OUTPUT_FILENAME_MATCHED_TRACKS
		writer_all = _build_video_writer(output_all_path, frame_w, frame_h, fps)
		writer_matched = _build_video_writer(output_matched_path, frame_w, frame_h, fps)
		print(f"[SAVE] all-alive video -> {output_all_path}")
		print(f"[SAVE] matched-only video -> {output_matched_path}")

	frame_idx = 0
	while True:
		ok, frame = cap.read()
		if not ok:
			break

		detections = detector.detect(frame)
		matched_track_states = tracker.update(detections=detections, dt=dt)
		alive_track_states = tracker.get_alive_track_states(only_confirmed=False)

		vis_matched = draw_tracking_overlay(frame, track_states=matched_track_states, detections=detections)
		vis_all = draw_tracking_overlay(frame, track_states=alive_track_states, detections=detections)
		cv2.putText(
			vis_matched,
			f"frame={frame_idx} det={len(detections)} matched={len(matched_track_states)} alive={len(alive_track_states)}",
			(12, 28),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.8,
			(30, 220, 220),
			2,
			cv2.LINE_AA,
		)
		cv2.putText(
			vis_all,
			f"frame={frame_idx} det={len(detections)} matched={len(matched_track_states)} alive={len(alive_track_states)}",
			(12, 28),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.8,
			(30, 220, 220),
			2,
			cv2.LINE_AA,
		)

		if SHOW_WINDOW:
			cv2.imshow(WINDOW_NAME, vis_matched)
			key = cv2.waitKey(1) & 0xFF
			if key in (27, ord("q")):
				break

		if writer_all is not None:
			writer_all.write(vis_all)
		if writer_matched is not None:
			writer_matched.write(vis_matched)

		frame_idx += 1

	cap.release()
	if writer_all is not None:
		writer_all.release()
	if writer_matched is not None:
		writer_matched.release()
	if SHOW_WINDOW:
		cv2.destroyAllWindows()


if __name__ == "__main__":
	main()

