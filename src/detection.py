from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .tools import Detection, YOLOInferencer
from .tools.yolo_infer import YOLOInferConfig


@dataclass(slots=True)
class DetectorConfig:
	yolo: YOLOInferConfig
	run_yolo_on_gray: bool = True


class BallDetector:
	"""检测模块：负责 YOLO 推理。"""

	def __init__(self, config: DetectorConfig) -> None:
		self.config = config
		self.inferencer = YOLOInferencer(config.yolo)

	def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
		if self.config.run_yolo_on_gray:
			gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
			model_input = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
		else:
			model_input = frame_bgr

		return self.inferencer.infer(model_input)


def default_detector_config(project_root: Path) -> DetectorConfig:
	default_weights = project_root / "runs" / "train" / "ballon_1280x720_gpu" / "weights" / "best.pt"
	return DetectorConfig(
		yolo=YOLOInferConfig(
			model_path=str(default_weights),
			conf_threshold=0.25,
			iou_threshold=0.5,
			imgsz=1280,
			device="0",
			max_det=100,
			class_ids=[0],
			verbose=False,
		),
		run_yolo_on_gray=True,
	)

