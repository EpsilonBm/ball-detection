from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from .types import Detection


@dataclass(slots=True)
class YOLOInferConfig:
    model_path: str
    conf_threshold: float = 0.25
    iou_threshold: float = 0.5
    imgsz: int | tuple[int, int] = 1280
    device: str = "0"
    max_det: int = 100
    class_ids: list[int] | None = None
    verbose: bool = False


class YOLOInferencer:
    """YOLO 推理封装：输入帧，输出标准化检测对象列表。"""

    def __init__(self, config: YOLOInferConfig) -> None:
        self.config = config
        self.model = YOLO(config.model_path)

    def infer(self, frame_bgr: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            source=frame_bgr,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            imgsz=self.config.imgsz,
            device=self.config.device,
            max_det=self.config.max_det,
            classes=self.config.class_ids,
            verbose=self.config.verbose,
        )[0]

        if result.boxes is None:
            return []

        outputs: list[Detection] = []
        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else None
        classes = result.boxes.cls.cpu().numpy() if result.boxes.cls is not None else None

        for i in range(len(boxes_xyxy)):
            x1, y1, x2, y2 = boxes_xyxy[i].tolist()
            conf = float(confs[i]) if confs is not None else 0.0
            cls_id = int(classes[i]) if classes is not None else 0
            outputs.append(
                Detection(
                    bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                    confidence=conf,
                    class_id=cls_id,
                )
            )

        return outputs
