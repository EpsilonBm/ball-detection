"""Ultralytics YOLO wrapper for ball detection."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .types import Detection

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None


class YOLODetector:
    """Detector adaptor that returns normalized Detection records."""

    def __init__(
        self,
        model_path: str = "yolo26n.pt",
        conf: float = 0.25,
        iou: float = 0.7,
        device: str | None = None,
        class_whitelist: Iterable[str] | None = None,
    ) -> None:
        if YOLO is None:
            raise ImportError(
                "ultralytics is not installed. Please install dependencies first, "
                "e.g. pip install -r requirements.txt"
            )

        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.class_whitelist = set(class_whitelist) if class_whitelist else None

    def infer(self, frame_bgr: np.ndarray) -> list[Detection]:
        """Run one-frame inference and return detection records."""
        results = self.model.predict(
            source=frame_bgr,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        if result.boxes is None:
            return []

        names: dict[int, str] = getattr(result, "names", {})
        xyxy = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else np.zeros(len(xyxy))
        clss = (
            result.boxes.cls.cpu().numpy().astype(int)
            if result.boxes.cls is not None
            else np.full(len(xyxy), -1, dtype=int)
        )

        detections: list[Detection] = []
        for box, c, cls_id in zip(xyxy, confs, clss):
            class_name = names.get(int(cls_id), None) if cls_id >= 0 else None
            if self.class_whitelist and class_name not in self.class_whitelist:
                continue

            detections.append(
                Detection(
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    confidence=float(c),
                    class_id=int(cls_id) if cls_id >= 0 else None,
                    class_name=class_name,
                )
            )

        return detections
