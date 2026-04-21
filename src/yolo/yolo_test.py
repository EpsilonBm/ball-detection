"""
Test YOLO model
"""

from __future__ import annotations

from pathlib import Path
from ultralytics import YOLO


# 参数调整
MODEL_PATH = Path(r"D:\Code\VsCode\Python\ball-detection\runs\train\ballon_1280x720_gpu\weights\best.pt")
SOURCE_PATH = Path(r"D:\Code\VsCode\Python\ball-detection\datasets\test1.mp4")
SHOW = True
SAVE = False
CONF = 0.25
DEVICE = "0"  # GPU0；若想强制CPU可改成 "cpu"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"模型不存在: {MODEL_PATH}")
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"输入视频不存在: {SOURCE_PATH}")

    model = YOLO(str(MODEL_PATH))
    results = model.predict(
        source=str(SOURCE_PATH),
        show=SHOW,
        save=SAVE,
        conf=CONF,
        device=DEVICE,
        verbose=True,
    )

    total_boxes = 0
    for r in results:
        if r.boxes is not None:
            total_boxes += len(r.boxes)
    print(f"Inference finished. Frames: {len(results)}, total detections: {total_boxes}")


if __name__ == "__main__":
    main()