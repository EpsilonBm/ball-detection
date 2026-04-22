"""
Test YOLO model
"""

from __future__ import annotations

import cv2
from pathlib import Path
from ultralytics import YOLO


# 参数调整
MODEL_PATH = Path(r"D:\Code\VsCode\Python\ball-detection\runs\train\ballon_1280x720_gpu\weights\best.pt")
SOURCE_PATH = Path(r"D:\Code\VsCode\Python\ball-detection\datasets\test1.mp4")
MODEL_NAME_FOR_OUTPUT = "yolo26n"
SHOW = True
SAVE = True
CONF = 0.25
DEVICE = "0"  # GPU0；若想强制CPU可改成 "cpu"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"模型不存在: {MODEL_PATH}")
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"输入视频不存在: {SOURCE_PATH}")

    project_root = Path(__file__).resolve().parents[2]
    output_dir = project_root / "runs" / "detection"
    output_path = output_dir / f"{MODEL_NAME_FOR_OUTPUT}_{SOURCE_PATH.stem}.mp4"

    model = YOLO(str(MODEL_PATH))
    results = model.predict(
        source=str(SOURCE_PATH),
        show=SHOW,
        save=False,
        conf=CONF,
        device=DEVICE,
        verbose=True,
        stream=True,
    )

    writer: cv2.VideoWriter | None = None
    fps = 30.0
    cap = cv2.VideoCapture(str(SOURCE_PATH))
    if cap.isOpened():
        source_fps = float(cap.get(cv2.CAP_PROP_FPS))
        if source_fps > 1e-6:
            fps = source_fps
    cap.release()

    if SAVE:
        output_dir.mkdir(parents=True, exist_ok=True)

    total_boxes = 0
    total_frames = 0
    for r in results:
        total_frames += 1
        if r.boxes is not None:
            total_boxes += len(r.boxes)

        if SAVE:
            frame = r.plot()
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
            writer.write(frame)

    if writer is not None:
        writer.release()
        print(f"Saved detection video: {output_path}")

    print(f"Inference finished. Frames: {total_frames}, total detections: {total_boxes}")


if __name__ == "__main__":
    main()