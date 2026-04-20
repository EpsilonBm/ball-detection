"""YOLO training entrypoint for local dataset."""

from __future__ import annotations

import os
import sys

# When running this file directly, avoid stdlib shadowing by local core/types.py
_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _THIS_DIR]

import argparse
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO model on local ballon dataset")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="Pretrained model checkpoint")
    parser.add_argument(
        "--data",
        type=str,
        default="datasets/yolo_train_set/data.yaml",
        help="Dataset yaml path",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default=None, help="Training device, e.g. cpu, 0")
    parser.add_argument("--project", type=str, default="runs/train", help="Output project directory")
    parser.add_argument("--name", type=str, default="ballon_yolo26n", help="Run name")
    return parser.parse_args()


def _resolve(value: str) -> str:
    path = Path(value)
    if path.is_absolute() or path.exists():
        return str(path)
    return str(PROJECT_ROOT / value)


def main() -> None:
    args = parse_args()
    model = YOLO(_resolve(args.model))
    model.train(
        data=_resolve(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=_resolve(args.project),
        name=args.name,
    )


if __name__ == "__main__":
    main()
