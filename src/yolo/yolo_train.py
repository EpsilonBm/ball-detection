"""
Train YOLO on local dataset: datasets/yolo_train_set.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ultralytics import YOLO
import yaml

# 配置
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL = "yolo26s.pt"
DATA_YAML = "datasets/yolo_train_set/data.yaml"
EPOCHS = 100
# IMGSZ = (720, 1280)  # (height, width)
IMGSZ = 960
# BATCH = 8
BATCH = -1
DEVICE = "0"

# 输出
PROJECT = "runs/train"
RUN_NAME = "yolo26s_ballon"


def resolve_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def normalize_dataset_yaml(data_yaml_path: Path) -> tuple[Path, dict[str, Any]]:
    """Normalize dataset yaml so Ultralytics can always find images on Windows.

    关键策略：把 yaml 里的 `path` 统一改成绝对路径，避免 `path: .` 被错误解析到项目根目录。
    """
    data_cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(data_cfg, dict):
        raise ValueError(f"data.yaml 内容异常（非字典）: {data_yaml_path}")

    raw_root = str(data_cfg.get("path", ".")).strip() or "."
    if raw_root in {".", "./"}:
        dataset_root = data_yaml_path.parent.resolve()
    else:
        root_path = Path(raw_root)
        dataset_root = root_path.resolve() if root_path.is_absolute() else (PROJECT_ROOT / root_path).resolve()

    data_cfg["path"] = str(dataset_root)

    normalized_yaml = data_yaml_path.parent / "data.autogen.abs.yaml"
    normalized_yaml.write_text(
        yaml.safe_dump(data_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return normalized_yaml, data_cfg


def ensure_dataset_paths_exist(data_cfg: dict[str, Any], yaml_path: Path) -> None:
    dataset_root = Path(str(data_cfg["path"]))

    train_rel = str(data_cfg.get("train", "images/train"))
    val_rel = str(data_cfg.get("val", train_rel))

    train_dir = dataset_root / train_rel
    val_dir = dataset_root / val_rel
    labels_train_dir = dataset_root / "labels" / "train"

    missing: list[str] = []
    if not train_dir.exists():
        missing.append(f"train images 目录不存在: {train_dir}")
    if not val_dir.exists():
        missing.append(f"val images 目录不存在: {val_dir}")
    if not labels_train_dir.exists():
        missing.append(f"labels/train 目录不存在: {labels_train_dir}")

    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(
            f"数据集路径检查失败（yaml: {yaml_path}）:\n{joined}"
        )


def main() -> None:
    data_path = resolve_path(DATA_YAML)
    project_path = resolve_path(PROJECT)

    if not data_path.exists():
        raise FileNotFoundError(f"未找到 data.yaml: {data_path}")

    # 若 MODEL 是绝对/相对路径且存在，则用本地文件；否则作为模型名交给 Ultralytics 自动下载。
    model_path = resolve_path(MODEL)
    model_source = str(model_path) if model_path.exists() else MODEL

    normalized_data_yaml, normalized_cfg = normalize_dataset_yaml(data_path)
    ensure_dataset_paths_exist(normalized_cfg, normalized_data_yaml)

    # 可选：用于快速检查脚本路径配置，不触发训练
    # PowerShell: $env:YOLO_TRAIN_DRY_RUN="1"
    if os.getenv("YOLO_TRAIN_DRY_RUN") == "1":
        print("[DRY RUN]")
        print(f"PROJECT_ROOT = {PROJECT_ROOT}")
        print(f"MODEL_SOURCE = {model_source}")
        print(f"DATA_YAML(original) = {data_path}")
        print(f"DATA_YAML(normalized) = {normalized_data_yaml}")
        print(f"DATASET_ROOT = {normalized_cfg['path']}")
        print(f"TRAIN_DIR = {Path(normalized_cfg['path']) / normalized_cfg.get('train', 'images/train')}")
        print(f"VAL_DIR = {Path(normalized_cfg['path']) / normalized_cfg.get('val', normalized_cfg.get('train', 'images/train'))}")
        print(f"PROJECT = {project_path}")
        print(f"RUN_NAME = {RUN_NAME}")
        return

    model = YOLO(model_source)
    model.train(
        data=str(normalized_data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        project=str(project_path),
        name=RUN_NAME,
        # cache="ram",
    )


if __name__ == "__main__":
    main()

