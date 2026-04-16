"""Project entrypoint."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ball multi-object tracking pipeline")
    parser.add_argument("--video", type=str, default="test0.mp4", help="Video path or camera index")
    parser.add_argument("--model", type=str, default="yolo26n.pt", help="YOLO model weights path")
    parser.add_argument("--dt", type=float, default=1.0, help="Frame interval used in motion model")
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV display window")
    parser.add_argument("--no-color-filter", action="store_true", help="Disable HSV color filtering")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from mot_tracker.main import PipelineConfig, run_pipeline

    video_source: str | int = int(args.video) if args.video.isdigit() else args.video
    cfg = PipelineConfig(
        video_source=video_source,
        model_path=args.model,
        dt=args.dt,
        show_window=not args.no_show,
        enable_color_filter=not args.no_color_filter,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
