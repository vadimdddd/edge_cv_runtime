"""CLI: probe hardware, run the pipeline, or compare backend latency."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")

from edge_cv_runtime.backends.factory import BackendUnavailable
from edge_cv_runtime.capture import CaptureError
from edge_cv_runtime.config import load_config
from edge_cv_runtime.metrics import RunMetrics, format_metrics_table
from edge_cv_runtime.pipeline import run_pipeline
from edge_cv_runtime.probe import collect_probe, format_probe

import cv2

cv2.setLogLevel(0) if hasattr(cv2, "setLogLevel") else None


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=str(_project_root() / "configs" / "default.yaml"))
    parser.add_argument("--source", choices=["camera", "video", "image", "synthetic"])
    parser.add_argument("--path", help="Image or video path")
    parser.add_argument("--camera-index", type=int)
    parser.add_argument("--backend", choices=["ort", "openvino", "tensorrt"])
    parser.add_argument("--device", help="CPU, GPU, or CUDA")
    parser.add_argument("--model", help="Path to ONNX model")


def _apply_overrides(config, args) -> None:
    if args.source:
        config.source.kind = args.source
    if args.path:
        config.source.path = Path(args.path)
    if args.camera_index is not None:
        config.source.camera_index = args.camera_index
    if args.backend:
        config.runtime.backend = args.backend
    if args.device:
        config.runtime.device = args.device
    if args.model:
        config.model.path = Path(args.model)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="On-device CV runtime")
    sub = parser.add_subparsers(dest="command", required=True)

    probe = sub.add_parser("probe", help="Print hardware and backend availability")
    probe.add_argument("--camera-index", type=int, default=0)

    run = sub.add_parser("run", help="Run capture + inference")
    _add_common(run)
    run.add_argument("--frames", type=int, default=30)
    run.add_argument("--save-video", action="store_true")

    bench = sub.add_parser("bench", help="Compare backend latency on the same source")
    _add_common(bench)
    bench.add_argument("--frames", type=int)
    bench.add_argument("--backends", help="Comma-separated backends")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "probe":
        print(format_probe(collect_probe(args.camera_index)))
        return 0

    config = load_config(args.config, root=_project_root())
    _apply_overrides(config, args)

    try:
        if args.command == "run":
            if args.save_video:
                config.runtime.save_video = True
            metrics, results = run_pipeline(config, max_frames=args.frames)
            last = results[-1] if results else None
            print(format_metrics_table([metrics]))
            if last is not None:
                print(f"last_decision: {last.decision.status} {last.decision.reasons}")
                print(f"last_detections: {len(last.detections)}")
            print(f"metrics: {config.runtime.output_dir / (metrics.backend + '_metrics.json')}")
            return 0

        frames = args.frames or config.benchmark.frames
        backends = (
            [item.strip() for item in args.backends.split(",") if item.strip()]
            if args.backends
            else list(config.benchmark.backends)
        )
        rows: list[RunMetrics] = []
        skipped: dict[str, str] = {}
        for backend in backends:
            try:
                metrics, _ = run_pipeline(
                    config,
                    backend_name=backend,
                    max_frames=frames,
                    warmup_frames=config.benchmark.warmup_frames,
                )
                rows.append(metrics)
            except (BackendUnavailable, FileNotFoundError, CaptureError) as exc:
                skipped[backend] = str(exc)
        print(format_metrics_table(rows))
        if skipped:
            print("skipped:")
            for name, reason in skipped.items():
                print(f"  {name}: {reason}")
        summary = {
            "results": [row.as_dict() for row in rows],
            "skipped": skipped,
        }
        out_path = Path(config.runtime.output_dir) / "benchmark.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"summary: {out_path}")
        return 0 if rows else 2
    except (BackendUnavailable, FileNotFoundError, CaptureError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
