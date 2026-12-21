"""Load YAML runtime config into typed dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from edge_cv_runtime.coco import COCO_CLASSES


@dataclass
class ModelConfig:
    path: Path
    family: str = "yolox"
    input_name: str = "images"
    input_size: tuple[int, int] = (416, 416)
    score_threshold: float = 0.3
    nms_threshold: float = 0.45
    class_names: list[str] = field(default_factory=lambda: list(COCO_CLASSES))


@dataclass
class SourceConfig:
    kind: str = "image"
    path: Path | None = None
    camera_index: int = 0
    loop: bool = True
    width: int = 640
    height: int = 480
    fps: int = 30


@dataclass
class RuntimeConfig:
    backend: str = "ort"
    device: str = "CPU"
    warmup_frames: int = 10
    max_frames: int = 0
    annotate: bool = True
    save_video: bool = False
    output_dir: Path = Path("out")


@dataclass
class DecisionConfig:
    reject_classes: list[str] = field(default_factory=list)
    min_score: float = 0.3


@dataclass
class BenchmarkConfig:
    frames: int = 100
    warmup_frames: int = 10
    backends: list[str] = field(default_factory=lambda: ["ort", "openvino", "tensorrt"])


@dataclass
class AppConfig:
    model: ModelConfig
    source: SourceConfig
    runtime: RuntimeConfig
    decision: DecisionConfig
    benchmark: BenchmarkConfig
    root: Path


def _as_path(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else (root / path)


def load_config(path: str | Path, root: str | Path | None = None) -> AppConfig:
    config_path = Path(path)
    project_root = Path(root) if root else config_path.resolve().parent.parent
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    model_raw = raw.get("model", {})
    class_names = model_raw.get("class_names", "coco")
    if class_names == "coco":
        names = list(COCO_CLASSES)
    else:
        names = list(class_names)

    input_size = model_raw.get("input_size", [416, 416])
    model = ModelConfig(
        path=_as_path(project_root, model_raw.get("path", "models/yolox_nano.onnx")) or project_root / "models" / "yolox_nano.onnx",
        family=str(model_raw.get("family", "yolox")),
        input_name=str(model_raw.get("input_name", "images")),
        input_size=(int(input_size[0]), int(input_size[1])),
        score_threshold=float(model_raw.get("score_threshold", 0.3)),
        nms_threshold=float(model_raw.get("nms_threshold", 0.45)),
        class_names=names,
    )

    source_raw = raw.get("source", {})
    source = SourceConfig(
        kind=str(source_raw.get("kind", "image")),
        path=_as_path(project_root, source_raw.get("path")),
        camera_index=int(source_raw.get("camera_index", 0)),
        loop=bool(source_raw.get("loop", True)),
        width=int(source_raw.get("width", 640)),
        height=int(source_raw.get("height", 480)),
        fps=int(source_raw.get("fps", 30)),
    )

    runtime_raw = raw.get("runtime", {})
    runtime = RuntimeConfig(
        backend=str(runtime_raw.get("backend", "ort")),
        device=str(runtime_raw.get("device", "CPU")),
        warmup_frames=int(runtime_raw.get("warmup_frames", 10)),
        max_frames=int(runtime_raw.get("max_frames", 0)),
        annotate=bool(runtime_raw.get("annotate", True)),
        save_video=bool(runtime_raw.get("save_video", False)),
        output_dir=_as_path(project_root, runtime_raw.get("output_dir", "out")) or project_root / "out",
    )

    decision_raw = raw.get("decision", {})
    decision = DecisionConfig(
        reject_classes=list(decision_raw.get("reject_classes") or []),
        min_score=float(decision_raw.get("min_score", 0.3)),
    )

    bench_raw = raw.get("benchmark", {})
    benchmark = BenchmarkConfig(
        frames=int(bench_raw.get("frames", 100)),
        warmup_frames=int(bench_raw.get("warmup_frames", 10)),
        backends=list(bench_raw.get("backends") or ["ort", "openvino", "tensorrt"]),
    )

    return AppConfig(
        model=model,
        source=source,
        runtime=runtime,
        decision=decision,
        benchmark=benchmark,
        root=project_root,
    )
