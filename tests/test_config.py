"""Default YAML config resolves paths against the repository root."""

from pathlib import Path

from edge_cv_runtime.config import load_config


def test_load_default_config() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "default.yaml", root=root)
    assert config.model.family == "yolox"
    assert config.model.input_size == (416, 416)
    assert config.model.path == root / "models" / "yolox_nano.onnx"
    assert config.source.kind == "image"
