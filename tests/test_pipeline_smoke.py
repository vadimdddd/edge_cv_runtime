"""Smoke the ORT pipeline when the downloaded model and sample image exist."""

from pathlib import Path

import pytest

from edge_cv_runtime.config import load_config
from edge_cv_runtime.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "yolox_nano.onnx"
IMAGE = ROOT / "assets" / "sample.jpg"


@pytest.mark.skipif(not MODEL.exists() or not IMAGE.exists(), reason="assets are downloaded by scripts/fetch_assets.py")
def test_ort_pipeline_runs_on_sample_image() -> None:
    config = load_config(ROOT / "configs" / "default.yaml", root=ROOT)
    config.runtime.annotate = True
    config.runtime.output_dir = ROOT / "out" / "test_smoke"
    metrics, results = run_pipeline(config, backend_name="ort", max_frames=3, warmup_frames=1)
    assert metrics.frames == 3
    assert results
    assert metrics.stages["infer"].p50_ms > 0
    assert metrics.stages["e2e"].p95_ms >= metrics.stages["e2e"].p50_ms
    labels = {det.label for det in results[-1].detections}
    assert "cat" in labels
