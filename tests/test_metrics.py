"""Percentile helper used by the benchmark table."""

from edge_cv_runtime.metrics import format_metrics_table, summarize_latencies
from edge_cv_runtime.metrics import RunMetrics


def test_summarize_latencies_percentiles() -> None:
    stats = summarize_latencies([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats.count == 5
    assert stats.min_ms == 10.0
    assert stats.max_ms == 50.0
    assert stats.p50_ms == 30.0
    assert stats.fps == 1000.0 / stats.mean_ms


def test_format_metrics_table_contains_backend() -> None:
    metrics = RunMetrics(
        backend="ort",
        frames=2,
        dropped_frames=0,
        wall_s=0.1,
        stages={"e2e": summarize_latencies([12.0, 18.0])},
    )
    table = format_metrics_table([metrics])
    assert "ort" in table
    assert "p50_ms" in table
