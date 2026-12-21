"""Latency percentiles and throughput for a timed inference loop."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LatencyStats:
    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    min_ms: float
    max_ms: float
    fps: float


@dataclass
class RunMetrics:
    backend: str
    frames: int
    dropped_frames: int
    wall_s: float
    stages: dict[str, LatencyStats] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "backend": self.backend,
            "frames": self.frames,
            "dropped_frames": self.dropped_frames,
            "wall_s": round(self.wall_s, 4),
            "stages": {
                name: {
                    "count": stats.count,
                    "mean_ms": round(stats.mean_ms, 3),
                    "p50_ms": round(stats.p50_ms, 3),
                    "p95_ms": round(stats.p95_ms, 3),
                    "p99_ms": round(stats.p99_ms, 3),
                    "min_ms": round(stats.min_ms, 3),
                    "max_ms": round(stats.max_ms, 3),
                    "fps": round(stats.fps, 2),
                }
                for name, stats in self.stages.items()
            },
        }


def summarize_latencies(samples_ms: list[float]) -> LatencyStats:
    if not samples_ms:
        return LatencyStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return LatencyStats(
        count=int(arr.size),
        mean_ms=mean_ms,
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        min_ms=float(arr.min()),
        max_ms=float(arr.max()),
        fps=fps,
    )


def format_metrics_table(rows: list[RunMetrics], stage: str = "e2e") -> str:
    header = f"{'backend':<12} {'frames':>7} {'p50_ms':>8} {'p95_ms':>8} {'p99_ms':>8} {'mean_ms':>8} {'fps':>8} {'drop':>6}"
    lines = [header, "-" * len(header)]
    for row in rows:
        stats = row.stages.get(stage)
        if stats is None:
            lines.append(f"{row.backend:<12} {'n/a':>7}")
            continue
        lines.append(
            f"{row.backend:<12} {stats.count:7d} {stats.p50_ms:8.2f} {stats.p95_ms:8.2f} "
            f"{stats.p99_ms:8.2f} {stats.mean_ms:8.2f} {stats.fps:8.2f} {row.dropped_frames:6d}"
        )
    return "\n".join(lines)
