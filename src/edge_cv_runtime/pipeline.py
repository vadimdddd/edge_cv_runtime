"""End-to-end loop: capture, preprocess, infer, decode, decide, measure."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from edge_cv_runtime.annotate import annotate_frame
from edge_cv_runtime.backends.factory import create_backend
from edge_cv_runtime.capture import FrameSource, open_source
from edge_cv_runtime.config import AppConfig
from edge_cv_runtime.decision import Decision, decide
from edge_cv_runtime.metrics import RunMetrics, summarize_latencies
from edge_cv_runtime.postprocess import Detection, yolox_detections
from edge_cv_runtime.preprocess import letterbox


@dataclass
class FrameResult:
    detections: list[Detection]
    decision: Decision
    annotated: object | None
    timings_ms: dict[str, float]


class Pipeline:
    def __init__(self, config: AppConfig, backend_name: str | None = None) -> None:
        self.config = config
        self.backend_name = (backend_name or config.runtime.backend).lower()
        self.backend = create_backend(
            self.backend_name,
            config.model.path,
            input_name=config.model.input_name,
            device=config.runtime.device,
        )

    def process_frame(self, frame) -> FrameResult:
        t0 = time.perf_counter()
        tensor, ratio = letterbox(frame, self.config.model.input_size)
        t1 = time.perf_counter()
        raw = self.backend.infer(tensor)
        t2 = time.perf_counter()
        detections = yolox_detections(
            raw,
            input_size=self.config.model.input_size,
            ratio=ratio,
            class_names=self.config.model.class_names,
            score_threshold=self.config.model.score_threshold,
            nms_threshold=self.config.model.nms_threshold,
            frame_shape=frame.shape[:2],
        )
        decision = decide(detections, self.config.decision.reject_classes, self.config.decision.min_score)
        t3 = time.perf_counter()
        annotated = None
        e2e_ms = (t3 - t0) * 1000.0
        if self.config.runtime.annotate:
            annotated = annotate_frame(frame, detections, decision, e2e_ms, self.backend_name)
        t4 = time.perf_counter()
        return FrameResult(
            detections=detections,
            decision=decision,
            annotated=annotated,
            timings_ms={
                "preprocess": (t1 - t0) * 1000.0,
                "infer": (t2 - t1) * 1000.0,
                "postprocess": (t3 - t2) * 1000.0,
                "annotate": (t4 - t3) * 1000.0,
                "e2e": (t4 - t0) * 1000.0,
            },
        )

    def close(self) -> None:
        self.backend.close()


def run_pipeline(
    config: AppConfig,
    backend_name: str | None = None,
    max_frames: int | None = None,
    warmup_frames: int | None = None,
    source: FrameSource | None = None,
) -> tuple[RunMetrics, list[FrameResult]]:
    pipeline = Pipeline(config, backend_name=backend_name)
    own_source = source is None
    source = source or open_source(config.source)
    warmup = config.runtime.warmup_frames if warmup_frames is None else warmup_frames
    limit = config.runtime.max_frames if max_frames is None else max_frames

    results: list[FrameResult] = []
    stage_samples: dict[str, list[float]] = {
        "capture": [],
        "preprocess": [],
        "infer": [],
        "postprocess": [],
        "annotate": [],
        "e2e": [],
        "loop": [],
    }
    dropped = 0
    processed = 0
    writer = None
    output_dir = Path(config.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        for _ in range(max(0, warmup)):
            ok, frame = source.read()
            if not ok or frame is None:
                break
            pipeline.process_frame(frame)

        wall_start = time.perf_counter()
        while True:
            if limit and processed >= limit:
                break
            t_cap0 = time.perf_counter()
            ok, frame = source.read()
            capture_ms = (time.perf_counter() - t_cap0) * 1000.0
            if not ok or frame is None:
                dropped += 1
                break

            result = pipeline.process_frame(frame)
            processed += 1
            stage_samples["capture"].append(capture_ms)
            for key, value in result.timings_ms.items():
                stage_samples[key].append(value)
            stage_samples["loop"].append(capture_ms + result.timings_ms["e2e"])
            results.append(result)

            if config.runtime.save_video and result.annotated is not None:
                if writer is None:
                    h, w = result.annotated.shape[:2]
                    video_path = output_dir / f"{pipeline.backend_name}_annotated.mp4"
                    writer = cv2.VideoWriter(
                        str(video_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        max(1, config.source.fps),
                        (w, h),
                    )
                writer.write(result.annotated)

            if config.runtime.annotate and processed == 1 and result.annotated is not None:
                cv2.imwrite(str(output_dir / f"{pipeline.backend_name}_first.jpg"), result.annotated)

        wall_s = time.perf_counter() - wall_start
    finally:
        if writer is not None:
            writer.release()
        if own_source:
            source.release()
        pipeline.close()

    metrics = RunMetrics(
        backend=pipeline.backend_name,
        frames=processed,
        dropped_frames=dropped,
        wall_s=wall_s if processed else 0.0,
        stages={name: summarize_latencies(values) for name, values in stage_samples.items()},
    )
    metrics_path = output_dir / f"{pipeline.backend_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics.as_dict(), indent=2), encoding="utf-8")
    return metrics, results
