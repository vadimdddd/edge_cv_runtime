"""Draw detections and the inspection decision on a BGR frame."""

from __future__ import annotations

import cv2
import numpy as np

from edge_cv_runtime.decision import Decision
from edge_cv_runtime.postprocess import Detection


def annotate_frame(
    frame: np.ndarray,
    detections: list[Detection],
    decision: Decision,
    latency_ms: float,
    backend: str,
) -> np.ndarray:
    canvas = frame.copy()
    for det in detections:
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(canvas, p1, p2, (0, 200, 0), 2)
        caption = f"{det.label} {det.score:.2f}"
        cv2.putText(canvas, caption, (p1[0], max(16, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
    status_color = (0, 180, 0) if decision.status == "OK" else (0, 0, 220)
    header = f"{backend}  {decision.status}  {latency_ms:.1f} ms  n={len(detections)}"
    cv2.putText(canvas, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
    return canvas
