"""YOLOX decode and NMS on a synthetic output tensor."""

import numpy as np

from edge_cv_runtime.postprocess import nms, yolox_decode, yolox_detections


def test_yolox_decode_anchor_count() -> None:
    raw = np.zeros((1, 3549, 85), dtype=np.float32)
    decoded = yolox_decode(raw, (416, 416))
    assert decoded.shape == (3549, 85)


def test_nms_keeps_best_overlapping_box() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    keep = nms(boxes, scores, 0.5)
    assert keep == [0, 2]


def test_yolox_detections_filters_low_scores() -> None:
    raw = np.zeros((1, 3549, 85), dtype=np.float32)
    detections = yolox_detections(
        raw,
        input_size=(416, 416),
        ratio=1.0,
        class_names=["person"],
        score_threshold=0.3,
        nms_threshold=0.45,
        frame_shape=(416, 416),
    )
    assert detections == []
