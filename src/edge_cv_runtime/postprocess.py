"""YOLOX decode, NMS, and box rescale back to the original frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    label: str

    def as_dict(self) -> dict:
        return {
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
            "score": round(self.score, 4),
            "class_id": self.class_id,
            "label": self.label,
        }


def yolox_decode(raw: np.ndarray, input_size: tuple[int, int]) -> np.ndarray:
    """Decode YOLOX grid offsets. raw shape is [N, 85] or [1, N, 85]."""
    outputs = np.array(raw, dtype=np.float32, copy=True)
    if outputs.ndim == 3:
        outputs = outputs[0]
    if outputs.ndim != 2 or outputs.shape[1] < 6:
        raise ValueError(f"unexpected YOLOX output shape: {raw.shape}")

    grids = []
    strides = []
    for stride in (8, 16, 32):
        hsize = input_size[0] // stride
        wsize = input_size[1] // stride
        xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
        grid = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(grid)
        strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))

    grid = np.concatenate(grids, axis=0)
    stride = np.concatenate(strides, axis=0)
    if outputs.shape[0] != grid.shape[0]:
        raise ValueError(
            f"YOLOX anchors {outputs.shape[0]} do not match grid {grid.shape[0]} for size {input_size}"
        )

    outputs[:, :2] = (outputs[:, :2] + grid) * stride
    outputs[:, 2:4] = np.exp(outputs[:, 2:4]) * stride
    return outputs


def _iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return inter / np.maximum(union, 1e-6)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        ious = _iou(boxes[current], boxes[order[1:]])
        order = order[1:][ious <= threshold]
    return keep


def yolox_detections(
    raw: np.ndarray,
    input_size: tuple[int, int],
    ratio: float,
    class_names: list[str],
    score_threshold: float,
    nms_threshold: float,
    frame_shape: tuple[int, int],
) -> list[Detection]:
    decoded = yolox_decode(raw, input_size)
    boxes_cxcywh = decoded[:, :4]
    obj = decoded[:, 4:5]
    cls_scores = decoded[:, 5:]
    scores_all = obj * cls_scores

    class_ids = scores_all.argmax(axis=1)
    scores = scores_all.max(axis=1)
    mask = scores >= score_threshold
    if not np.any(mask):
        return []

    boxes_cxcywh = boxes_cxcywh[mask]
    scores = scores[mask]
    class_ids = class_ids[mask]

    boxes = np.empty_like(boxes_cxcywh)
    boxes[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2.0
    boxes[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2.0
    boxes[:, 2] = boxes_cxcywh[:, 0] + boxes_cxcywh[:, 2] / 2.0
    boxes[:, 3] = boxes_cxcywh[:, 1] + boxes_cxcywh[:, 3] / 2.0
    boxes /= max(ratio, 1e-6)

    frame_h, frame_w = frame_shape
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, frame_w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, frame_h - 1)

    detections: list[Detection] = []
    for class_id in np.unique(class_ids):
        idx = np.where(class_ids == class_id)[0]
        keep = nms(boxes[idx], scores[idx], nms_threshold)
        for local_i in keep:
            i = int(idx[local_i])
            cid = int(class_ids[i])
            label = class_names[cid] if 0 <= cid < len(class_names) else str(cid)
            detections.append(
                Detection(
                    x1=float(boxes[i, 0]),
                    y1=float(boxes[i, 1]),
                    x2=float(boxes[i, 2]),
                    y2=float(boxes[i, 3]),
                    score=float(scores[i]),
                    class_id=cid,
                    label=label,
                )
            )
    detections.sort(key=lambda item: item.score, reverse=True)
    return detections
