"""Letterbox resize used by YOLOX ONNX models."""

from __future__ import annotations

import cv2
import numpy as np


def letterbox(
    image_bgr: np.ndarray,
    input_size: tuple[int, int],
    pad_value: int = 114,
) -> tuple[np.ndarray, float]:
    """Resize with unchanged aspect ratio and pad to input_size (height, width)."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("expected BGR image with shape HxWx3")

    target_h, target_w = input_size
    src_h, src_w = image_bgr.shape[:2]
    ratio = min(target_h / src_h, target_w / src_w)
    new_w = int(src_w * ratio)
    new_h = int(src_h * ratio)
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_h, target_w, 3), pad_value, dtype=np.uint8)
    canvas[:new_h, :new_w] = resized
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    return tensor[None, ...], float(ratio)


def nchw_float32(image_bgr: np.ndarray, input_size: tuple[int, int]) -> tuple[np.ndarray, float]:
    return letterbox(image_bgr, input_size)
