"""Letterbox keeps aspect ratio and returns NCHW float32."""

import numpy as np

from edge_cv_runtime.preprocess import letterbox


def test_letterbox_shape_and_ratio() -> None:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    tensor, ratio = letterbox(image, (416, 416))
    assert tensor.shape == (1, 3, 416, 416)
    assert tensor.dtype == np.float32
    assert abs(ratio - (416 / 320)) < 1e-6
