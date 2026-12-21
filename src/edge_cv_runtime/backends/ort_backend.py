"""ONNX Runtime CPU/GPU backend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort

from edge_cv_runtime.backends.base import InferenceBackend


class OrtBackend(InferenceBackend):
    name = "ort"

    def __init__(self, model_path: Path, input_name: str, device: str = "CPU") -> None:
        providers = ["CPUExecutionProvider"]
        if device.upper() in {"CUDA", "GPU"} and "CUDAExecutionProvider" in ort.get_available_providers():
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(model_path), providers=providers)
        inputs = self._session.get_inputs()
        self._input_name = input_name if any(item.name == input_name for item in inputs) else inputs[0].name
        self.providers = self._session.get_providers()

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        outputs = self._session.run(None, {self._input_name: tensor})
        return np.asarray(outputs[0])
