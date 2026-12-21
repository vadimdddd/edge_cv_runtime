"""OpenVINO backend. Reads ONNX directly and compiles for CPU or GPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from edge_cv_runtime.backends.base import InferenceBackend
from edge_cv_runtime.backends.factory import BackendUnavailable


class OpenVinoBackend(InferenceBackend):
    name = "openvino"

    def __init__(self, model_path: Path, device: str = "CPU") -> None:
        try:
            import openvino as ov
        except ImportError as exc:
            raise BackendUnavailable("openvino is not installed") from exc

        core = ov.Core()
        requested = device.upper()
        available = list(core.available_devices)
        if requested not in available:
            requested = "CPU" if "CPU" in available else available[0]
        model = core.read_model(str(model_path))
        self._compiled = core.compile_model(model, requested)
        self._request = self._compiled.create_infer_request()
        self._input = self._compiled.input(0)
        self._output = self._compiled.output(0)
        self.device = requested
        self.available_devices = available

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        self._request.infer({self._input: tensor})
        return np.asarray(self._request.get_tensor(self._output).data)
