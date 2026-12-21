"""Create a named backend or report why it is unavailable."""

from __future__ import annotations

from pathlib import Path

from edge_cv_runtime.backends.base import InferenceBackend
from edge_cv_runtime.backends.ort_backend import OrtBackend


class BackendUnavailable(RuntimeError):
    """Backend cannot run on this machine."""


def list_backends() -> dict[str, str]:
    status = {"ort": "available"}
    try:
        import openvino  # noqa: F401

        status["openvino"] = "available"
    except ImportError:
        status["openvino"] = "not installed"
    try:
        import tensorrt  # noqa: F401

        status["tensorrt"] = "available"
    except ImportError:
        status["tensorrt"] = "not installed"
    return status


def create_backend(
    name: str,
    model_path: Path,
    input_name: str,
    device: str,
) -> InferenceBackend:
    key = name.lower()
    if not model_path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")
    if key == "ort":
        return OrtBackend(model_path, input_name=input_name, device=device)
    if key == "openvino":
        from edge_cv_runtime.backends.openvino_backend import OpenVinoBackend

        return OpenVinoBackend(model_path, device=device)
    if key == "tensorrt":
        from edge_cv_runtime.backends.tensorrt_backend import TensorRtBackend

        return TensorRtBackend(model_path, device=device)
    raise BackendUnavailable(f"unknown backend: {name}")
