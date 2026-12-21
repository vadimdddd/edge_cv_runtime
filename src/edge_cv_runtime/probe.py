"""Collect host, camera, and backend availability for the README and CLI."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Any

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)

from edge_cv_runtime.backends.factory import list_backends
from edge_cv_runtime.capture import _open_camera


def _nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        from pathlib import Path

        candidate = Path(r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe")
        exe = str(candidate) if candidate.exists() else None
    if not exe:
        return None
    try:
        completed = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (completed.stdout or "").strip()
    return text or None


def probe_camera(index: int = 0) -> dict[str, Any]:
    cap = _open_camera(index)
    if cap is None:
        return {"index": index, "opened": False}
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"index": index, "opened": True, "width": width, "height": height}


def collect_probe(camera_index: int = 0) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "opencv": cv2.__version__,
        "backends": list_backends(),
        "camera": probe_camera(camera_index),
        "nvidia_smi": _nvidia_smi(),
    }
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
        info["ort_providers"] = ort.get_available_providers()
    except ImportError:
        info["onnxruntime"] = None
    try:
        import openvino as ov

        core = ov.Core()
        info["openvino"] = ov.get_version()
        info["openvino_devices"] = list(core.available_devices)
    except ImportError:
        info["openvino"] = None
        info["openvino_devices"] = []
    return info


def format_probe(info: dict[str, Any]) -> str:
    lines = [
        f"python: {info['python']}",
        f"platform: {info['platform']}",
        f"processor: {info['processor']}",
        f"opencv: {info['opencv']}",
        f"onnxruntime: {info.get('onnxruntime')}",
        f"ort_providers: {info.get('ort_providers')}",
        f"openvino: {info.get('openvino')}",
        f"openvino_devices: {info.get('openvino_devices')}",
        f"nvidia_smi: {info.get('nvidia_smi')}",
        f"camera: {info.get('camera')}",
        "backends:",
    ]
    for name, status in info["backends"].items():
        lines.append(f"  {name}: {status}")
    return "\n".join(lines)
