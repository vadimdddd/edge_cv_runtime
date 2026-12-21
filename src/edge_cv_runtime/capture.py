"""Frame sources: camera, video file, still image, or synthetic frames."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np

if hasattr(cv2, "setLogLevel"):
    cv2.setLogLevel(0)

from edge_cv_runtime.config import SourceConfig


class CaptureError(RuntimeError):
    """Raised when a requested source cannot be opened."""


class FrameSource:
    def read(self) -> tuple[bool, np.ndarray | None]:
        raise NotImplementedError

    def release(self) -> None:
        return None

    @property
    def name(self) -> str:
        return self.__class__.__name__


class ImageSource(FrameSource):
    def __init__(self, path: Path, loop: bool = True) -> None:
        self.path = path
        self.loop = loop
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise CaptureError(f"cannot read image: {path}")
        self._image = image
        self._served = False

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._served and not self.loop:
            return False, None
        self._served = True
        return True, self._image.copy()

    @property
    def name(self) -> str:
        return f"image:{self.path.name}"


class VideoSource(FrameSource):
    def __init__(self, path: Path, loop: bool = True) -> None:
        self.path = path
        self.loop = loop
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise CaptureError(f"cannot open video: {path}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self._cap.read()
        if ok:
            return True, frame
        if not self.loop:
            return False, None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = self._cap.read()
        return bool(ok), frame if ok else None

    def release(self) -> None:
        self._cap.release()

    @property
    def name(self) -> str:
        return f"video:{self.path.name}"


class CameraSource(FrameSource):
    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        self.index = index
        self._cap = _open_camera(index)
        if self._cap is None:
            raise CaptureError(
                f"cannot open camera index {index}. Check privacy settings or use --source image."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self._cap.read()
        return bool(ok), frame if ok else None

    def release(self) -> None:
        self._cap.release()

    @property
    def name(self) -> str:
        return f"camera:{self.index}"


class SyntheticSource(FrameSource):
    def __init__(self, width: int = 640, height: int = 480) -> None:
        self.width = width
        self.height = height
        self._i = 0

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        x = 40 + (self._i * 7) % max(1, self.width - 120)
        cv2.rectangle(frame, (x, 80), (x + 80, 200), (40, 180, 40), -1)
        self._i += 1
        return True, frame

    @property
    def name(self) -> str:
        return "synthetic"


def _open_camera(index: int) -> cv2.VideoCapture | None:
    backends = []
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(cv2.CAP_DSHOW)
    if hasattr(cv2, "CAP_MSMF"):
        backends.append(cv2.CAP_MSMF)
    backends.append(cv2.CAP_ANY)
    for backend in backends:
        cap = cv2.VideoCapture(index, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                return cap
        cap.release()
    return None


def open_source(config: SourceConfig) -> FrameSource:
    kind = config.kind.lower()
    if kind == "camera":
        return CameraSource(config.camera_index, config.width, config.height, config.fps)
    if kind == "video":
        if config.path is None:
            raise CaptureError("video source requires source.path")
        return VideoSource(config.path, loop=config.loop)
    if kind == "image":
        if config.path is None:
            raise CaptureError("image source requires source.path")
        return ImageSource(config.path, loop=config.loop)
    if kind == "synthetic":
        return SyntheticSource(config.width, config.height)
    raise CaptureError(f"unknown source kind: {config.kind}")
