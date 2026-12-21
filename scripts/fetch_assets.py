"""Download YOLOX-Nano ONNX and a sample image used by the default config."""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yolox_nano.onnx"
IMAGE_PATH = ROOT / "assets" / "sample.jpg"

MODEL_URLS = [
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx",
    "https://huggingface.co/hr16/yolox-onnx/resolve/main/yolox_nano.onnx",
]
MODEL_SHA256 = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"

# Wikimedia Commons. Cat is a COCO class and is enough for a smoke detection.
IMAGE_URLS = [
    "https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg",
    "https://upload.wikimedia.org/wikipedia/commons/4/4d/Cat_November_2010-1a.jpg",
    "https://huggingface.co/datasets/huggingface/cats-image/resolve/main/cats_image.jpeg",
]
USER_AGENT = "edge_cv_runtime/0.1 (https://github.com/vadimdddd/edge_cv_runtime)"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, tmp.open("wb") as handle:
        handle.write(response.read())
    tmp.replace(dest)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_model() -> None:
    if MODEL_PATH.exists() and _sha256(MODEL_PATH) == MODEL_SHA256:
        print(f"model ok: {MODEL_PATH}")
        return
    last_error = None
    for url in MODEL_URLS:
        try:
            print(f"download model: {url}")
            _download(url, MODEL_PATH)
            digest = _sha256(MODEL_PATH)
            if digest != MODEL_SHA256:
                raise RuntimeError(f"unexpected sha256 {digest}")
            print(f"model saved: {MODEL_PATH}")
            return
        except Exception as exc:  # noqa: BLE001 - fetch script reports the last URL error
            last_error = exc
            print(f"failed: {exc}")
    raise SystemExit(f"could not download YOLOX-Nano ONNX: {last_error}")


def fetch_image() -> None:
    if IMAGE_PATH.exists() and IMAGE_PATH.stat().st_size > 1000:
        print(f"image ok: {IMAGE_PATH}")
        return
    last_error = None
    for url in IMAGE_URLS:
        try:
            print(f"download image: {url}")
            _download(url, IMAGE_PATH)
            print(f"image saved: {IMAGE_PATH}")
            return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"failed: {exc}")
    raise SystemExit(f"could not download sample image: {last_error}")


def main() -> int:
    fetch_model()
    fetch_image()
    return 0


if __name__ == "__main__":
    sys.exit(main())
