"""TensorRT backend. Builds or loads an engine when TensorRT and a supported GPU exist."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from edge_cv_runtime.backends.base import InferenceBackend
from edge_cv_runtime.backends.factory import BackendUnavailable


class TensorRtBackend(InferenceBackend):
    name = "tensorrt"

    def __init__(self, model_path: Path, device: str = "GPU") -> None:
        try:
            import tensorrt as trt
        except ImportError as exc:
            raise BackendUnavailable("tensorrt is not installed") from exc

        try:
            import pycuda.autoinit  # noqa: F401
            import pycuda.driver as cuda
        except ImportError as exc:
            raise BackendUnavailable("pycuda is required for the TensorRT backend") from exc

        self._trt = trt
        self._cuda = cuda
        logger = trt.Logger(trt.Logger.WARNING)
        engine_path = model_path.with_suffix(".engine")
        runtime = trt.Runtime(logger)
        if engine_path.exists():
            engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        else:
            engine = _build_engine(trt, logger, model_path)
            if engine is None:
                raise BackendUnavailable("TensorRT engine build failed")
            engine_path.write_bytes(engine.serialize())

        if engine is None:
            raise BackendUnavailable("TensorRT engine is empty")

        self._engine = engine
        self._context = engine.create_execution_context()
        self._stream = cuda.Stream()
        self._bindings = _allocate_bindings(trt, cuda, engine)
        self.device = device

    def infer(self, tensor: np.ndarray) -> np.ndarray:
        inp = self._bindings["input"]
        out = self._bindings["output"]
        np.copyto(inp["host"], tensor.ravel())
        self._cuda.memcpy_htod_async(inp["device"], inp["host"], self._stream)
        self._context.execute_async_v2(self._bindings["ptrs"], self._stream.handle)
        self._cuda.memcpy_dtoh_async(out["host"], out["device"], self._stream)
        self._stream.synchronize()
        return np.array(out["host"].reshape(out["shape"]), copy=True)

    def close(self) -> None:
        for item in (self._bindings.get("input"), self._bindings.get("output")):
            if item is None:
                continue
            item["device"].free()


def _build_engine(trt, logger, model_path: Path):
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise BackendUnavailable("ONNX parse failed: " + "; ".join(errors))
    config = builder.create_builder_config()
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    else:
        config.max_workspace_size = 1 << 30
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if hasattr(builder, "build_serialized_network"):
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            return None
        runtime = trt.Runtime(logger)
        return runtime.deserialize_cuda_engine(serialized)
    return builder.build_engine(network, config)


def _allocate_bindings(trt, cuda, engine) -> dict:
    input_idx = 0
    output_idx = 1
    if hasattr(engine, "num_io_tensors"):
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        input_name = next(name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT)
        output_name = next(name for name in names if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT)
        in_shape = tuple(engine.get_tensor_shape(input_name))
        out_shape = tuple(engine.get_tensor_shape(output_name))
    else:
        in_shape = tuple(engine.get_binding_shape(input_idx))
        out_shape = tuple(engine.get_binding_shape(output_idx))

    in_size = int(np.prod(in_shape))
    out_size = int(np.prod(out_shape))
    host_in = cuda.pagelocked_empty(in_size, dtype=np.float32)
    host_out = cuda.pagelocked_empty(out_size, dtype=np.float32)
    dev_in = cuda.mem_alloc(host_in.nbytes)
    dev_out = cuda.mem_alloc(host_out.nbytes)
    return {
        "input": {"host": host_in, "device": dev_in, "shape": in_shape},
        "output": {"host": host_out, "device": dev_out, "shape": out_shape},
        "ptrs": [int(dev_in), int(dev_out)],
    }
