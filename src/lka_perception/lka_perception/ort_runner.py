"""Shared ONNX Runtime runner: TensorRT FP16 (cached) -> CUDA -> CPU."""

from __future__ import annotations

import ctypes
import glob
import os
import site
from typing import Any, Dict, List

import numpy as np


def _preload_tensorrt_libs() -> bool:
    """Preload TensorRT 10 runtime + ONNX parser libs from system or pip tensorrt_libs."""
    roots = list(site.getsitepackages()) + [site.getusersitepackages()]
    lib_dirs = []
    for root in roots:
        for rel in (("tensorrt_libs",), ("tensorrt", "lib")):
            d = os.path.join(root, *rel)
            if os.path.isdir(d):
                lib_dirs.append(d)
    for d in lib_dirs:
        if d not in os.environ.get("LD_LIBRARY_PATH", ""):
            os.environ["LD_LIBRARY_PATH"] = d + (
                ":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""
            )
        for path in sorted(glob.glob(os.path.join(d, "lib*.so*"))):
            # Skip huge JIT builder libs unless needed; preload core runtime/plugin/parser libs
            base = os.path.basename(path)
            if any(base.startswith(p) for p in ("libnvinfer.so", "libnvinfer_plugin.so", "libnvonnxparser.so", "libnvinfer_vc_plugin.so", "libnvinfer_dispatch.so", "libnvinfer_lean.so")):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    continue
    try:
        ctypes.CDLL("libnvinfer.so.10")
        ctypes.CDLL("libnvonnxparser.so.10")
        return True
    except OSError:
        return False


def create_ort_runner(
    onnx_path: str,
    gpu_mem_limit_mb: int = 768,
    enable_trt: bool = True,
    trt_cache_dir: str = "~/lka_ws/models/trt_cache",
) -> "OrtRunner":
    return OrtRunner(
        onnx_path=onnx_path,
        gpu_mem_limit_mb=gpu_mem_limit_mb,
        enable_trt=enable_trt,
        trt_cache_dir=trt_cache_dir,
    )


class OrtRunner:
    """Thin ONNX Runtime wrapper with cached TensorRT FP16 and clean CUDA/CPU fallback."""

    def __init__(
        self,
        onnx_path: str,
        gpu_mem_limit_mb: int = 768,
        enable_trt: bool = True,
        trt_cache_dir: str = "~/lka_ws/models/trt_cache",
    ):
        import onnxruntime as ort

        self.onnx_path = os.path.expanduser(onnx_path)
        if not os.path.isfile(self.onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass

        has_trt_lib = _preload_tensorrt_libs() if enable_trt else False
        use_trt = has_trt_lib and os.environ.get("LKA_DISABLE_TRT", "0") != "1"
        cache_dir = os.path.expanduser(trt_cache_dir)
        avail = ort.get_available_providers()
        providers: List[Any] = []

        if use_trt and "TensorrtExecutionProvider" in avail:
            os.makedirs(cache_dir, exist_ok=True)
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "trt_fp16_enable": True,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": cache_dir,
                        "trt_max_workspace_size": 512 * 1024 * 1024,
                    },
                )
            )
        if "CUDAExecutionProvider" in avail:
            providers.append(
                (
                    "CUDAExecutionProvider",
                    {"gpu_mem_limit": int(gpu_mem_limit_mb) * 1024 * 1024},
                )
            )
        providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        try:
            self.session = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=providers)
        except Exception:
            fallback = [
                p for p in providers if not (isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider")
            ]
            self.session = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=fallback)

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.input_shapes = [i.shape for i in self.session.get_inputs()]
        used = self.session.get_providers()
        self.provider = used[0] if used else "unknown"

    def run(self, feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
        return self.session.run(None, feed)

    def run_single(self, tensor: np.ndarray) -> List[np.ndarray]:
        return self.session.run(None, {self.input_names[0]: tensor})
