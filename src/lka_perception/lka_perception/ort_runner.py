"""Shared ONNX Runtime runner: TensorRT FP16 (cached) -> CUDA -> CPU + fast preprocessing."""

from __future__ import annotations

import ctypes
import glob
import os
import site
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGENET_INV_STD_255 = tuple(float(v) for v in (1.0 / (255.0 * IMAGENET_STD)))
IMAGENET_NEG_MEAN_OVER_STD = tuple(float(v) for v in (-IMAGENET_MEAN / IMAGENET_STD))


def preprocess_to_nchw(
    raw: np.ndarray,
    out_nchw: np.ndarray,
    encoding: str = "bgra8",
    scale: Tuple[float, float, float] = IMAGENET_INV_STD_255,
    bias: Tuple[float, float, float] = IMAGENET_NEG_MEAN_OVER_STD,
) -> np.ndarray:
    """Resize first, then normalize channels directly into a preallocated (1,3,H,W) float32 buffer.

    Avoids full-frame bgra->bgr copies and intermediate float32 allocations (~7x faster than naive).
    """
    _, _, dst_h, dst_w = out_nchw.shape
    small = (
        raw
        if (raw.shape[0] == dst_h and raw.shape[1] == dst_w)
        else cv2.resize(raw, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
    )
    # Map channel order to RGB without an extra cvtColor allocation
    c_idx = (0, 1, 2) if encoding in ("rgb8", "rgba8") else (2, 1, 0)
    np.multiply(small[:, :, c_idx[0]], scale[0], out=out_nchw[0, 0], casting="unsafe")
    out_nchw[0, 0] += bias[0]
    np.multiply(small[:, :, c_idx[1]], scale[1], out=out_nchw[0, 1], casting="unsafe")
    out_nchw[0, 1] += bias[1]
    np.multiply(small[:, :, c_idx[2]], scale[2], out=out_nchw[0, 2], casting="unsafe")
    out_nchw[0, 2] += bias[2]
    return out_nchw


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
            base = os.path.basename(path)
            if any(
                base.startswith(p)
                for p in (
                    "libnvinfer.so",
                    "libnvinfer_plugin.so",
                    "libnvonnxparser.so",
                    "libnvinfer_vc_plugin.so",
                    "libnvinfer_dispatch.so",
                    "libnvinfer_lean.so",
                )
            ):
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
    """Thin ONNX Runtime wrapper with cached TensorRT FP16, low-spin threads, and CUDA IOBinding."""

    def __init__(
        self,
        onnx_path: str,
        gpu_mem_limit_mb: int = 768,
        enable_trt: bool = True,
        trt_cache_dir: str = "~/lka_ws/models/trt_cache",
    ):
        import onnxruntime as ort

        self._ort = ort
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
                        "trt_max_workspace_size": 256 * 1024 * 1024,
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
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        try:
            self.session = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=providers)
        except Exception:
            fallback = [
                p for p in providers if not (isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider")
            ]
            self.session = ort.InferenceSession(self.onnx_path, sess_options=opts, providers=fallback)

        self.input_names = [i.name for i in self.session.get_inputs()]
        self.input_shapes = [i.shape for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        used = self.session.get_providers()
        self.provider = used[0] if used else "unknown"

        # Lazy reusable CUDA OrtValue + IOBinding for single-input static-shape runs
        self._io_binding = None
        self._io_input_ov = None
        self._io_input_shape = None
        self._use_iobind = self.provider in ("TensorrtExecutionProvider", "CUDAExecutionProvider")

    def run(self, feed: Dict[str, np.ndarray]) -> List[np.ndarray]:
        return self.session.run(None, feed)

    def run_single(self, tensor: np.ndarray) -> List[np.ndarray]:
        if self._use_iobind:
            try:
                if self._io_binding is None or self._io_input_shape != tensor.shape:
                    self._io_input_ov = self._ort.OrtValue.ortvalue_from_numpy(tensor, "cuda", 0)
                    io = self.session.io_binding()
                    io.bind_ortvalue_input(self.input_names[0], self._io_input_ov)
                    for out_name in self.output_names:
                        io.bind_output(out_name, "cpu")
                    self._io_binding = io
                    self._io_input_shape = tensor.shape
                else:
                    self._io_input_ov.update_inplace(tensor)
                self.session.run_with_iobinding(self._io_binding)
                return self._io_binding.copy_outputs_to_cpu()
            except Exception:
                self._use_iobind = False
                self._io_binding = None
                self._io_input_ov = None
        return self.session.run(None, {self.input_names[0]: tensor})
