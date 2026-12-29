"""ONNX Runtime sessions on CPU, CUDA or TensorRT, chosen in the camera config.

    device: auto       CUDA if onnxruntime-gpu and a GPU are present, else CPU
    device: cpu
    device: cuda       NVIDIA GPU (pip install onnxruntime-gpu)
    device: tensorrt   NVIDIA GPU with TensorRT: fastest; the first start builds an engine
                       (can take minutes) and caches it next to the model
    fp16: true         half precision on TensorRT (about 2x faster, tiny accuracy change)
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


class RuntimeError_(RuntimeError):
    pass


def providers_for(device: str, fp16: bool, model_path: str, available: list[str]) -> list:
    device = (device or "auto").lower()
    cache = str(Path(model_path).resolve().parent / "trt_cache")
    trt = ("TensorrtExecutionProvider", {"trt_fp16_enable": bool(fp16), "trt_engine_cache_enable": True,
                                         "trt_engine_cache_path": cache})
    cuda = ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
    if device == "cpu":
        return ["CPUExecutionProvider"]
    if device == "auto":
        return ([cuda] if "CUDAExecutionProvider" in available else []) + ["CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError_("device 'cuda' needs onnxruntime-gpu and an NVIDIA GPU "
                                "(pip uninstall onnxruntime; pip install onnxruntime-gpu)")
        return [cuda, "CPUExecutionProvider"]
    if device == "tensorrt":
        if "TensorrtExecutionProvider" not in available:
            raise RuntimeError_("device 'tensorrt' needs onnxruntime-gpu built with TensorRT and the TensorRT "
                                "libraries on PATH")
        Path(cache).mkdir(parents=True, exist_ok=True)
        return [trt, cuda, "CPUExecutionProvider"]
    raise RuntimeError_(f"unknown device '{device}' (auto | cpu | cuda | tensorrt)")


MAX_TRT_BATCH = 16      # pose runs on up to 16 people a frame; detectors on up to 16 cameras


def trt_batch_profile(model_path: str) -> dict:
    """TensorRT options for a model that takes any batch size: one engine for batches 1-16.

    Without them TensorRT builds a new engine every time the batch size changes (with pose, every
    time the number of people in view changes): 2.3 s a frame on a busy site in our GPU test.
    """
    import onnxruntime as ort
    try:
        inp = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"]).get_inputs()[0]
    except Exception:          # unreadable here: TensorRT then rebuilds per batch size, as before
        return {}
    dims = inp.shape
    if not dims or isinstance(dims[0], int) or not all(isinstance(d, int) for d in dims[1:]):
        return {}
    rest = "x".join(str(d) for d in dims[1:])
    return {"trt_profile_min_shapes": f"{inp.name}:1x{rest}",
            "trt_profile_opt_shapes": f"{inp.name}:{MAX_TRT_BATCH // 2}x{rest}",
            "trt_profile_max_shapes": f"{inp.name}:{MAX_TRT_BATCH}x{rest}"}


def make_session(model_path: str, device: str = "auto", fp16: bool = False, threads: int = 0):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    provs = providers_for(device, fp16, model_path, ort.get_available_providers())
    if provs and isinstance(provs[0], tuple) and provs[0][0] == "TensorrtExecutionProvider":
        provs[0] = (provs[0][0], {**provs[0][1], **trt_batch_profile(model_path)})
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=provs)
    log.info("%s on %s", Path(model_path).name, sess.get_providers()[0])
    return sess


def batch_dim(session) -> int | None:
    """Fixed batch size of the model's input, or None if it takes any batch size."""
    b = session.get_inputs()[0].shape[0]
    return b if isinstance(b, int) else None
