"""SafeSight speed test on an NVIDIA GPU: CPU vs CUDA vs TensorRT.

Run through scripts/bench_gpu.ps1 (Windows) or directly:
    python scripts/bench_gpu.py              # writes runs/bench_gpu.json and prints a table

1. Each model alone (batch 1, and batch 8 where the model takes any batch size).
2. The full SafeSight pipeline (people + helmet/vest + tracking + pose + blurring + rules + clips)
   on real construction footage with 2 and 12 workers, and how many cameras that allows.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT = ROOT / "runs" / "bench_gpu.json"


def add_gpu_libraries():
    """Put the pip-installed CUDA, cuDNN and TensorRT libraries where Windows will find them."""
    dirs = []
    for pkg in ("tensorrt_libs", "tensorrt_bindings"):
        try:
            mod = __import__(pkg)
            dirs.append(str(Path(mod.__file__).parent))
        except Exception:
            pass
    site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    dirs += [str(p) for p in site.glob("*/bin")] + [str(p) for p in site.glob("*/lib")]
    for d in dirs:
        if os.path.isdir(d):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
    return dirs


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return "unknown"


def session(path: Path, device: str, ort):
    sys.path.insert(0, str(ROOT / "edge"))
    from safesight_edge.runtime import make_session
    return make_session(str(path), device=device, fp16=(device == "tensorrt"))


def time_model(path: Path, device: str, batch: int, ort, runs: int = 100) -> dict:
    import numpy as np
    s = session(path, device, ort)
    inp = s.get_inputs()[0]
    if isinstance(inp.shape[0], int) and inp.shape[0] != batch:
        return {"skipped": f"model has a fixed batch of {inp.shape[0]}"}
    shape = [batch] + [d if isinstance(d, int) else 640 for d in inp.shape[1:]]
    x = np.random.rand(*shape).astype(np.float16 if "float16" in inp.type else np.float32)
    feed = {inp.name: x}
    for _ in range(15):
        s.run(None, feed)
    t = time.perf_counter()
    for _ in range(runs):
        s.run(None, feed)
    ms = 1000 * (time.perf_counter() - t) / runs
    return {"provider": s.get_providers()[0], "batch": batch, "ms": round(ms, 2), "ms_per_image": round(ms / batch, 2)}


def pipeline(config: Path, device: str, frames: int = 200) -> dict:
    import yaml
    sys.path.insert(0, str(ROOT / "edge"))
    from safesight_edge.bench import run_bench
    from safesight_edge.config import parse_camera
    data = yaml.safe_load(config.read_text())
    for m in data["detector"].get("models", []):
        m["device"], m["fp16"] = device, device == "tensorrt"
    data["pose"]["device"], data["pose"]["fp16"] = device, device == "tensorrt"
    cam = parse_camera(data, config.parent)
    r = run_bench(cam, frames=frames, target_fps=10.0)
    return {k: r[k] for k in ("detector_runtime", "avg_people_per_frame", "frame_ms", "stage_ms",
                              "max_fps_one_camera", "cameras_supported")}


def main() -> int:
    dll_dirs = add_gpu_libraries()
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    avail = ort.get_available_providers()
    res = {"gpu": gpu_name(), "cpu": f"{platform.processor()} x{os.cpu_count()}", "python": sys.version.split()[0],
           "onnxruntime": ort.__version__, "providers": avail, "models": {}, "pipeline": {}, "errors": []}
    print(f"GPU: {res['gpu']}\nonnxruntime {ort.__version__}, providers: {avail}\n")
    devices = ["cpu"] + [d for d, p in (("cuda", "CUDAExecutionProvider"), ("tensorrt", "TensorrtExecutionProvider"))
                         if p in avail]
    if "tensorrt" in devices:
        print("TensorRT builds an engine for each model the first time: this can take several minutes.\n")

    for name in ("yolox_s.onnx", "safesight_ppe_s.onnx", "safesight_ppe_nano.onnx", "rtmpose_t.onnx"):
        path = MODELS / name
        if not path.exists():
            res["errors"].append(f"missing {path}")
            continue
        for dev in devices:
            for b in (1, 8):
                key = f"{name}|{dev}|b{b}"
                try:
                    r = time_model(path, dev, b, ort, runs=30 if dev == "cpu" else 100)
                    res["models"][key] = r
                    print(f"{name:26s} {dev:9s} batch {b}: {r}")
                except Exception as e:
                    res["errors"].append(f"{key}: {e}")
                    print(f"{name:26s} {dev:9s} batch {b}: FAILED {str(e)[:200]}")
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(res, indent=2))

    clips = {"2 workers (brickwork)": ROOT / "configs/construction/brickwork.yaml",
             "12 workers (concrete pour)": ROOT / "configs/construction/concrete_pour.yaml"}
    for label, cfg in clips.items():
        for dev in [d for d in devices if d != "cpu"] or ["cpu"]:
            key = f"{label}|{dev}"
            try:
                r = pipeline(cfg, dev)
                res["pipeline"][key] = r
                print(f"\nfull pipeline, {label}, {dev}: {r['frame_ms']} ms a frame -> "
                      f"{r['max_fps_one_camera']} fps, about {r['cameras_supported']} cameras at 10 fps")
            except Exception as e:
                res["errors"].append(f"{key}: {e}\n{traceback.format_exc()[-800:]}")
                print(f"\nfull pipeline, {label}, {dev}: FAILED {str(e)[:300]}")
            OUT.write_text(json.dumps(res, indent=2))

    res["dll_dirs"] = dll_dirs
    OUT.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
