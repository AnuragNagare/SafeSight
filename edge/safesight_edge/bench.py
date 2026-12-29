"""How many cameras can this computer handle?

Runs the full pipeline (detector, tracker, pose, privacy, rules, clip rendering) on a video
as fast as it can, measures milliseconds per frame, and turns that into cameras supported at
a target analysis rate. One process, models loaded once: the same setup as `site`.
"""
from __future__ import annotations

import os
import platform
import tempfile
import time

from .config import CameraConfig
from .pipeline import CameraPipeline
from .source import VideoSource


def run_bench(cam: CameraConfig, frames: int = 150, warmup: int = 10, target_fps: float = 10.0) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        cam.out_dir = tmp
        cam.clips.pre_s = 2.0
        pipe = CameraPipeline(cam)
        src = VideoSource(cam.source)
        n, people, t_run = 0, 0, 0.0
        for fr in src.frames():
            if pipe.tracker is None:
                pipe.start(src.fps)
            t = time.perf_counter()
            pipe.process(fr)
            dt = time.perf_counter() - t
            n += 1
            if n > warmup:
                t_run += dt
                people += len([tr for tr in pipe.tracker.tracks if tr.frames_since_update == 0])
            if n >= frames + warmup:
                break
        pipe.finish()
        measured = max(n - warmup, 1)
        frame_ms = 1000 * t_run / measured
        stages = pipe.timer.summary_ms()
    return {
        "machine": f"{platform.processor() or platform.machine()} x{os.cpu_count()}",
        "detector": getattr(pipe.detector, "version", "?"),
        "detector_runtime": getattr(pipe.detector, "provider", "?"),
        "pose": getattr(pipe.pose, "version", None),
        "frames_measured": measured,
        "avg_people_per_frame": round(people / measured, 1),
        "frame_ms": round(frame_ms, 1),
        "stage_ms": stages,
        "max_fps_one_camera": round(1000 / frame_ms, 1),
        "target_fps_per_camera": target_fps,
        "cameras_supported": int(1000 / (frame_ms * target_fps)),
    }


def run_batch_bench(cam: CameraConfig, cameras: int = 4, repeats: int = 10) -> dict:
    """Detector only: N cameras' frames one by one versus in one batch (what the site runner does)."""
    import cv2

    from .detectors import build_detector
    det = build_detector(cam.detector)
    cap = cv2.VideoCapture(cam.source)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
    frames = []
    for i in range(cameras):
        cap.set(cv2.CAP_PROP_POS_FRAMES, (i * n) // max(cameras, 1))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    idx = list(range(len(frames)))

    def timed(fn):
        fn()
        t = time.perf_counter()
        for _ in range(repeats):
            fn()
        return 1000 * (time.perf_counter() - t) / repeats

    seq = timed(lambda: [det.detect(f, i) for f, i in zip(frames, idx)])
    bat = timed(lambda: det.detect_batch(frames, idx))
    return {"detector": getattr(det, "version", "?"), "runtime": getattr(det, "provider", "?"),
            "cameras": len(frames), "one_by_one_ms": round(seq, 1), "batched_ms": round(bat, 1),
            "speedup": round(seq / bat, 2) if bat else None,
            "note": "batching helps on a GPU; the site runner turns it on automatically there"}
