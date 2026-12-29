"""Step 1: run the detectors once on every clip and save what they found.

The slow part of SafeSight is detection (about 0.4 s a frame on 2 CPU cores with the larger
models). Every experiment after this (rule settings, the fall fix) replays these detections
through the real pipeline, so each one takes minutes instead of an hour.

    python eval/real_footage/cache_detections.py            # -> eval/real_footage/cache/<clip>.json
"""
# ruff: noqa: I001  (common must be imported first: it puts the edge package on the path)
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from common import ROOT, camera_dict, clips

from safesight_edge.config import parse_camera
from safesight_edge.detectors import build_detector
from safesight_edge.source import VideoSource

OUT = Path(__file__).with_name("cache")


def main(only: list[str]) -> int:
    OUT.mkdir(exist_ok=True)
    det = None
    for clip in clips():
        if only and clip["id"] not in only:
            continue
        dst = OUT / f"{clip['id']}.json"
        if dst.exists():
            continue
        cam = parse_camera(camera_dict(clip, str(ROOT / clip["file"]), "/tmp/unused"))
        det = det or build_detector(cam.detector)
        src = VideoSource(cam.source, process_fps=cam.process_fps)
        frames, t0 = [], time.time()
        for fr in src.frames():
            ds = det.detect(fr.image, fr.index)
            frames.append({"i": fr.index, "t": round(fr.t, 4),
                           "d": [[d.label, *[round(float(v), 1) for v in d.box], round(float(d.score), 3)]
                                 for d in ds]})
        dst.write_text(json.dumps({"clip": clip["id"], "fps": src.fps, "size": list(src.size), "frames": frames}))
        print(f"{clip['id']}: {len(frames)} frames in {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
