"""Step 2: replay cached detections through the real SafeSight pipeline.

Everything after detection runs exactly as in production (tracking, helmet/vest matching, pose,
blurring, rules, clips); only the detector's output comes from the cache. Used for every
experiment, so rule settings and code changes can be compared on identical detections.
"""
# ruff: noqa: I001  (common must be imported first: it puts the edge package on the path)
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
from common import ROOT, camera_dict

from safesight_edge.config import parse_camera
from safesight_edge.pipeline import CameraPipeline
from safesight_edge.source import VideoSource
from safesight_edge.types import Detection

CACHE = Path(__file__).with_name("cache")


def replay(clip: dict, rules: dict | None = None, log_tracks: bool = False) -> dict:
    cache = json.loads((CACHE / f"{clip['id']}.json").read_text())
    by_index = {f["i"]: f["d"] for f in cache["frames"]}
    tmp = tempfile.mkdtemp(prefix="ss_replay_")
    try:
        cam = parse_camera(camera_dict(clip, str(ROOT / clip["file"]), tmp, rules))
        pipe = CameraPipeline(cam)
        src = VideoSource(cam.source, process_fps=cam.process_fps)
        events, tracks = [], []
        for fr in src.frames():
            if pipe.tracker is None:
                step = round(src.fps / cam.process_fps) if cam.process_fps < src.fps else 1
                pipe.start(src.fps / step)
            dets = [Detection(box=np.array(d[1:5], dtype=np.float32), score=d[5], label=d[0])
                    for d in by_index.get(fr.index, [])]
            for ev in pipe.process(fr, dets):
                events.append({"rule": ev.rule, "label": ev.label, "track_id": ev.track_id,
                               "t_start": round(ev.started_at_s, 2), "t_fired": round(ev.fired_at_s, 2),
                               "box_norm": [round(v, 4) for v in ev.box_norm], "zone": ev.zone,
                               "frame_index": fr.index})
            if log_tracks:
                for tr in pipe.tracker.tracks:
                    if tr.frames_since_update == 0 and tr.confirmed:
                        tracks.append({"i": fr.index, "t": round(fr.t, 2), "id": tr.id,
                                       "box": [round(float(v), 1) for v in tr.box],
                                       "ppe": {k: v for k, v in tr.ppe.items()}})
        pipe.finish()
        return {"clip": clip["id"], "events": events, "tracks": tracks, "fps": src.fps}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
