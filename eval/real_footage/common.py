"""Shared settings for the real-footage evaluation (see eval/real_footage/README.md)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "edge"))

MODELS = ROOT / "models"
PROCESS_FPS = 10.0               # the product's default analysis rate
CLIPS_FILE = Path(__file__).with_name("clips.json")


def clips() -> list[dict]:
    return json.loads(CLIPS_FILE.read_text())


def camera_dict(clip: dict, video: str, out_dir: str, rules: dict | None = None) -> dict:
    """The camera config used for every clip: the larger models and the shipped rule settings
    (config.DEFAULT_RULES). Unsafe lifting is left out: it is not scored here."""
    r = {"posture": {"enabled": False}}
    for k, v in (rules or {}).items():
        r[k] = {**r.get(k, {}), **v}
    return {
        "id": clip["id"], "name": clip["id"], "source": video, "out_dir": out_dir,
        "process_fps": PROCESS_FPS,
        "detector": {"kind": "multi", "models": [
            {"kind": "onnx-yolox", "model_path": str(MODELS / "yolox_s.onnx"), "classes": "coco",
             "keep": ["person"], "conf_threshold": 0.3},
            {"kind": "onnx-yolox", "model_path": str(MODELS / "safesight_ppe_s.onnx"),
             "classes": ["person", "helmet", "vest", "no_helmet", "no_vest"],
             "keep": ["helmet", "vest", "no_helmet", "no_vest"], "conf_threshold": 0.3}]},
        "ppe": {"positive": {"helmet": ["helmet"], "vest": ["vest"]},
                "negative": {"helmet": ["no_helmet"], "vest": ["no_vest"]}},
        "pose": {"enabled": True, "model_path": str(MODELS / "rtmpose_t.onnx"), "every_n_frames": 2,
                 "min_box_height": 60},
        "rules": r,
        "zones": clip.get("zones", []),
        "clips": {"pre_s": 3, "post_s": 3},
    }
