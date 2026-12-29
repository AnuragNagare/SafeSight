"""Replays detections from a JSONL file, optionally with model-like errors added.

Used for the synthetic demo and for tests: it lets the tracker, rules and alerting be
developed and measured before a real PPE model exists. The noise options imitate what a
real detector does wrong (missed items, box jitter, score wobble, spurious boxes), so a rule
that only works on perfect detections fails here first.
"""
from __future__ import annotations

import json

import numpy as np

from ..types import Detection


class ScriptedDetector:
    name = "scripted"
    version = "truth-replay-1"

    def __init__(self, truth_path: str, noise: dict | None = None):
        self.frames: dict[int, list[dict]] = {}
        with open(truth_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    self.frames[int(rec["frame"])] = rec["objects"]
        noise = noise or {}
        self.drop = {k: float(v) for k, v in noise.get("drop", {}).items()}   # label -> drop rate
        self.jitter_px = float(noise.get("jitter_px", 0.0))
        self.false_positive_rate = float(noise.get("false_positive_rate", 0.0))
        self.rng = np.random.default_rng(int(noise.get("seed", 0)))

    def detect_batch(self, images, frame_indices):
        return [self.detect(im, i) for im, i in zip(images, frame_indices)]

    def detect(self, image: np.ndarray, frame_index: int) -> list[Detection]:
        h, w = image.shape[:2]
        out = []
        for obj in self.frames.get(frame_index, []):
            label = obj["label"]
            if self.rng.random() < self.drop.get(label, 0.0):
                continue
            box = np.asarray(obj["box"], dtype=np.float32)
            if self.jitter_px:
                box = box + self.rng.normal(0, self.jitter_px, 4).astype(np.float32)
            score = float(np.clip(obj.get("score", 0.9) + self.rng.normal(0, 0.05), 0.05, 1.0))
            out.append(Detection(box=box, score=score, label=label))
        if self.rng.random() < self.false_positive_rate:
            x, y = self.rng.uniform(0, w - 40), self.rng.uniform(0, h - 40)
            out.append(Detection(box=np.array([x, y, x + 30, y + 30], np.float32),
                                 score=float(self.rng.uniform(0.3, 0.6)), label="helmet"))
        return out
