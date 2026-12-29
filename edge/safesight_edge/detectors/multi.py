"""Several detectors as one: e.g. a COCO person model plus a PPE model.

Each member keeps only the labels it is good at (`keep`), so a strong general person
detector can be paired with a PPE model trained on fewer, closer images.
"""
from __future__ import annotations

import numpy as np

from ..types import Detection


class MultiDetector:
    name = "multi"

    def __init__(self, members: list):
        self.members = members
        self.version = "+".join(getattr(m, "version", "?") for m in members)
        self.provider = ",".join(str(getattr(m, "provider", "")) for m in members)

    def detect(self, image: np.ndarray, frame_index: int) -> list[Detection]:
        return self.detect_batch([image], [frame_index])[0]

    def detect_batch(self, images, frame_indices):
        out: list[list[Detection]] = [[] for _ in images]
        for m in self.members:
            res = m.detect_batch(images, frame_indices) if hasattr(m, "detect_batch") else \
                [m.detect(im, i) for im, i in zip(images, frame_indices)]
            for k, r in enumerate(res):
                out[k] += r
        return out
