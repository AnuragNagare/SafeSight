from __future__ import annotations

from typing import Protocol

import numpy as np

from ..types import Detection


class Detector(Protocol):
    name: str
    version: str

    def detect(self, image: np.ndarray, frame_index: int) -> list[Detection]:
        ...

    def detect_batch(self, images: list[np.ndarray], frame_indices: list[int]) -> list[list[Detection]]:
        ...
