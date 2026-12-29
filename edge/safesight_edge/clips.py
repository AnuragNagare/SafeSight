"""Event clips: a rolling pre-roll buffer and recorders that add the post-roll.

Frames enter the buffer already blurred and downscaled, so memory stays bounded
(5 s at 15 fps and 960 px wide is about 110 MB) and no clip can contain a face.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np


def downscale(image: np.ndarray, max_width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w <= max_width:
        return image
    r = max_width / w
    return cv2.resize(image, (max_width, int(round(h * r))), interpolation=cv2.INTER_AREA)


class PreRollBuffer:
    def __init__(self, seconds: float):
        self.seconds = seconds
        self.frames: deque[tuple[float, np.ndarray]] = deque()

    def push(self, t: float, image: np.ndarray):
        self.frames.append((t, image))
        while self.frames and self.frames[0][0] < t - self.seconds:
            self.frames.popleft()

    def snapshot(self) -> list[tuple[float, np.ndarray]]:
        return list(self.frames)


class ClipRecorder:
    """Writes pre-roll frames, then live frames until `end_t`. Call feed() every frame."""

    def __init__(self, path: Path, pre: list[tuple[float, np.ndarray]], end_t: float, fps: float):
        self.path = path
        self.end_t = end_t
        self.fps = fps
        self.writer = None
        self.frames_written = 0
        for _, img in pre:
            self._write(img)

    def _write(self, img: np.ndarray):
        if self.writer is None:
            h, w = img.shape[:2]
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"),
                                          self.fps, (w, h))
        self.writer.write(img)
        self.frames_written += 1

    def feed(self, t: float, img: np.ndarray) -> bool:
        """Add a frame; returns True once the clip is complete and closed."""
        if t <= self.end_t:
            self._write(img)
            return False
        self.close()
        return True

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
