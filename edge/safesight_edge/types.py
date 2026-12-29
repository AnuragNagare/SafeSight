"""Core data types shared by the edge pipeline."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

PERSON = "person"


@dataclass
class Detection:
    """One detector output in pixel coordinates (x1, y1, x2, y2)."""

    box: np.ndarray
    score: float
    label: str

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (float(x1 + x2) / 2, float(y1 + y2) / 2)


@dataclass
class Track:
    """A person followed over time. Rules read tracks, never raw detections."""

    id: int
    box: np.ndarray
    score: float
    hits: int = 1
    age: int = 1
    frames_since_update: int = 0
    confirmed: bool = False
    # translation per frame, same for all four corners: size is never extrapolated
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    last_box: Optional[np.ndarray] = None      # last matched (not predicted) box
    # PPE status in the current frame: item -> True (worn) / False (missing)
    ppe: dict = field(default_factory=dict)
    # recent (t, aspect_ratio) samples, used by the fall rule
    shape_history: deque = field(default_factory=lambda: deque(maxlen=300))
    # 17 COCO keypoints (x, y, score) from the pose model, and the frame time they are from
    keypoints: Optional[np.ndarray] = None
    keypoints_t: float = -1.0

    @property
    def foot_point(self) -> tuple[float, float]:
        x1, _, x2, y2 = self.box
        return (float(x1 + x2) / 2, float(y2))

    @property
    def aspect(self) -> float:
        """Width / height. Upright people are well below 1, people lying down above 1."""
        x1, y1, x2, y2 = self.box
        return float(x2 - x1) / max(float(y2 - y1), 1.0)


@dataclass
class RuleHit:
    """A rule that has just decided to raise an event."""

    rule: str
    label: str
    track_id: int
    started_at: float          # stream time (s) when the condition first held
    fired_at: float            # stream time (s) when the event was raised
    confidence: float          # share of samples in the window that agreed
    box: np.ndarray
    zone: Optional[str] = None
