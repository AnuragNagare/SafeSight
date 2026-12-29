"""Attach PPE detections (helmet, vest, ...) to the person tracks that wear them.

An item belongs to a person when its centre sits in the body region where that item is
worn: a helmet in the top part of the box, a vest across the torso. Each item goes to at
most one person (the closest fit), so two workers standing close do not share a helmet.
"""
from __future__ import annotations

from .config import PPEConfig
from .types import Detection, Track

# vertical band of the person box (0 = top, 1 = bottom) where each item's centre must lie
WORN_BAND = {
    "helmet": (-0.10, 0.30),
    "vest": (0.15, 0.70),
    "gloves": (0.30, 0.80),
    "goggles": (-0.05, 0.25),
}
DEFAULT_BAND = (0.0, 1.0)


def _fit(track: Track, det: Detection, item: str) -> float | None:
    """How well det sits where `item` is worn on this person: lower is better, None if not at all."""
    x1, y1, x2, y2 = track.box
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx, cy = det.center
    if not (x1 - 0.1 * w <= cx <= x2 + 0.1 * w):
        return None
    lo, hi = WORN_BAND.get(item, DEFAULT_BAND)
    rel_y = (cy - y1) / h
    if not lo <= rel_y <= hi:
        return None
    return abs(cx - (x1 + x2) / 2) / w + abs(rel_y - (lo + hi) / 2)


def assign_ppe(tracks: list[Track], detections: list[Detection], cfg: PPEConfig) -> None:
    """Set track.ppe[item] = True (worn) or False (missing / negative class seen) for each item."""
    label_to = {}
    for item, labels in cfg.positive.items():
        for lb in labels:
            label_to[lb] = (item, True)
    for item, labels in cfg.negative.items():
        for lb in labels:
            label_to[lb] = (item, False)
    items = set(cfg.positive) | set(cfg.negative)
    for t in tracks:
        t.ppe = {item: False for item in items}

    negatives: set[tuple[int, str]] = set()
    for det in detections:
        if det.label not in label_to:
            continue
        item, worn = label_to[det.label]
        best, best_fit = None, None
        for t in tracks:
            f = _fit(t, det, item)
            if f is not None and (best_fit is None or f < best_fit):
                best, best_fit = t, f
        if best is None:
            continue
        if worn:
            best.ppe[item] = True
        else:
            negatives.add((best.id, item))
    # an explicit "no_helmet" detection wins over a nearby helmet box
    for t in tracks:
        for item in items:
            if (t.id, item) in negatives:
                t.ppe[item] = False
