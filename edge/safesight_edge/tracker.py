"""Person tracker in the style of ByteTrack.

Two matching passes: confident detections first, then low-score ones against the tracks
left over (a partly hidden worker still keeps their ID). Motion is a constant-velocity
prediction smoothed with an exponential average, which is enough for fixed CCTV at 10-30 fps.
A track is only "confirmed" after min_hits matches, so one-frame ghosts never reach the rules.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import TrackerConfig
from .types import Detection, Track


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def _foot_match(tracks: list[Track], dets: list[Detection], max_dist: float):
    """Match by foot position, scaled by the track's height.

    A person who falls or bends changes box shape so much that IoU drops to almost nothing,
    but their feet stay put. Without this pass a fall would start a new track and the fall
    rule would lose the "was upright a moment ago" history it needs.
    """
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))
    cost = np.full((len(tracks), len(dets)), 1e6, dtype=np.float32)
    for i, t in enumerate(tracks):
        ref = t.last_box if t.last_box is not None else t.box
        tx, ty = float(ref[0] + ref[2]) / 2, float(ref[3])
        th = max(float(ref[3] - ref[1]), 1.0)
        for j, d in enumerate(dets):
            dx = (d.box[0] + d.box[2]) / 2 - tx
            dy = d.box[3] - ty
            cost[i, j] = np.hypot(dx, dy) / th
    rows, cols = linear_sum_assignment(cost)
    pairs = [(r, c) for r, c in zip(rows, cols) if cost[r, c] <= max_dist]
    mt, md = {r for r, _ in pairs}, {c for _, c in pairs}
    return (pairs, [i for i in range(len(tracks)) if i not in mt],
            [j for j in range(len(dets)) if j not in md])


def _match(tracks: list[Track], dets: list[Detection], thr: float):
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))
    iou = iou_matrix(np.stack([t.box for t in tracks]), np.stack([d.box for d in dets]))
    rows, cols = linear_sum_assignment(-iou)
    pairs = [(r, c) for r, c in zip(rows, cols) if iou[r, c] >= thr]
    mt, md = {r for r, _ in pairs}, {c for _, c in pairs}
    return (pairs, [i for i in range(len(tracks)) if i not in mt],
            [j for j in range(len(dets)) if j not in md])


class Tracker:
    def __init__(self, cfg: TrackerConfig, fps: float):
        self.cfg = cfg
        self.max_lost = max(1, int(round(cfg.max_lost_s * fps)))
        self.tracks: list[Track] = []
        self._next_id = 1

    def _predict(self):
        for t in self.tracks:
            if t.last_box is None:
                t.last_box = t.box.copy()
            if t.frames_since_update > 0:
                t.velocity *= 0.7                        # trust the motion less while lost
            t.box = t.box + t.velocity
            t.age += 1
            t.frames_since_update += 1

    def _update(self, t: Track, d: Detection):
        k = max(t.frames_since_update, 1)
        last = t.last_box if t.last_box is not None else t.box
        # move of the foot point (bottom centre): stable even when the box changes shape
        dx = ((d.box[0] + d.box[2]) - (last[0] + last[2])) / 2 / k
        dy = (d.box[3] - last[3]) / k
        v = np.array([dx, dy, dx, dy], dtype=np.float32)
        t.velocity = 0.6 * t.velocity + 0.4 * v
        t.box = d.box.astype(np.float32).copy()
        t.last_box = t.box.copy()
        t.score = d.score
        t.hits += 1
        t.frames_since_update = 0
        if t.hits >= self.cfg.min_hits:
            t.confirmed = True

    def update(self, detections: list[Detection]) -> list[Track]:
        """Feed this frame's person detections; returns confirmed tracks seen this frame."""
        self._predict()
        high = [d for d in detections if d.score >= self.cfg.high_threshold]
        low = [d for d in detections if self.cfg.low_threshold <= d.score < self.cfg.high_threshold]

        pairs, left_t, left_d = _match(self.tracks, high, self.cfg.iou_threshold)
        for ti, di in pairs:
            self._update(self.tracks[ti], high[di])
        remaining = [self.tracks[i] for i in left_t]
        pairs2, left_t2, _ = _match(remaining, low, max(self.cfg.iou_threshold, 0.5))
        for ti, di in pairs2:
            self._update(remaining[ti], low[di])

        # third pass: shape changed (fall, bend), feet did not move
        remaining = [remaining[i] for i in left_t2 if remaining[i].confirmed]
        unmatched_high = [high[j] for j in left_d]
        pairs3, _, left_d3 = _foot_match(remaining, unmatched_high, self.cfg.foot_match_distance)
        for ti, di in pairs3:
            remaining[ti].velocity[:] = 0                # old motion says nothing about a fall
            self._update(remaining[ti], unmatched_high[di])
        left_d = [left_d[j] for j in left_d3]

        for di in left_d:                                   # unmatched confident boxes: new tracks
            d = high[di]
            self.tracks.append(Track(id=self._next_id, box=d.box.astype(np.float32).copy(),
                                     score=d.score, confirmed=self.cfg.min_hits <= 1,
                                     last_box=d.box.astype(np.float32).copy()))
            self._next_id += 1

        self.tracks = [t for t in self.tracks if t.frames_since_update <= self.max_lost]
        return [t for t in self.tracks if t.confirmed and t.frames_since_update == 0]
