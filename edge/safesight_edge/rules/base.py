"""Shared logic that keeps rules from crying wolf.

A rule produces one yes/no sample per track per frame. It only fires when, over the last
`min_duration_s`, the track has been watched for the whole window and at least `vote_ratio`
of the samples said yes. After firing, the same track and label stay quiet for `cooldown_s`.
This turns a flickering detector into a stable alarm without hiding real, lasting problems.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..config import RuleConfig
from ..types import RuleHit, Track

HISTORY_S = 120.0


def episode_start(hist, t: float, block_s: float = 1.0, min_ratio: float = 0.5) -> float:
    """When did the current problem start? Walk back from t in 1-second blocks and stop at the
    first block where the condition held less than half the time. Robust to a detector that
    misses an item now and then, which would otherwise date every problem to the first miss."""
    samples = list(hist)
    start = t
    end = t
    i = len(samples) - 1
    while i >= 0:
        block = []
        while i >= 0 and samples[i][0] > end - block_s:
            block.append(samples[i][1])
            i -= 1
        if not block or sum(block) / len(block) < min_ratio:
            break
        start = min(ts for ts, _ in samples[i + 1:i + 1 + len(block)])
        end -= block_s
    return start


class TemporalVote:
    def __init__(self, cfg: RuleConfig):
        self.cfg = cfg
        self.samples: dict[tuple[int, str], deque] = {}
        self.last_fired: dict[tuple[int, str], float] = {}
        self.history: dict[tuple[int, str], deque] = {}       # longer record, for the start time

    def add(self, track: Track, label: str, value: bool, t: float, zone: str | None = None
            ) -> RuleHit | None:
        key = (track.id, label)
        q = self.samples.setdefault(key, deque())
        q.append((t, bool(value)))
        # keep the last sample at or before the window's start, so the window always spans its
        # full length: popping everything older than it left 0.9 s of samples for a 1 s window
        # at 9.99 fps (a 29.97 fps camera analysed every 3rd frame), and the rule never fired
        while len(q) > 1 and q[1][0] <= t - self.cfg.min_duration_s:
            q.popleft()
        hist = self.history.setdefault(key, deque())
        hist.append((t, bool(value)))
        while hist and hist[0][0] < t - HISTORY_S:
            hist.popleft()

        span = t - q[0][0]
        if span < self.cfg.min_duration_s * 0.95 or len(q) < 3:
            return None
        ratio = float(np.mean([v for _, v in q]))
        if ratio < self.cfg.vote_ratio or not value:
            return None
        last = self.last_fired.get(key)
        if last is not None and t - last < self.cfg.cooldown_s:
            return None
        self.last_fired[key] = t
        return RuleHit(rule="", label=label, track_id=track.id,
                       started_at=episode_start(self.history[key], t), fired_at=t,
                       confidence=round(ratio, 3), box=track.box.copy(), zone=zone)

    def forget(self, live_ids: set[int], t: float):
        """Drop state of tracks gone for longer than the cooldown."""
        for key in [k for k in self.samples if k[0] not in live_ids]:
            q = self.samples[key]
            if not q or t - q[-1][0] > max(self.cfg.cooldown_s, self.cfg.min_duration_s):
                self.samples.pop(key, None)
                self.history.pop(key, None)
                self.last_fired.pop(key, None)


class Rule:
    name = "rule"

    def __init__(self, cfg: RuleConfig):
        self.cfg = cfg
        self.vote = TemporalVote(cfg)

    def evaluate(self, tracks: list[Track], t: float, frame_size: tuple[int, int]) -> list[RuleHit]:
        hits = [h for h in self._evaluate(tracks, t, frame_size) if h is not None]
        for h in hits:
            h.rule = self.name
        self.vote.forget({tr.id for tr in tracks}, t)
        return hits

    def _evaluate(self, tracks, t, frame_size):
        raise NotImplementedError
