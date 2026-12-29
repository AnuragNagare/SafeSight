from __future__ import annotations

import cv2
import numpy as np

from .base import Rule


class ZoneRule(Rule):
    """Raises 'zone_intrusion' when a person's feet stay inside a restricted polygon."""

    name = "zone"

    def __init__(self, cfg, zones):
        super().__init__(cfg)
        self.zones = [z for z in zones if z.kind == "restricted"]
        self._px_cache: dict = {}

    def _polygons(self, frame_size):
        if frame_size not in self._px_cache:
            w, h = frame_size
            self._px_cache[frame_size] = [
                (z.name, (np.asarray(z.polygon, np.float32) * [w, h]).astype(np.float32))
                for z in self.zones]
        return self._px_cache[frame_size]

    def _evaluate(self, tracks, t, frame_size):
        polys = self._polygons(frame_size)
        for tr in tracks:
            fx, fy = tr.foot_point
            for name, poly in polys:
                inside = cv2.pointPolygonTest(poly, (fx, fy), False) >= 0
                yield self.vote.add(tr, f"zone_intrusion:{name}", inside, t, zone=name)
