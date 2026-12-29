from __future__ import annotations

from .base import Rule


def head_occluded(track, others, share: float = 0.3) -> bool:
    """True when a nearer person (lower feet in the image) covers this person's head region."""
    x1, y1, x2, y2 = track.box
    hy2 = y1 + 0.3 * (y2 - y1)
    area = max((x2 - x1) * (hy2 - y1), 1.0)
    for o in others:
        if o is track or o.box[3] <= y2:               # only people in front can hide the head
            continue
        ix = max(0.0, min(x2, o.box[2]) - max(x1, o.box[0]))
        iy = max(0.0, min(hy2, o.box[3]) - max(y1, o.box[1]))
        if ix * iy / area > share:
            return True
    return False


class PPERule(Rule):
    """Raises 'no_<item>' when a worker is seen without a required item for long enough.

    People too small to judge, cut off by the top of the frame, lying down, or with their head
    hidden behind someone nearer the camera give no sample at all instead of a "missing"
    sample: not seeing a helmet is not the same as seeing a worker without one.
    """

    name = "ppe"

    def _evaluate(self, tracks, t, frame_size):
        required = self.cfg.params.get("required", ["helmet"])
        min_h = float(self.cfg.params.get("min_person_height_px", 60))
        edge = float(self.cfg.params.get("top_edge_margin_px", 4))
        max_aspect = float(self.cfg.params.get("max_aspect", 0.9))
        for tr in tracks:
            x1, y1, x2, y2 = tr.box
            # too small, head cut off, or not upright (lying, bending): PPE cannot be judged
            if (y2 - y1) < min_h or y1 <= edge or tr.aspect > max_aspect:
                continue
            if head_occluded(tr, tracks):                # cannot see the head: no sample
                continue
            for item in required:
                missing = not tr.ppe.get(item, False)
                yield self.vote.add(tr, f"no_{item}", missing, t)
