"""Unsafe lifting posture: bending far forward with straight legs (stoop lifting).

Lifting with a bent back and straight knees is the classic cause of lower-back injury; the
safe way is to bend the knees. The rule needs pose keypoints: torso angle over `back_deg`
while the visible knees are straighter than `straight_knee_deg`, held for `min_duration_s`.
No keypoints, or knees not visible, means no sample (not a "safe" sample).
"""
from __future__ import annotations

from ..pose import knee_angle, torso_angle
from .base import Rule
from .fall_rule import POSE_MAX_AGE_S


class PostureRule(Rule):
    name = "posture"

    def _evaluate(self, tracks, t, frame_size):
        p = self.cfg.params
        back = float(p.get("back_deg", 50.0))
        straight = float(p.get("straight_knee_deg", 150.0))
        thr = float(p.get("keypoint_threshold", 0.3))
        for tr in tracks:
            if tr.keypoints is None or t - tr.keypoints_t > POSE_MAX_AGE_S:
                continue
            ang = torso_angle(tr.keypoints, thr)
            knees = [k for k in (knee_angle(tr.keypoints, side, thr) for side in ("left", "right"))
                     if k is not None]
            if ang is None or not knees:
                continue
            if ang >= 75:          # that is lying, not bending: the fall rule's business
                continue
            unsafe = ang >= back and min(knees) >= straight
            yield self.vote.add(tr, "unsafe_bend", unsafe, t)
