"""Person-down detection.

With pose: someone is down when the torso is tilted (hip-to-shoulder line at least 60 degrees from
vertical) AND the hips are near the ground (no more than 0.3 of the body's length above the
lowest knee or ankle). The torso alone is not enough: a worker bending over, kneeling or
squatting to work at ground level tilts it just as much, but keeps the hips a thigh's length or
more above the knees and feet. On real construction footage the torso-only test raised false
falls on exactly those workers (see eval/real_footage). If the legs cannot be seen, the
person's box has to be at least as wide as it is tall instead.
Without fresh keypoints: the box shape is used (much wider than tall = lying).

Either way the event is only a "fall" if the same track was upright shortly before, so a
mechanic on a creeper board or someone sitting low all shift does not raise alarms.
"""
from __future__ import annotations

from ..pose import hip_height, torso_angle
from .base import Rule

POSE_MAX_AGE_S = 0.5


def posture_state(tr, t, p) -> tuple[bool, bool]:
    """(down, upright) for this track now, from pose if fresh, else from box shape."""
    if tr.keypoints is not None and t - tr.keypoints_t <= POSE_MAX_AGE_S:
        thr = float(p.get("keypoint_threshold", 0.3))
        ang = torso_angle(tr.keypoints, thr)
        if ang is not None:
            down = ang >= float(p.get("down_torso_deg", 60.0))
            if down and p.get("check_hips", True):
                hips = hip_height(tr.keypoints, thr)
                down = (hips <= float(p.get("down_hip_height", 0.3)) if hips is not None
                        else tr.aspect >= float(p.get("down_aspect_no_legs", 1.0)))
            return down, ang <= float(p.get("upright_torso_deg", 30.0))
    a = tr.aspect
    return a >= float(p.get("down_aspect", 1.2)), a <= float(p.get("upright_aspect", 0.8))


class FallRule(Rule):
    name = "fall"

    def _evaluate(self, tracks, t, frame_size):
        p = self.cfg.params
        within = float(p.get("upright_within_s", 5.0))
        for tr in tracks:
            down, upright = posture_state(tr, t, p)
            tr.shape_history.append((t, upright))
            if down:
                # look back past the current lying-down stretch for an upright moment
                down = any(ts >= t - within - self.cfg.min_duration_s and up
                           for ts, up in tr.shape_history)
            yield self.vote.add(tr, "fall", down, t)
