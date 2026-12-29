"""Top-down pose with RTMPose (Apache-2.0) through ONNX Runtime.

Each tracked person's box is cropped (with 25% padding, to the model's 3:4 shape), all crops
go through the model in one batch, and the 17 COCO keypoints come back in image pixels with a
confidence each. RTMPose predicts x and y as separate 1-D distributions (SimCC); the peak of
each is the location, the peak height is the confidence.

Keypoints feed three things: the fall rule (torso angle), the posture rule (bending with
straight legs) and head blurring (a box around nose, eyes and ears).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

KEYPOINTS = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
             "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
             "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
K = {n: i for i, n in enumerate(KEYPOINTS)}
HEAD = [K["nose"], K["left_eye"], K["right_eye"], K["left_ear"], K["right_ear"]]
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
            (12, 14), (14, 16), (0, 5), (0, 6)]

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def crop_params(box, in_w: int, in_h: int, padding: float = 1.25):
    """Centre and size (in image pixels) of the crop for one person box, at the model's aspect."""
    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = (x2 - x1) * padding, (y2 - y1) * padding
    aspect = in_w / in_h
    if w > h * aspect:
        h = w / aspect
    else:
        w = h * aspect
    return cx, cy, w, h


def crop(image: np.ndarray, params, in_w: int, in_h: int) -> np.ndarray:
    cx, cy, w, h = params
    src = np.float32([[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx - w / 2, cy + h / 2]])
    dst = np.float32([[0, 0], [in_w, 0], [0, in_h]])
    m = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(image, m, (in_w, in_h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, split: float = 2.0) -> np.ndarray:
    """(N, 17, Wx), (N, 17, Wy) -> (N, 17, 3): x, y in model input pixels, score."""
    x = simcc_x.argmax(-1) / split
    y = simcc_y.argmax(-1) / split
    score = np.minimum(simcc_x.max(-1), simcc_y.max(-1))
    return np.stack([x, y, score], -1).astype(np.float32)


class RTMPose:
    def __init__(self, model_path: str, threads: int = 0, device: str = "auto", fp16: bool = False):
        from .runtime import make_session
        if not Path(model_path).exists():
            raise ValueError(f"pose model not found: {model_path} (run scripts/download_models.py)")
        self.session = make_session(model_path, device, fp16, threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.in_h, self.in_w = int(inp.shape[2]), int(inp.shape[3])
        self.version = f"rtmpose:{Path(model_path).parent.name or Path(model_path).name}"

    def estimate(self, image: np.ndarray, boxes: list) -> np.ndarray:
        """Keypoints (N, 17, 3) in image pixels for N person boxes."""
        if not boxes:
            return np.zeros((0, 17, 3), np.float32)
        params = [crop_params(b, self.in_w, self.in_h) for b in boxes]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        batch = np.stack([(crop(rgb, p, self.in_w, self.in_h).astype(np.float32) - MEAN) / STD
                          for p in params]).transpose(0, 3, 1, 2)
        sx, sy = self.session.run(None, {self.input_name: np.ascontiguousarray(batch)})
        kp = decode_simcc(sx, sy)
        for i, (cx, cy, w, h) in enumerate(params):      # back to image pixels
            kp[i, :, 0] = cx - w / 2 + kp[i, :, 0] * w / self.in_w
            kp[i, :, 1] = cy - h / 2 + kp[i, :, 1] * h / self.in_h
        return kp


# ---------------------------------------------------------------- geometry used by the rules
def _mid(kp, a: int, b: int, thr: float) -> Optional[np.ndarray]:
    pa, pb = kp[a], kp[b]
    ok = [p[:2] for p in (pa, pb) if p[2] >= thr]
    return np.mean(ok, axis=0) if ok else None


def torso_angle(kp: np.ndarray, thr: float = 0.3) -> Optional[float]:
    """Degrees between the hip->shoulder line and straight up: 0 upright, 90 lying flat."""
    s = _mid(kp, K["left_shoulder"], K["right_shoulder"], thr)
    h = _mid(kp, K["left_hip"], K["right_hip"], thr)
    if s is None or h is None:
        return None
    dx, dy = s[0] - h[0], s[1] - h[1]
    if math.hypot(dx, dy) < 4:
        return None
    return math.degrees(math.atan2(abs(dx), -dy))      # image y grows downwards


def hip_height(kp: np.ndarray, thr: float = 0.3) -> Optional[float]:
    """How far the hips are above the lowest visible knee or ankle, as a share of body length.

    About 0 when lying on the ground. Bent over, kneeling or squatting, the hips stay a thigh's
    length or more above the knees and feet (0.35 or more), even though the torso is as tilted as
    in a fall. None when the shoulders, the hips or every knee and ankle are not visible.
    """
    s = _mid(kp, K["left_shoulder"], K["right_shoulder"], thr)
    h = _mid(kp, K["left_hip"], K["right_hip"], thr)
    if s is None or h is None:
        return None
    legs = [kp[K[n]] for n in ("left_knee", "right_knee", "left_ankle", "right_ankle") if kp[K[n], 2] >= thr]
    if not legs:
        return None
    low = max(legs, key=lambda p: p[1])                      # lowest point in the image
    length = math.hypot(s[0] - h[0], s[1] - h[1]) + math.hypot(low[0] - h[0], low[1] - h[1])
    if length < 8:
        return None
    return max(0.0, float(low[1] - h[1])) / length


def knee_angle(kp: np.ndarray, side: str, thr: float = 0.3) -> Optional[float]:
    """Hip-knee-ankle angle in degrees: 180 is a straight leg."""
    hip, knee, ankle = (kp[K[f"{side}_{j}"]] for j in ("hip", "knee", "ankle"))
    if min(hip[2], knee[2], ankle[2]) < thr:
        return None
    a, b = hip[:2] - knee[:2], ankle[:2] - knee[:2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 2 or nb < 2:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1, 1))))


def head_box_from_keypoints(kp: np.ndarray, thr: float = 0.3) -> Optional[tuple]:
    """A generous box around the visible face points, or None if fewer than two are visible."""
    pts = kp[HEAD]
    pts = pts[pts[:, 2] >= thr][:, :2]
    if len(pts) < 2:
        return None
    sh = [kp[i] for i in (K["left_shoulder"], K["right_shoulder"]) if kp[i, 2] >= thr]
    span = np.ptp(pts, axis=0).max()
    if len(sh) == 2:
        span = max(span, 0.6 * float(np.linalg.norm(sh[0][:2] - sh[1][:2])))
    cx, cy = pts.mean(axis=0)
    half = max(span, 6.0) * 0.9
    return (cx - half, cy - half * 1.2, cx + half, cy + half)


def draw_pose(img: np.ndarray, kp: np.ndarray, thr: float = 0.3, color=(255, 200, 0)) -> None:
    for a, b in SKELETON:
        if kp[a, 2] >= thr and kp[b, 2] >= thr:
            cv2.line(img, tuple(int(v) for v in kp[a, :2]), tuple(int(v) for v in kp[b, :2]),
                     color, 2, cv2.LINE_AA)
    for x, y, s in kp:
        if s >= thr:
            cv2.circle(img, (int(x), int(y)), 3, (0, 255, 255), -1, cv2.LINE_AA)
