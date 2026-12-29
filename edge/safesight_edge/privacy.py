"""Privacy on the device: heads are pixelated before a frame is buffered, clipped or sent.

Nothing downstream (clips, snapshots, the cloud) ever sees an unblurred face. The head is
taken as the top part of every person box (detections, not only tracks), or both ends of a
wide box (someone lying down). Pose keypoints will tighten this in a later milestone.
Pixelation is used instead of a light blur because it cannot be undone by sharpening.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import PrivacyConfig


def head_box(box, frac: float, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    h = y2 - y1
    w = x2 - x1
    cx = (x1 + x2) / 2
    hw = max(0.35 * w, 0.55 * frac * h)              # head is narrower than the shoulders
    hx1, hx2 = cx - hw, cx + hw
    hy1, hy2 = y1 - 0.05 * h, y1 + frac * h
    return (int(max(0, hx1)), int(max(0, hy1)), int(min(frame_w, hx2)), int(min(frame_h, hy2)))


def pixelate(region: np.ndarray, block: int) -> np.ndarray:
    h, w = region.shape[:2]
    if h < 2 or w < 2:
        return region
    small = cv2.resize(region, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def blur_heads(image: np.ndarray, boxes: list, cfg: PrivacyConfig, head_boxes: list = ()) -> np.ndarray:
    """Return a copy of image with the head of every person box pixelated.

    Pass every person detection (low scores included) as well as the tracks, so someone who
    is not yet a confirmed track is still blurred: privacy must not wait for the tracker.
    `head_boxes` from pose keypoints are blurred in addition, never instead: the box-based
    region stays as a safety net in case a keypoint is wrong.
    """
    if not cfg.blur_heads or (len(boxes) == 0 and len(head_boxes) == 0):
        return image
    out = image.copy()
    H, W = out.shape[:2]
    for hx1, hy1, hx2, hy2 in head_boxes:          # from pose keypoints: tight and exact
        x1, y1, x2, y2 = int(max(0, hx1)), int(max(0, hy1)), int(min(W, hx2)), int(min(H, hy2))
        if x2 > x1 and y2 > y1:
            out[y1:y2, x1:x2] = pixelate(out[y1:y2, x1:x2], max(3, min(cfg.pixel_block, (x2 - x1) // 3)))
    for b in boxes:
        bx1, by1, bx2, by2 = (float(v) for v in b)
        if (bx2 - bx1) > 0.9 * (by2 - by1):
            # wide box: lying or bent over, the head can be at either end, so cover both
            end = 0.3 * (bx2 - bx1)
            regions = [(bx1, by1, bx1 + end, by2), (bx2 - end, by1, bx2, by2)]
        else:
            regions = [head_box(b, cfg.head_fraction, W, H)]
        for rx1, ry1, rx2, ry2 in regions:
            x1, y1 = int(max(0, rx1)), int(max(0, ry1))
            x2, y2 = int(min(W, rx2)), int(min(H, ry2))
            if x2 > x1 and y2 > y1:
                block = max(4, min(cfg.pixel_block, (x2 - x1) // 3))
                out[y1:y2, x1:x2] = pixelate(out[y1:y2, x1:x2], block)
    return out
