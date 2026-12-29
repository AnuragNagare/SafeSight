"""A synthetic warehouse clip with known ground truth.

Four workers, each scripted to test one thing:
  W1  always compliant                       -> must raise nothing (false-alarm check)
  W2  takes the helmet off from 5 s to 14 s  -> one no_helmet event
  W3  walks into the forklift lane, 8.7-13.4 s -> one zone_intrusion event
  W4  falls at 16 s and stays down             -> one fall event

Writes the video, the per-frame detections a perfect model would give (truth.jsonl) and the
expected events (expected_events.json). The scripted detector adds model-like noise on top,
so the demo measures how the rules behave with an imperfect detector.
This is a development harness, not evidence of real-world accuracy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

W, H, FPS, DURATION = 960, 540, 15, 24.0
ZONE_NAME = "Forklift lane"
ZONE = [[0.62, 0.55], [0.95, 0.55], [0.95, 0.95], [0.62, 0.95]]


@dataclass
class Worker:
    name: str
    path: list                      # [(t, x_foot, y_foot), ...]
    shirt: tuple
    helmet_off: list = field(default_factory=list)   # [(t0, t1)]
    fall_at: float | None = None

    def pos(self, t):
        ts = [p[0] for p in self.path]
        return (float(np.interp(t, ts, [p[1] for p in self.path])),
                float(np.interp(t, ts, [p[2] for p in self.path])))

    def has_helmet(self, t):
        return not any(a <= t < b for a, b in self.helmet_off)

    def fall_angle(self, t):
        """0 = upright, 90 = flat on the floor; the fall takes 0.7 s."""
        if self.fall_at is None or t < self.fall_at:
            return 0.0
        return float(min(90.0, 90.0 * (t - self.fall_at) / 0.7))


WORKERS = [
    Worker("W1", [(0, 80, 330), (12, 560, 330), (24, 80, 330)], (160, 110, 60)),
    Worker("W2", [(0, 150, 400), (6, 420, 380), (12, 200, 400), (18, 450, 390), (24, 150, 400)],
           (70, 70, 150), helmet_off=[(5.0, 14.0)]),
    Worker("W3", [(0, 250, 470), (8.5, 560, 470), (9, 650, 470), (13, 800, 480), (13.5, 560, 480),
                  (24, 300, 480)], (60, 130, 60)),
    Worker("W4", [(0, 880, 240), (16, 620, 250), (24, 620, 250)], (120, 60, 120), fall_at=16.0),
]

EXPECTED = [
    {"label": "no_helmet", "worker": "W2", "window_s": [5.0, 14.0]},
    {"label": f"zone_intrusion:{ZONE_NAME}", "worker": "W3", "window_s": [8.7, 13.4]},
    {"label": "fall", "worker": "W4", "window_s": [16.0, 24.0]},
]


def background() -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):                                       # concrete floor, lighter near camera
        v = int(95 + 70 * y / H)
        img[y] = (v - 5, v, v + 3)
    cv2.rectangle(img, (0, 0), (W, 150), (70, 75, 80), -1)  # back wall
    for x in range(40, W, 180):                              # racks
        cv2.rectangle(img, (x, 40), (x + 120, 175), (40, 90, 150), -1)
        for y in (75, 110, 145):
            cv2.line(img, (x, y), (x + 120, y), (30, 60, 110), 3)
    zone = (np.array(ZONE) * [W, H]).astype(np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [zone], (40, 180, 230))
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, dst=img)
    for i in range(0, 4):                                    # hazard tape border
        p, q = zone[i], zone[(i + 1) % 4]
        cv2.line(img, tuple(p), tuple(q), (20, 200, 240), 6)
    return img


def draw_worker(img, wk: Worker, t: float) -> list[dict]:
    fx, fy = wk.pos(t)
    h = 0.42 * fy
    r = 0.09 * h
    objs = []
    skin = (120, 160, 205)
    ang = wk.fall_angle(t)
    if ang > 0:
        # body pivots about the feet and falls towards -x (to the left)
        a = np.radians(ang)
        ux, uy = -np.sin(a), -np.cos(a)                  # unit vector feet -> head
        hip = (fx + ux * 0.5 * h, fy + uy * 0.5 * h)
        neck = (fx + ux * (h - 2 * r), fy + uy * (h - 2 * r))
        hcf = (fx + ux * (h - r), fy + uy * (h - r))
        hc = (int(hcf[0]), int(hcf[1]))
        thick = max(3, int(0.28 * h))
        cv2.line(img, (int(fx), int(fy)), (int(hip[0]), int(hip[1])), (50, 50, 60),
                 max(2, int(0.12 * h)), cv2.LINE_AA)
        cv2.line(img, (int(hip[0]), int(hip[1])), (int(neck[0]), int(neck[1])), (0, 120, 255),
                 thick, cv2.LINE_AA)
        cv2.circle(img, hc, int(r), skin, -1, cv2.LINE_AA)
        cv2.circle(img, hc, int(r * 1.1), (0, 220, 255), max(2, int(0.5 * r)), cv2.LINE_AA)
        pts = np.array([[fx, fy], hip, neck, [hcf[0] - r, hcf[1] - r], [hcf[0] + r, hcf[1] + r]])
        x1, y1 = pts.min(0) - [0.08 * h, 0.08 * h]
        x2, y2 = pts.max(0) + [0.08 * h, 0]
        y2 = max(y2, fy)
        vest = (min(hip[0], neck[0]) - 0.1 * h, min(hip[1], neck[1]) - 0.1 * h,
                max(hip[0], neck[0]) + 0.1 * h, max(hip[1], neck[1]) + 0.1 * h)
        helmet = (hcf[0] - 1.2 * r, hcf[1] - 1.2 * r, hcf[0] + 1.2 * r, hcf[1] + 1.2 * r)
    else:
        x1, y1, x2, y2 = fx - 0.2 * h, fy - h, fx + 0.2 * h, fy
        step = np.sin(t * 6 + fx * 0.05) * 0.06 * h          # walking legs
        cv2.line(img, (int(fx - 0.05 * h), int(fy - 0.45 * h)), (int(fx - 0.05 * h + step), int(fy)),
                 (50, 50, 60), max(2, int(0.07 * h)), cv2.LINE_AA)
        cv2.line(img, (int(fx + 0.05 * h), int(fy - 0.45 * h)), (int(fx + 0.05 * h - step), int(fy)),
                 (50, 50, 60), max(2, int(0.07 * h)), cv2.LINE_AA)
        torso = (fx - 0.16 * h, fy - h + 2.1 * r, fx + 0.16 * h, fy - 0.43 * h)
        cv2.rectangle(img, (int(torso[0]), int(torso[1])), (int(torso[2]), int(torso[3])), wk.shirt, -1)
        for s in (-1, 1):                                    # arms
            cv2.line(img, (int(fx + s * 0.16 * h), int(torso[1] + 4)),
                     (int(fx + s * 0.2 * h), int(fy - 0.5 * h)), wk.shirt, max(2, int(0.05 * h)),
                     cv2.LINE_AA)
        hc = (int(fx), int(fy - h + r))
        cv2.circle(img, hc, int(r), skin, -1, cv2.LINE_AA)
        vest = (torso[0], torso[1] + 0.1 * r, torso[2], fy - 0.5 * h)
        cv2.rectangle(img, (int(vest[0]), int(vest[1])), (int(vest[2]), int(vest[3])), (0, 120, 255), -1)
        sy = int((vest[1] + vest[3]) / 2)
        cv2.line(img, (int(vest[0]), sy), (int(vest[2]), sy), (220, 220, 220), max(1, int(0.02 * h)))
        helmet = (fx - 1.15 * r, fy - h - 0.35 * r, fx + 1.15 * r, fy - h + 0.9 * r)
        if wk.has_helmet(t):
            cv2.ellipse(img, (hc[0], hc[1] - int(0.1 * r)), (int(1.15 * r), int(1.05 * r)), 0, 180, 360,
                        (0, 220, 255), -1, cv2.LINE_AA)
            cv2.line(img, (int(helmet[0]), hc[1]), (int(helmet[2]), hc[1]), (0, 200, 240), 2)

    objs.append({"label": "person", "box": [x1, y1, x2, y2], "score": 0.92, "worker": wk.name})
    objs.append({"label": "vest", "box": list(vest), "score": 0.85, "worker": wk.name})
    if wk.has_helmet(t):
        objs.append({"label": "helmet", "box": list(helmet), "score": 0.85, "worker": wk.name})
    else:
        objs.append({"label": "head", "box": [fx - r, fy - h, fx + r, fy - h + 2 * r], "score": 0.7,
                     "worker": wk.name})
    return [{**o, "box": [round(float(v), 1) for v in o["box"]]} for o in objs]


def generate(out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bg = background()
    video = out / "synthetic_warehouse.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    n = int(DURATION * FPS)
    with open(out / "truth.jsonl", "w", encoding="utf-8") as f:
        for i in range(n):
            t = i / FPS
            img = bg.copy()
            objs = []
            # draw far workers first so near ones occlude them
            for wk in sorted(WORKERS, key=lambda w: w.pos(t)[1]):
                objs += draw_worker(img, wk, t)
            writer.write(img)
            f.write(json.dumps({"frame": i, "t": round(t, 4), "objects": objs}) + "\n")
    writer.release()
    (out / "expected_events.json").write_text(json.dumps(EXPECTED, indent=2), encoding="utf-8")
    return {"video": str(video), "truth": str(out / "truth.jsonl"),
            "expected": str(out / "expected_events.json"), "frames": n, "fps": FPS}
