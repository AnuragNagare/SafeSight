"""Overlay drawing for snapshots and the optional preview window."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = {"ok": (80, 200, 80), "warn": (0, 140, 255), "alert": (40, 40, 230),
          "zone": (0, 165, 255), "text": (255, 255, 255)}


def draw_zones(img: np.ndarray, zones) -> None:
    h, w = img.shape[:2]
    for z in zones:
        pts = (np.asarray(z.polygon) * [w, h]).astype(np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], COLORS["zone"])
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, dst=img)
        cv2.polylines(img, [pts], True, COLORS["zone"], 2, cv2.LINE_AA)
        cv2.putText(img, z.name, tuple(pts[0] + [6, 20]), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    COLORS["zone"], 1, cv2.LINE_AA)


def draw_tracks(img: np.ndarray, tracks, alert_ids: set[int] = frozenset()) -> None:
    for t in tracks:
        x1, y1, x2, y2 = t.box.astype(int)
        # red: an alert is firing; orange: PPE seen missing right now; green: compliant
        if t.id in alert_ids:
            color = COLORS["alert"]
        elif any(v is False for v in t.ppe.values()):
            color = COLORS["warn"]
        else:
            color = COLORS["ok"]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        tags = [f"#{t.id}"] + [("+" if v else "-") + k for k, v in sorted(t.ppe.items())]
        label = " ".join(tags)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    COLORS["text"], 1, cv2.LINE_AA)


def draw_banner(img: np.ndarray, text: str) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], 28), (30, 30, 30), -1)
    cv2.putText(img, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS["text"], 1, cv2.LINE_AA)
