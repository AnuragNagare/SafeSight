"""Step 3: labelling sheets. One tile per tracked worker: two crops from the original video
(the frame where the worker is largest, and the middle of the track), with no model output on
them, so the labels are made blind. Writes tracks/<clip>.json and sheets/<clip>_<n>.jpg.

A track is labelled only if it was followed for at least 1 second; shorter tracks cannot raise
any alert by design (every rule needs at least 1 s, PPE 3 s).
"""
# ruff: noqa: I001  (common must be imported first: it puts the edge package on the path)
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from common import ROOT, clips
from replay import replay

HERE = Path(__file__).parent
MIN_S = 1.0


def crops_for(video: str, wanted: dict[int, list]) -> dict:
    """wanted: frame index -> [(key, box)]; returns key -> crop."""
    cap = cv2.VideoCapture(video)
    out, idx = {}, 0
    last = max(wanted) if wanted else -1
    while idx <= last:
        ok, img = cap.read()
        if not ok:
            break
        for key, box in wanted.get(idx, []):
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            x1, x2 = int(max(0, x1 - 0.2 * w)), int(min(img.shape[1], x2 + 0.2 * w))
            y1, y2 = int(max(0, y1 - 0.12 * h)), int(min(img.shape[0], y2 + 0.05 * h))
            out[key] = img[y1:y2, x1:x2].copy()
        idx += 1
    cap.release()
    return out


def tile(c1, c2, text, size=230):
    def fit(c):
        if c is None or c.size == 0:
            return np.zeros((size, size // 2, 3), np.uint8)
        s = size / c.shape[0]
        return cv2.resize(c, (max(1, int(c.shape[1] * s)), size), interpolation=cv2.INTER_CUBIC)
    a, b = fit(c1), fit(c2)
    t = np.hstack([a, np.full((size, 4, 3), 40, np.uint8), b])
    t = cv2.copyMakeBorder(t, 30, 4, 4, 4, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(t, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2, cv2.LINE_AA)
    return t


def sheets(tiles, name, per_row=4, rows=3):
    (HERE / "sheets").mkdir(exist_ok=True)
    n = 0
    for start in range(0, len(tiles), per_row * rows):
        chunk = tiles[start:start + per_row * rows]
        lines = []
        for r in range(0, len(chunk), per_row):
            row = chunk[r:r + per_row]
            h = max(t.shape[0] for t in row)
            row = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in row]
            lines.append(np.hstack(row))
        w = max(line.shape[1] for line in lines)
        lines = [cv2.copyMakeBorder(line, 0, 0, 0, w - line.shape[1], cv2.BORDER_CONSTANT) for line in lines]
        cv2.imwrite(str(HERE / "sheets" / f"{name}_{n}.jpg"), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 85])
        n += 1
    return n


def main(only):
    (HERE / "tracks").mkdir(exist_ok=True)
    for clip in clips():
        if only and clip["id"] not in only:
            continue
        if not (HERE / "cache" / f"{clip['id']}.json").exists():
            continue
        r = replay(clip, log_tracks=True)
        per = {}
        for row in r["tracks"]:
            per.setdefault(row["id"], []).append(row)
        keep = {tid: rows for tid, rows in per.items() if rows[-1]["t"] - rows[0]["t"] >= MIN_S}
        summary = {tid: {"t0": rows[0]["t"], "t1": rows[-1]["t"], "frames": len(rows),
                         "max_h": max(x["box"][3] - x["box"][1] for x in rows)} for tid, rows in keep.items()}
        (HERE / "tracks" / f"{clip['id']}.json").write_text(json.dumps({"tracks": summary, "events": r["events"]}))
        wanted = {}
        for tid, rows in keep.items():
            big = max(rows, key=lambda x: x["box"][3] - x["box"][1])
            mid = rows[len(rows) // 2]
            wanted.setdefault(big["i"], []).append(((tid, 0), big["box"]))
            wanted.setdefault(mid["i"], []).append(((tid, 1), mid["box"]))
        crops = crops_for(str(ROOT / clip["file"]), wanted)
        tiles = []
        for tid in sorted(keep):
            s = summary[tid]
            tiles.append(tile(crops.get((tid, 0)), crops.get((tid, 1)),
                              f"{clip['id']} #{tid}  {s['t1'] - s['t0']:.0f}s  h{s['max_h']:.0f}"))
        n = sheets(tiles, clip["id"]) if tiles else 0
        print(f"{clip['id']}: {len(per)} tracks, {len(keep)} labelled (>= {MIN_S:g} s), {n} sheets", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
