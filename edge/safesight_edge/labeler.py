"""Mark the real safety events in a video, to measure SafeSight on real footage.

Play a clip and press keys to mark when each event starts and ends. The result is an
expected_events.json in the same format `safesight-edge evaluate` reads, so the alarms of
any run can be scored against what a person actually saw.

Keys:  space pause/play   a / d  back / forward 1 s   A / D  10 s
       1-9  choose the label     s  start event       e  end event
       u    undo last            w  save              q  save and quit
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_LABELS = ["no_helmet", "no_vest", "fall", "unsafe_bend"]


@dataclass
class EventLabeler:
    labels: list
    events: list = field(default_factory=list)       # finished: {"label", "window_s"}
    open: dict = field(default_factory=dict)         # label -> start time
    current: int = 0

    def select(self, i: int):
        if 0 <= i < len(self.labels):
            self.current = i

    @property
    def label(self) -> str:
        return self.labels[self.current]

    def start(self, t: float):
        self.open[self.label] = round(t, 2)

    def end(self, t: float) -> bool:
        """Close the open event of the current label; False if none was open."""
        s = self.open.pop(self.label, None)
        if s is None:
            return False
        a, b = sorted((s, round(t, 2)))
        self.events.append({"label": self.label, "window_s": [a, b]})
        return True

    def undo(self):
        if self.open:
            self.open.popitem()
        elif self.events:
            self.events.pop()

    def save(self, path: str | Path, video: str = ""):
        evs = sorted(self.events, key=lambda e: e["window_s"][0])
        Path(path).write_text(json.dumps([{**e, "video": video} for e in evs], indent=2), encoding="utf-8")


def run_ui(video: str, out: str, labels: list[str]):
    import cv2
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise IOError(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    lab = EventLabeler(labels)
    if Path(out).exists():
        saved = json.loads(Path(out).read_text())
        lab.events = [{"label": e["label"], "window_s": e["window_s"]} for e in saved]
    paused, idx, frame = False, 0, None
    win = "SafeSight labeller"
    while True:
        if not paused or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                paused, idx = True, max(0, n - 1)
                continue
            idx += 1
        t = idx / fps
        view = frame.copy()
        lines = [f"t={t:7.2f}s  label [{lab.current + 1}] {lab.label}  {'PAUSED' if paused else ''}",
                 "  ".join(f"{i + 1}:{lb}" for i, lb in enumerate(labels)),
                 f"open: {lab.open}   saved events: {len(lab.events)}"]
        for i, s in enumerate(lines):
            cv2.putText(view, s, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(view, s, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(win, view)
        k = cv2.waitKey(int(1000 / fps) if not paused else 30) & 0xFF
        if k == ord(" "):
            paused = not paused
        elif k in (ord("a"), ord("d"), ord("A"), ord("D")):
            step = {ord("a"): -1, ord("d"): 1, ord("A"): -10, ord("D"): 10}[k]
            idx = int(min(max(0, idx + step * fps), n - 1))
            frame = None
        elif ord("1") <= k <= ord("9"):
            lab.select(k - ord("1"))
        elif k == ord("s"):
            lab.start(t)
        elif k == ord("e"):
            lab.end(t)
        elif k == ord("u"):
            lab.undo()
        elif k == ord("w"):
            lab.save(out, video)
        elif k in (ord("q"), 27):
            lab.save(out, video)
            break
    cap.release()
    cv2.destroyAllWindows()
    return lab.events
