"""Frame sources: video files, webcams and RTSP/HTTP streams, with reconnect for streams."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Frame:
    index: int          # index in the source
    t: float            # stream time in seconds (file: index / fps, live: wall clock since start)
    image: np.ndarray


class VideoSource:
    """Yields frames. Files end; live streams reconnect with backoff until stopped."""

    def __init__(self, source: str, realtime: bool = False, process_fps: Optional[float] = None,
                 max_retries: int = 10):
        self.source = source
        self.is_live = source.isdigit() or "://" in source
        self.realtime = realtime
        self.process_fps = process_fps
        self.max_retries = max_retries
        self.fps = 0.0
        self.size = (0, 0)
        self._stop = False

    def stop(self):
        self._stop = True

    def _open(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(int(self.source) if self.source.isdigit() else self.source)
        if not cap.isOpened():
            raise IOError(f"cannot open video source: {self.source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 240 else 25.0
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        return cap

    def frames(self) -> Iterator[Frame]:
        retries, index, t0 = 0, 0, time.monotonic()
        step = 1
        cap = self._open()
        if self.process_fps and self.process_fps < self.fps:
            step = max(1, round(self.fps / self.process_fps))
        while not self._stop:
            ok, img = cap.read()
            if not ok:
                cap.release()
                if not self.is_live:
                    return
                retries += 1
                if retries > self.max_retries:
                    raise IOError(f"stream lost and did not come back: {self.source}")
                wait = min(30.0, 0.5 * 2 ** retries)
                log.warning("stream %s dropped, reconnect %d/%d in %.1fs",
                            self.source, retries, self.max_retries, wait)
                time.sleep(wait)
                try:
                    cap = self._open()
                except IOError:
                    continue
                continue
            retries = 0
            if index % step == 0:
                t = (time.monotonic() - t0) if self.is_live else index / self.fps
                if self.realtime and not self.is_live:
                    lag = t - (time.monotonic() - t0)
                    if lag > 0:
                        time.sleep(lag)
                yield Frame(index=index, t=t, image=img)
            index += 1
        cap.release()
