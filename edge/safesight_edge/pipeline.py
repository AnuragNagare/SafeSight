"""One camera, end to end: frames -> detections -> tracks -> PPE -> pose -> privacy -> rules -> events.

Order inside a frame matters:
1. heads are blurred before anything is buffered, so no clip or snapshot holds a face;
2. the frame enters the pre-roll buffer, then running clips are fed;
3. rules run last, and a new clip starts from the buffer (which already holds this frame).

`CameraPipeline.process()` handles one frame, so a site runner can drive many cameras from
one process with shared models; `run()` is the single-camera loop around it.
"""
from __future__ import annotations

import json
import logging
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import cv2

from .clips import ClipRecorder, PreRollBuffer, downscale
from .config import CameraConfig, RuleConfig
from .detectors import Detector, build_detector
from .draw import draw_banner, draw_tracks, draw_zones
from .events import Event, Outbox, make_event, utc_now
from .ppe import assign_ppe
from .privacy import blur_heads
from .rules import build_rules
from .source import Frame, VideoSource
from .tracker import Tracker
from .types import PERSON

log = logging.getLogger(__name__)


class StageTimer:
    def __init__(self):
        self.total = defaultdict(float)
        self.count = defaultdict(int)

    def add(self, name: str, seconds: float):
        self.total[name] += seconds
        self.count[name] += 1

    def summary_ms(self) -> dict:
        return {k: round(1000 * self.total[k] / max(self.count[k], 1), 2) for k in self.total}


def build_pose(cam: CameraConfig):
    if not cam.pose.enabled:
        return None
    from .pose import RTMPose
    if not cam.pose.model_path:
        raise ValueError("pose.enabled needs pose.model_path")
    return RTMPose(cam.pose.model_path, device=cam.pose.device, fp16=cam.pose.fp16)


class CameraPipeline:
    def __init__(self, cam: CameraConfig, detector: Optional[Detector] = None, pose=None):
        self.cam = cam
        self.detector = detector or build_detector(cam.detector)
        self.pose = pose if pose is not None else build_pose(cam)
        self.rules = build_rules(cam)
        self.outbox = Outbox(cam.out_dir, cam.id)
        self.timer = StageTimer()
        self.events: list[Event] = []
        self._recording: list[tuple[Event, ClipRecorder]] = []
        self.tracker: Optional[Tracker] = None
        self.buffer = PreRollBuffer(cam.clips.pre_s)
        self.fps = 0.0
        self.frames = 0
        self.t_last = 0.0
        self.clock_start = utc_now()
        self.last_annotated = None
        self.last_safe = None                      # newest blurred frame without overlays (previews)
        self.base_zones = list(cam.zones)          # local config: remote settings apply on top of it
        self.base_rules = {k: RuleConfig(**{**vars(v), "params": dict(v.params)}) for k, v in cam.rules.items()}
        self.config_version = 0

    # ------------------------------------------------------------------ lifecycle
    def start(self, fps: float):
        self.fps = fps
        self.tracker = Tracker(self.cam.tracker, fps)
        self.clock_start = utc_now()

    def finish(self) -> dict:
        for ev, rec in self._recording:
            rec.close()
            self._finish(ev)
        self._recording = []
        return self.summary()

    # ------------------------------------------------------------------ helpers
    def _finish(self, ev: Event):
        ev.status = "ready"
        self.outbox.write(ev)

    def apply_remote_config(self, cfg: dict) -> None:
        """Apply settings edited in the dashboard: zones replace the local ones, rule settings
        override the local values. Rule state (running votes) restarts; open clips finish."""
        from .config import Zone
        version = int(cfg.get("version", 0))
        if version <= self.config_version:
            return
        zones = cfg.get("zones")
        self.cam.zones = [Zone(name=z["name"], polygon=z["polygon"], kind=z.get("kind", "restricted"))
                          for z in zones] if zones is not None else list(self.base_zones)
        rules = {k: RuleConfig(**{**vars(v), "params": dict(v.params)}) for k, v in self.base_rules.items()}
        for name, over in (cfg.get("rules") or {}).items():
            if name not in rules:
                continue
            r = rules[name]
            for k, v in over.items():
                if k == "params":
                    r.params.update(v)
                elif k in ("enabled", "min_duration_s", "vote_ratio", "cooldown_s"):
                    setattr(r, k, v)
        self.cam.rules = rules
        self.rules = build_rules(self.cam)
        self.config_version = version
        log.info("%s: applied dashboard settings v%d (%d zones)", self.cam.id, version, len(self.cam.zones))

    def _start_event(self, hit, frame_size, annotated, t):
        ev = make_event(hit, self.cam.id, self.cam.name, frame_size,
                        getattr(self.detector, "version", "unknown"), self.clock_start)
        folder = self.outbox.folder(ev)
        snap = folder / f"{ev.id}.jpg"
        cv2.imwrite(str(snap), downscale(annotated, self.cam.clips.max_width),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        ev.snapshot = snap.name
        if self.last_safe is not None:                # blurred, no boxes drawn: for review export
            frame = folder / f"{ev.id}.frame.jpg"
            cv2.imwrite(str(frame), self.last_safe, [cv2.IMWRITE_JPEG_QUALITY, 90])
            ev.frame = frame.name
        clip = folder / f"{ev.id}.mp4"
        ev.clip = clip.name
        rec = ClipRecorder(clip, self.buffer.snapshot(), end_t=t + self.cam.clips.post_s, fps=self.fps)
        self.outbox.write(ev)                       # status "recording": visible early
        self._recording.append((ev, rec))
        self.events.append(ev)
        log.info("EVENT %s %s %s track=%d conf=%.2f at %.1fs", self.cam.id, ev.severity.upper(),
                 ev.label, ev.track_id, ev.confidence, ev.fired_at_s)

    def _run_pose(self, image, tracks, t):
        pc = self.cam.pose
        if self.pose is None or self.frames % max(1, pc.every_n_frames) != 0:
            return
        cands = [tr for tr in tracks if tr.box[3] - tr.box[1] >= pc.min_box_height]
        cands.sort(key=lambda tr: -(tr.box[3] - tr.box[1]))
        cands = cands[:pc.max_people]
        if not cands:
            return
        kps = self.pose.estimate(image, [tr.box for tr in cands])
        for tr, kp in zip(cands, kps):
            tr.keypoints, tr.keypoints_t = kp, t

    # ------------------------------------------------------------------ one frame
    def process(self, fr: Frame, dets: Optional[list] = None) -> list:
        """Analyse one frame. Returns the events started on this frame.
        `dets`: detections already computed for this frame (the site runner batches cameras)."""
        if self.tracker is None:
            raise RuntimeError("call start(fps) first")
        img = fr.image
        h, w = img.shape[:2]

        t0 = time.perf_counter()
        batched = dets is not None                  # detection time is then recorded by the caller
        if dets is None:
            dets = self.detector.detect(img, fr.index)
        t1 = time.perf_counter()
        persons = [d for d in dets if d.label == PERSON]
        others = [d for d in dets if d.label != PERSON]
        tracks = self.tracker.update(persons)
        if self.cam.rules["ppe"].enabled:          # no PPE tags when no PPE rule is running
            assign_ppe(tracks, others, self.cam.ppe)
        t2 = time.perf_counter()
        self._run_pose(img, tracks, fr.t)
        t3 = time.perf_counter()

        boxes = [d.box for d in persons] + [tr.box for tr in self.tracker.tracks
                                            if tr.frames_since_update == 0]
        head_boxes = []
        if self.pose is not None:
            from .pose import head_box_from_keypoints
            for tr in tracks:
                if tr.keypoints is not None and fr.t - tr.keypoints_t <= 0.5:
                    hb = head_box_from_keypoints(tr.keypoints, self.cam.pose.keypoint_threshold)
                    if hb:
                        head_boxes.append(hb)
        safe = blur_heads(img, boxes, self.cam.privacy, head_boxes)
        self.last_safe = downscale(safe, self.cam.clips.max_width)
        t4 = time.perf_counter()

        hits = []
        for rule in self.rules:
            hits += rule.evaluate(tracks, fr.t, (w, h))
        t5 = time.perf_counter()

        annotated = safe.copy()
        draw_zones(annotated, self.cam.zones)
        if self.pose is not None:
            from .pose import draw_pose
            for tr in tracks:
                if tr.keypoints is not None and fr.t - tr.keypoints_t <= 0.5:
                    draw_pose(annotated, tr.keypoints, self.cam.pose.keypoint_threshold)
        draw_tracks(annotated, tracks, {hh.track_id for hh in hits} |
                    {ev.track_id for ev, _ in self._recording})
        draw_banner(annotated, f"{self.cam.name}  t={fr.t:6.1f}s  people={len(tracks)}  "
                               f"events={len(self.events) + len(hits)}")
        small = downscale(annotated, self.cam.clips.max_width)
        self.buffer.push(fr.t, small)
        still = []
        for ev, rec in self._recording:
            if rec.feed(fr.t, small):
                self._finish(ev)
            else:
                still.append((ev, rec))
        self._recording = still
        n_before = len(self.events)
        for hit in hits:
            self._start_event(hit, (w, h), annotated, fr.t)
        t6 = time.perf_counter()

        for name, dt in (("detect", t1 - t0), ("track_ppe", t2 - t1), ("pose", t3 - t2),
                         ("privacy", t4 - t3), ("rules", t5 - t4), ("render_io", t6 - t5),
                         ("frame", t6 - t0)):
            if not (batched and name == "detect"):
                self.timer.add(name, dt)
        self.frames += 1
        self.t_last = fr.t
        self.last_annotated = annotated
        return self.events[n_before:]

    def summary(self, wall: Optional[float] = None) -> dict:
        frame_ms = self.timer.summary_ms().get("frame")
        summary = {
            "camera_id": self.cam.id,
            "frames": self.frames,
            "stream_seconds": round(self.t_last, 2),
            "wall_seconds": round(wall, 2) if wall else None,
            "processing_fps": round(self.frames / wall, 1) if wall else (
                round(1000 / frame_ms, 1) if frame_ms else None),
            "stage_ms": self.timer.summary_ms(),
            "events": dict(Counter(e.label for e in self.events)),
            "event_list": [{k: v for k, v in asdict(e).items()
                            if k in ("id", "label", "track_id", "started_at_s", "fired_at_s",
                                     "confidence", "severity", "zone")} for e in self.events],
            "model": getattr(self.detector, "version", "unknown"),
            "pose_model": getattr(self.pose, "version", None),
        }
        out = Path(self.cam.out_dir) / self.cam.id
        out.mkdir(parents=True, exist_ok=True)
        (out / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    # ------------------------------------------------------------------ single camera loop
    def run(self, show: bool = False, max_frames: Optional[int] = None) -> dict:
        src = VideoSource(self.cam.source, realtime=self.cam.realtime,
                          process_fps=self.cam.process_fps)
        wall0 = time.perf_counter()
        try:
            for fr in src.frames():
                if self.tracker is None:
                    step = (round(src.fps / self.cam.process_fps)
                            if self.cam.process_fps and self.cam.process_fps < src.fps else 1)
                    self.start(src.fps / step)
                self.process(fr)
                if show:
                    cv2.imshow(f"SafeSight - {self.cam.name}", self.last_annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                if max_frames and self.frames >= max_frames:
                    break
        finally:
            for ev, rec in self._recording:
                rec.close()
                self._finish(ev)
            self._recording = []
            if show:
                cv2.destroyAllWindows()
        return self.summary(time.perf_counter() - wall0)
