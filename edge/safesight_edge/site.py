"""Many cameras in one process, sharing the models.

Each camera has a capture thread that keeps only its newest frame (old frames are dropped,
never queued, so a slow moment cannot build up delay). One analysis loop goes round the
cameras and processes whatever is newest. Models are loaded once and shared by every camera
that uses the same model, which is what makes 8-16 cameras fit on one edge computer.

Site config:
    site: Warehouse 3
    cameras: [dock1.yaml, dock2.yaml, aisle4.yaml]
    max_seconds: null          # stop after this long (testing)
    uploader:                  # optional: send events to the SafeSight cloud
      url: https://safesight.example.com
      api_key_env: SAFESIGHT_API_KEY     # or api_key: ssk_... (keep keys out of git)
"""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from .config import CameraConfig, ConfigError, load_camera
from .detectors import build_detector
from .pipeline import CameraPipeline, build_pose
from .source import Frame, VideoSource

log = logging.getLogger(__name__)


@dataclass
class SiteConfig:
    name: str
    cameras: list                      # list[CameraConfig]
    max_seconds: Optional[float] = None
    out_dir: Optional[str] = None
    uploader: Optional[dict] = None    # {"url", "api_key" | "api_key_env", "keep_days"}
    heartbeat_s: float = 60.0
    preview_s: float = 600.0           # how often each camera sends a preview frame
    config_poll_s: float = 30.0        # how often to check for settings changed in the dashboard
    status_port: Optional[int] = None  # local HTTP /health and /metrics (0: any free port)


def load_site(path: str | Path) -> SiteConfig:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not data.get("cameras"):
        raise ConfigError("site config needs a list of camera config files under 'cameras'")
    cams = [load_camera(path.parent / c) for c in data["cameras"]]
    ids = [c.id for c in cams]
    if len(set(ids)) != len(ids):
        raise ConfigError(f"camera ids must be unique, got {ids}")
    up = data.get("uploader")
    if up:
        if not up.get("url"):
            raise ConfigError("uploader needs a url")
        key = up.get("api_key") or os.environ.get(up.get("api_key_env", "SAFESIGHT_API_KEY"), "")
        if not key:
            raise ConfigError(f"uploader needs api_key, or the {up.get('api_key_env', 'SAFESIGHT_API_KEY')} "
                              "environment variable")
        up = {**up, "api_key": key}
    return SiteConfig(name=data.get("site", path.stem), cameras=cams,
                      max_seconds=data.get("max_seconds"), out_dir=data.get("out_dir"), uploader=up,
                      heartbeat_s=float(data.get("heartbeat_s", 60.0)),
                      preview_s=float(data.get("preview_s", 600.0)),
                      config_poll_s=float(data.get("config_poll_s", 30.0)),
                      status_port=data.get("status_port"))


@dataclass
class CaptureStats:
    read: int = 0
    processed: int = 0
    dropped: int = 0
    reconnect_errors: int = 0
    finished: bool = False
    error: Optional[str] = None


class LatestFrame:
    """Capture thread for one camera: holds only the newest frame."""

    def __init__(self, cam: CameraConfig):
        # files are paced like live cameras here, so the site loop sees real-time load
        self.source = VideoSource(cam.source, realtime=True, process_fps=cam.process_fps)
        self.lock = threading.Lock()
        self.frame: Optional[Frame] = None
        self.stats = CaptureStats()
        self.thread = threading.Thread(target=self._loop, name=f"capture-{cam.id}", daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.source.stop()

    def _loop(self):
        try:
            for fr in self.source.frames():
                with self.lock:
                    if self.frame is not None:
                        self.stats.dropped += 1        # never analysed: the loop was busy
                    self.frame = fr
                    self.stats.read += 1
        except Exception as e:                        # report, do not kill the site
            self.stats.error = str(e)
            log.error("camera stopped: %s", e)
        finally:
            self.stats.finished = True

    def take(self) -> Optional[Frame]:
        with self.lock:
            fr, self.frame = self.frame, None
            return fr


@dataclass
class SiteRunner:
    site: SiteConfig
    batch: Optional[bool] = None       # batch cameras through shared models; None: only on a GPU
    pipelines: dict = field(default_factory=dict)
    captures: dict = field(default_factory=dict)
    shared: dict = field(default_factory=dict)

    def __post_init__(self):
        for cam in self.site.cameras:
            if self.site.out_dir:
                cam.out_dir = self.site.out_dir
            dkey = json.dumps(asdict(cam.detector), sort_keys=True, default=str)
            if dkey not in self.shared:
                self.shared[dkey] = build_detector(cam.detector)
            pkey = f"pose:{cam.pose.model_path}" if cam.pose.enabled else None
            pose = None
            if pkey:
                if pkey not in self.shared:
                    self.shared[pkey] = build_pose(cam)
                pose = self.shared[pkey]
            self.pipelines[cam.id] = CameraPipeline(cam, detector=self.shared[dkey], pose=pose)
            self.captures[cam.id] = LatestFrame(cam)
        if self.batch is None:      # batching helps a GPU; on a CPU it is slower (measured: 333 vs 261 ms)
            provs = {str(getattr(d, "provider", "")) for d in self.shared.values()}
            self.batch = any("CUDA" in p or "Tensorrt" in p for p in provs)
        log.info("site %s: %d cameras, %d shared models, batching %s", self.site.name, len(self.pipelines),
                 len(self.shared), "on" if self.batch else "off")

    def _start_uploader(self, stop: threading.Event):
        if not self.site.uploader:
            return None
        from . import __version__
        from .uploader import Uploader
        outboxes = {Path(c.out_dir) / c.id for c in self.site.cameras}
        roots = {p.parent for p in outboxes}
        if len(roots) != 1:
            log.warning("cameras use different outbox folders; uploading from %s only", sorted(roots)[0])
        up = Uploader(sorted(roots)[0], self.site.uploader["url"], self.site.uploader["api_key"],
                      keep_days=float(self.site.uploader.get("keep_days", 7)))
        self.uploader = up
        threading.Thread(target=up.run_forever, kwargs={"stop": stop}, name="uploader", daemon=True).start()
        self._edge_version = __version__
        return up

    def _heartbeat(self, last: dict, now: float):
        if not getattr(self, "uploader", None):
            return
        cams = []
        for cid, pipe in self.pipelines.items():
            st = self.captures[cid].stats
            prev_n, prev_t = last.get(cid, (0, now))
            fps = (st.processed - prev_n) / max(now - prev_t, 1e-6)
            last[cid] = (st.processed, now)
            cams.append({"id": cid, "name": pipe.cam.name, "processed_fps": round(fps, 1),
                         "dropped_pct": round(100 * st.dropped / max(st.read, 1), 1), "error": st.error,
                         "zones": [{"name": z.name, "polygon": z.polygon, "kind": z.kind} for z in pipe.cam.zones]})
        self.uploader.heartbeat(cams, self._edge_version, socket.gethostname())

    # ------------------------------------------------------------ dashboard settings
    def _config_cache(self) -> Path:
        cam0 = self.site.cameras[0]
        return Path(cam0.out_dir) / "_config"

    def load_cached_config(self):
        """Apply settings saved from the last successful sync, so a restart without network keeps them."""
        d = self._config_cache()
        for cid, pipe in self.pipelines.items():
            f = d / f"{cid}.json"
            if f.exists():
                try:
                    pipe.apply_remote_config(json.loads(f.read_text(encoding="utf-8")))
                except (ValueError, KeyError, TypeError) as exc:
                    log.warning("ignoring bad cached settings %s: %s", f, exc)

    def fetch_config(self):
        """Cloud thread: get dashboard settings and queue the changed ones for the video loop."""
        remote = self.uploader.fetch_config() if getattr(self, "uploader", None) else None
        if not remote:
            return
        with self._cfg_lock:
            for cid, cfg in remote.items():
                pipe = self.pipelines.get(cid)
                if pipe is not None and int(cfg.get("version", 0)) > pipe.config_version:
                    self._pending_cfg[cid] = cfg

    def apply_pending_config(self) -> int:
        """Video loop, between frames: apply queued settings and cache them. Returns cameras changed."""
        with self._cfg_lock:
            pending, self._pending_cfg = self._pending_cfg, {}
        return self._apply(pending)

    def sync_config(self) -> int:
        """Fetch and apply at once (start-up, tests)."""
        self.fetch_config()
        return self.apply_pending_config()

    def _apply(self, remote: dict) -> int:
        changed = 0
        d = self._config_cache()
        for cid, cfg in remote.items():
            pipe = self.pipelines.get(cid)
            if pipe is None or int(cfg.get("version", 0)) <= pipe.config_version:
                continue
            try:
                pipe.apply_remote_config(cfg)
            except (ValueError, KeyError, TypeError) as exc:
                log.error("%s: could not apply dashboard settings: %s", cid, exc)
                continue
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f"{cid}.json.tmp"
            tmp.write_text(json.dumps(cfg), encoding="utf-8")
            os.replace(tmp, d / f"{cid}.json")
            changed += 1
        return changed

    def _cloud_loop(self, stop: threading.Event):
        """Heartbeats, settings checks and previews, off the video loop: a slow network never
        delays analysis."""
        from .uploader import AuthError
        hb_last: dict = {}
        now = time.monotonic()
        nxt = {"hb": now, "cfg": now + self.site.config_poll_s, "preview": now + 5.0}
        while not stop.is_set():
            now = time.monotonic()
            try:
                if now >= nxt["hb"]:
                    self._heartbeat(hb_last, time.perf_counter())
                    nxt["hb"] = now + self.site.heartbeat_s
                if now >= nxt["cfg"]:
                    self.fetch_config()
                    nxt["cfg"] = now + self.site.config_poll_s
                if now >= nxt["preview"]:
                    self.send_previews()
                    nxt["preview"] = now + self.site.preview_s
            except AuthError as exc:
                log.error("%s; cloud sync stopped", exc)
                return
            except Exception:
                log.exception("cloud sync round failed")
            stop.wait(0.5)

    # ------------------------------------------------------------ local status (monitoring)
    def status(self) -> dict:
        now = time.time()
        cams = {}
        for cid, pipe in self.pipelines.items():
            st = self.captures[cid].stats
            last = self._last_frame_at.get(cid)
            cams[cid] = {"name": pipe.cam.name, "frames_read": st.read, "frames_processed": st.processed,
                         "frames_dropped": st.dropped, "events": len(pipe.events), "error": st.error,
                         "seconds_since_frame": round(now - last, 1) if last else None,
                         "settings_version": pipe.config_version, "finished": st.finished}
        healthy = all(c["error"] is None and (c["finished"] or (c["seconds_since_frame"] is not None
                                                                 and c["seconds_since_frame"] < 30))
                      for c in cams.values())
        up = getattr(self, "uploader", None)
        return {"site": self.site.name, "ok": healthy, "time": now, "cameras": cams,
                "uploader": dict(up.stats) if up else None}

    def _status_loop(self, stop: threading.Event):
        out = self._config_cache().parent / "_status.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        while not stop.is_set():
            try:
                tmp = out.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(self.status(), indent=2), encoding="utf-8")
                os.replace(tmp, out)
            except OSError as exc:
                log.warning("could not write status: %s", exc)
            stop.wait(5.0)

    def _start_status_server(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        runner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):           # quiet
                pass

            def do_GET(self):
                st = runner.status()
                if self.path.startswith("/health"):
                    body, ctype, code = json.dumps(st).encode(), "application/json", 200 if st["ok"] else 503
                elif self.path.startswith("/metrics"):
                    lines = ["# TYPE safesight_edge_up gauge", f"safesight_edge_up {1 if st['ok'] else 0}"]
                    for metric, key, typ in (("frames_processed_total", "frames_processed", "counter"),
                                             ("frames_dropped_total", "frames_dropped", "counter"),
                                             ("events_total", "events", "counter"),
                                             ("seconds_since_frame", "seconds_since_frame", "gauge")):
                        lines.append(f"# TYPE safesight_edge_{metric} {typ}")
                        for cid, c in st["cameras"].items():
                            if c[key] is not None:
                                lines.append(f'safesight_edge_{metric}{{camera="{cid}"}} {c[key]}')
                    body, ctype, code = ("\n".join(lines) + "\n").encode(), "text/plain; version=0.0.4", 200
                else:
                    body, ctype, code = b"not found", "text/plain", 404
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        # local only: put a reverse proxy in front if a monitoring server elsewhere must reach it
        self.status_server = ThreadingHTTPServer(("127.0.0.1", self.site.status_port), Handler)
        threading.Thread(target=self.status_server.serve_forever, name="status-http", daemon=True).start()
        log.info("status on http://127.0.0.1:%d/health and /metrics", self.status_server.server_address[1])

    def send_previews(self):
        if not getattr(self, "uploader", None):
            return
        import cv2
        for cid, pipe in self.pipelines.items():
            if pipe.last_safe is not None:
                ok, buf = cv2.imencode(".jpg", pipe.last_safe, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self.uploader.preview(cid, buf.tobytes())

    def run(self) -> dict:
        stop = threading.Event()
        old = signal.getsignal(signal.SIGINT)
        try:
            signal.signal(signal.SIGINT, lambda *_: stop.set())
        except ValueError:                             # not in the main thread (tests)
            pass
        for cap in self.captures.values():
            cap.start()
        uploader_stop = threading.Event()
        self._start_uploader(uploader_stop)
        self._cfg_lock = threading.Lock()
        self._pending_cfg: dict = {}
        self._last_frame_at: dict = {}
        threading.Thread(target=self._status_loop, args=(uploader_stop,), name="status", daemon=True).start()
        if self.site.status_port is not None:
            self._start_status_server()
        self.load_cached_config()
        if getattr(self, "uploader", None):
            self.sync_config()
            threading.Thread(target=self._cloud_loop, args=(uploader_stop,), name="cloud-sync", daemon=True).start()
        t0 = time.perf_counter()
        started = set()
        try:
            while not stop.is_set():
                busy = False
                ready = []                                   # newest frame of every camera
                for cid, cap in self.captures.items():
                    fr = cap.take()
                    if fr is None:
                        continue
                    pipe = self.pipelines[cid]
                    if cid not in started:
                        src = cap.source
                        step = (round(src.fps / pipe.cam.process_fps)
                                if pipe.cam.process_fps and pipe.cam.process_fps < src.fps else 1)
                        pipe.start(src.fps / step)
                        started.add(cid)
                    ready.append((cid, fr))
                # one model run per shared detector for all cameras' frames (much faster on a GPU)
                groups: dict = {}
                for cid, fr in ready:
                    groups.setdefault(id(self.pipelines[cid].detector), []).append((cid, fr))
                for items in groups.values():
                    det = self.pipelines[items[0][0]].detector
                    t_det = time.perf_counter()
                    if self.batch and len(items) > 1 and hasattr(det, "detect_batch"):
                        all_dets = det.detect_batch([fr.image for _, fr in items], [fr.index for _, fr in items])
                    else:
                        all_dets = [det.detect(fr.image, fr.index) for _, fr in items]
                    per_frame = (time.perf_counter() - t_det) / len(items)
                    for (cid, fr), dets in zip(items, all_dets):
                        pipe = self.pipelines[cid]
                        pipe.process(fr, dets=dets)
                        self._last_frame_at[cid] = time.time()
                        pipe.timer.add("detect", per_frame)     # batched time, shared out per camera
                        self.captures[cid].stats.processed += 1
                        busy = True
                if all(c.stats.finished and c.frame is None for c in self.captures.values()):
                    break
                if self.site.max_seconds and time.perf_counter() - t0 > self.site.max_seconds:
                    break
                if self._pending_cfg:
                    self.apply_pending_config()
                if not busy:
                    time.sleep(0.002)
        finally:
            uploader_stop.set()
            if getattr(self, "status_server", None):
                self.status_server.shutdown()
            for cap in self.captures.values():
                cap.stop()
            for cap in self.captures.values():       # let capture threads release the video
                cap.thread.join(timeout=3)
            try:
                signal.signal(signal.SIGINT, old)
            except ValueError:
                pass
        wall = time.perf_counter() - t0
        cams = {}
        for pipe in self.pipelines.values():
            pipe.finish()
        if getattr(self, "uploader", None):          # last chance to send what just finished
            uploader_stop.set()
            try:
                self.uploader.run_once()
            except Exception as exc:
                log.warning("final upload round failed: %s", exc)
        for cid, pipe in self.pipelines.items():
            s = pipe.summary(wall)
            st = self.captures[cid].stats
            cams[cid] = {"processed_fps": round(st.processed / wall, 1), "frames_read": st.read,
                         "frames_processed": st.processed, "frames_dropped": st.dropped,
                         "dropped_pct": round(100 * st.dropped / max(st.read, 1), 1),
                         "events": s["events"], "stage_ms": s["stage_ms"], "error": st.error}
        report = {"site": self.site.name, "cameras": len(cams), "wall_seconds": round(wall, 1),
                  "total_processed_fps": round(sum(c["frames_processed"] for c in cams.values()) / wall, 1),
                  "per_camera": cams}
        out = Path(self.site.out_dir or self.site.cameras[0].out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "site_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
