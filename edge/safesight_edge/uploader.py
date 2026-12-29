"""Send finished events from the outbox to the SafeSight cloud.

Works offline-first: events wait in the outbox until the cloud accepts them, so a network
outage loses nothing. Each event is uploaded with its snapshot and clip; the cloud treats a
repeated upload of the same event id as a duplicate, so retries are always safe.

Per event the result is one of:
  uploaded   - accepted (or already there); an `<id>.uploaded` marker is written
  rejected   - the cloud refused this event for good (bad data); `<id>.rejected` holds the reason
  retry      - network down, server busy or failing; tried again later with growing waits
A wrong or revoked API key stops uploading altogether (every event would fail the same way).
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx

log = logging.getLogger(__name__)


class AuthError(RuntimeError):
    pass


def _write_atomic(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class Uploader:
    def __init__(self, outbox: str | Path, url: str, api_key: str, client: Optional[httpx.Client] = None,
                 keep_days: float = 7.0, max_backoff_s: float = 300.0, timeout_s: float = 60.0):
        self.outbox = Path(outbox)
        self.url = url.rstrip("/")
        self.headers = {"X-API-Key": api_key}
        self.client = client or httpx.Client(timeout=timeout_s)
        self.keep_days = keep_days
        self.max_backoff_s = max_backoff_s
        self.next_try: dict[str, float] = {}
        self.failures: dict[str, int] = {}
        self.stats = {"uploaded": 0, "rejected": 0, "retry": 0}

    # ------------------------------------------------------------ discovery
    def pending(self) -> list[tuple[Path, dict]]:
        out = []
        for p in sorted(self.outbox.glob("*/*/*.json")):
            done = p.with_suffix(".uploaded").exists() or p.with_suffix(".rejected").exists()
            if p.name.endswith(".tmp") or done:
                continue
            try:
                ev = json.loads(p.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue                              # being written: next round
            if ev.get("status") == "ready":
                out.append((p, ev))
        return out

    # ------------------------------------------------------------ one event
    def upload_one(self, path: Path, ev: dict) -> str:
        eid = ev["id"]
        if time.monotonic() < self.next_try.get(eid, 0):
            return "waiting"
        files = {}
        handles = []
        try:
            for field, name, ctype in (("snapshot", ev.get("snapshot"), "image/jpeg"),
                                       ("clip", ev.get("clip"), "video/mp4"),
                                       ("frame", ev.get("frame"), "image/jpeg")):
                if name and (path.parent / name).exists():
                    fh = open(path.parent / name, "rb")
                    handles.append(fh)
                    files[field] = (name, fh, ctype)
            try:
                r = self.client.post(f"{self.url}/api/v1/ingest/events", headers=self.headers,
                                     data={"event": json.dumps(ev)}, files=files or None)
            except httpx.HTTPError as exc:
                return self._retry(eid, f"network: {exc}")
        finally:
            for fh in handles:
                fh.close()

        if r.status_code in (200, 201):
            _write_atomic(path.with_suffix(".uploaded"),
                          json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                      "response": r.json().get("status")}))
            ev["status"] = "uploaded"
            _write_atomic(path, json.dumps(ev, indent=2))
            self.next_try.pop(eid, None)
            self.failures.pop(eid, None)
            self.stats["uploaded"] += 1
            return "uploaded"
        if r.status_code in (401, 403):
            raise AuthError(f"cloud refused the API key ({r.status_code}): check uploader.api_key")
        if r.status_code in (400, 409, 413, 415, 422):
            _write_atomic(path.with_suffix(".rejected"),
                          json.dumps({"status": r.status_code, "detail": r.text[:500]}))
            log.error("event %s rejected by cloud (%d): %s", eid, r.status_code, r.text[:200])
            self.stats["rejected"] += 1
            return "rejected"
        return self._retry(eid, f"HTTP {r.status_code}")

    def _retry(self, eid: str, why: str) -> str:
        n = self.failures.get(eid, 0) + 1
        self.failures[eid] = n
        wait = min(self.max_backoff_s, 2.0 ** n)
        self.next_try[eid] = time.monotonic() + wait
        log.warning("upload of %s failed (%s); retry in %.0fs", eid, why, wait)
        self.stats["retry"] += 1
        return "retry"

    # ------------------------------------------------------------ rounds
    def run_once(self) -> dict:
        counts: dict[str, int] = {}
        for path, ev in self.pending():
            res = self.upload_one(path, ev)
            counts[res] = counts.get(res, 0) + 1
            if res == "retry":              # the cloud is probably down: do not hammer it with the rest
                break
        return counts

    def heartbeat(self, cameras: list[dict], edge_version: str = "", host: str = "") -> bool:
        try:
            r = self.client.post(f"{self.url}/api/v1/ingest/heartbeat", headers=self.headers,
                                 json={"cameras": cameras, "edge_version": edge_version, "host": host})
            if r.status_code in (401, 403):
                raise AuthError(f"cloud refused the API key ({r.status_code})")
            return r.status_code == 200
        except httpx.HTTPError as exc:
            log.warning("heartbeat failed: %s", exc)
            return False

    def preview(self, camera_id: str, jpeg: bytes) -> bool:
        """Send a recent blurred frame of a camera, used as the background of the zone editor."""
        try:
            r = self.client.post(f"{self.url}/api/v1/ingest/preview", headers=self.headers,
                                 data={"camera_id": camera_id}, files={"preview": ("preview.jpg", jpeg, "image/jpeg")})
            return r.status_code == 200
        except httpx.HTTPError as exc:
            log.warning("preview upload failed: %s", exc)
            return False

    def fetch_config(self) -> Optional[dict]:
        """Camera settings edited in the dashboard: {camera_id: {version, zones, rules}}, or None if unreachable."""
        try:
            r = self.client.get(f"{self.url}/api/v1/ingest/config", headers=self.headers)
            if r.status_code in (401, 403):
                raise AuthError(f"cloud refused the API key ({r.status_code})")
            return r.json().get("cameras", {}) if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("config fetch failed: %s", exc)
            return None

    def cleanup(self) -> int:
        """Delete snapshots and clips of events uploaded more than keep_days ago (JSON is kept)."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.keep_days)
        n = 0
        for marker in self.outbox.glob("*/*/*.uploaded"):
            try:
                at = datetime.fromisoformat(json.loads(marker.read_text())["at"])
            except (ValueError, KeyError, json.JSONDecodeError, OSError):
                continue
            if at >= cutoff:
                continue
            for ext in (".jpg", ".mp4", ".frame.jpg"):
                f = marker.with_suffix(ext)
                if f.exists():
                    f.unlink()
                    n += 1
        return n

    def run_forever(self, interval_s: float = 5.0, stop=None):
        last_cleanup = 0.0
        while not (stop and stop.is_set()):
            try:
                self.run_once()
                if time.time() - last_cleanup > 3600:
                    self.cleanup()
                    last_cleanup = time.time()
            except AuthError as exc:
                log.error("%s; uploader stopped", exc)
                return
            except Exception:
                log.exception("upload round failed")
            if stop:
                stop.wait(interval_s)
            else:
                time.sleep(interval_s)
