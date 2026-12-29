"""Make clips play in browsers, and delete old media (retention).

Site computers write clips with OpenCV's MPEG-4 Part 2 codec, which browsers do not play. The
worker re-encodes such clips to H.264 with ffmpeg once, after upload. Without ffmpeg the clip
stays downloadable but will not play inline.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from datetime import timedelta
from pathlib import Path

from sqlalchemy import select

from .models import Event, utcnow

log = logging.getLogger(__name__)


def video_codec(path: Path) -> str | None:
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                        "-of", "json", str(path)], capture_output=True, text=True, timeout=30)
    try:
        return json.loads(r.stdout)["streams"][0]["codec_name"]
    except (KeyError, IndexError, json.JSONDecodeError):
        return None


def to_h264(src: Path, dst: Path) -> bool:
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        log.warning("ffmpeg failed: %s", r.stderr[-300:])
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def make_clips_playable(s, storage, limit: int = 5) -> int:
    """Re-encode up to `limit` uploaded clips that browsers cannot play. Returns how many were checked."""
    if not shutil.which("ffmpeg"):
        return 0
    done = 0
    for e in s.scalars(select(Event).where(Event.clip_key.is_not(None), Event.media_deleted.is_(False))
                       .order_by(Event.received_at.desc()).limit(200)):
        raw = dict(e.raw or {})
        if raw.get("_clip_checked") or not storage.exists(e.clip_key):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in.mp4", Path(tmp) / "out.mp4"
            src.write_bytes(storage.get(e.clip_key))
            codec = video_codec(src)
            if codec == "h264":
                raw["_clip_playable"] = True
            elif to_h264(src, dst):
                storage.put(e.clip_key, dst.read_bytes(), "video/mp4")
                raw["_clip_playable"] = True
                raw["_clip_source_codec"] = codec
            else:
                raw["_clip_playable"] = False
        raw["_clip_checked"] = True
        e.raw = raw
        s.commit()
        done += 1
        if done >= limit:
            break
    return done


def apply_retention(s, storage, days: int) -> int:
    """Delete snapshots and clips older than `days`. Event records stay, for statistics."""
    cutoff = utcnow() - timedelta(days=days)
    n = 0
    for e in s.scalars(select(Event).where(Event.occurred_at < cutoff, Event.media_deleted.is_(False))):
        for key in (e.snapshot_key, e.clip_key):
            if key:
                try:
                    storage.delete(key)
                except Exception as exc:
                    log.warning("could not delete %s: %s", key, exc)
        e.media_deleted = True
        n += 1
    s.commit()
    return n
