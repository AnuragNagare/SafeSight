"""Events and the on-device outbox.

Every event is a JSON file plus a snapshot and a short clip, written to
outbox/<camera>/<date>/. The uploader (next milestone) sends finished events to the cloud
and marks them uploaded, so nothing is lost while the network is down. The JSON schema is
versioned because the edge and the cloud will be upgraded at different times.
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

SCHEMA_VERSION = 1

SEVERITY = {"fall": "critical", "zone": "high", "ppe": "medium", "posture": "low"}


@dataclass
class Event:
    id: str
    schema_version: int
    camera_id: str
    camera_name: str
    rule: str
    label: str
    severity: str
    track_id: int
    started_at_s: float           # stream time
    fired_at_s: float
    duration_s: float
    occurred_at: str              # wall clock, ISO 8601 UTC
    confidence: float
    box_norm: list                # x1, y1, x2, y2 in 0..1
    zone: Optional[str]
    model: str
    snapshot: Optional[str] = None
    clip: Optional[str] = None
    frame: Optional[str] = None   # blurred frame without overlays
    status: str = "recording"     # recording -> ready -> uploaded
    review: Optional[str] = None  # filled in the cloud: true_alarm | false_alarm
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def make_event(hit, cam_id: str, cam_name: str, frame_size, model: str,
               clock_start: datetime) -> Event:
    w, h = frame_size
    x1, y1, x2, y2 = (float(v) for v in hit.box)
    return Event(
        id=uuid.uuid4().hex, schema_version=SCHEMA_VERSION, camera_id=cam_id,
        camera_name=cam_name, rule=hit.rule, label=hit.label,
        severity=SEVERITY.get(hit.rule, "medium"), track_id=hit.track_id,
        started_at_s=round(hit.started_at, 3), fired_at_s=round(hit.fired_at, 3),
        duration_s=round(hit.fired_at - hit.started_at, 3),
        occurred_at=(clock_start + timedelta(seconds=hit.fired_at)).isoformat(timespec="seconds"),
        confidence=hit.confidence,
        box_norm=[round(max(0.0, min(1.0, v)), 4) for v in (x1 / w, y1 / h, x2 / w, y2 / h)],
        zone=hit.zone, model=model)


class Outbox:
    def __init__(self, root: str | Path, camera_id: str):
        self.root = Path(root) / camera_id

    def folder(self, ev: Event) -> Path:
        day = ev.occurred_at[:10].replace("-", "")
        d = self.root / day
        d.mkdir(parents=True, exist_ok=True)
        return d

    def write(self, ev: Event) -> Path:
        """Atomic write: a reader (the uploader) never sees a half-written file."""
        path = self.folder(ev) / f"{ev.id}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(ev.to_json(), encoding="utf-8")
        os.replace(tmp, path)
        return path


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
