"""HTTP API (FastAPI).

Two kinds of callers:
  * site computers (edge), with the site's API key in `X-API-Key`: upload events, heartbeats;
  * people, with a login token in `Authorization: Bearer ...`: list and review events, stats.
Media (snapshots, clips) is served through short-lived signed links, because a <video> tag
cannot send an Authorization header.
"""
from __future__ import annotations

import json
import logging
import os
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import __version__
from .db import init_db, make_engine, make_sessionmaker
from .models import SEVERITY_ORDER, AlertLog, Camera, Event, Site, User, utcnow
from .security import (
    check_media,
    hash_api_key,
    hash_password,
    make_token,
    new_api_key,
    read_token,
    sign_media,
    verify_password,
)
from .settings import Settings
from .storage import Storage, make_storage

log = logging.getLogger(__name__)

ROLES = {"viewer": 0, "reviewer": 1, "admin": 2}
EDGE_SCHEMA_VERSIONS = {1}


# ---------------------------------------------------------------- request bodies
class LoginIn(BaseModel):
    email: str
    password: str


class SiteIn(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{1,63}$")
    name: str


class Route(BaseModel):
    channel: str = Field(pattern=r"^(telegram|whatsapp|email|log)$")
    to: str
    min_severity: str = Field(default="high", pattern=r"^(low|medium|high|critical)$")


class SitePatch(BaseModel):
    name: Optional[str] = None
    timezone: Optional[str] = None
    alert_routes: Optional[list[Route]] = None


class UserIn(BaseModel):
    email: str
    name: str = ""
    password: str = Field(min_length=8)
    role: str = Field(default="reviewer", pattern=r"^(admin|reviewer|viewer)$")


class ReviewIn(BaseModel):
    verdict: str = Field(pattern=r"^(true_alarm|false_alarm|clear)$")
    note: Optional[str] = Field(default=None, max_length=2000)


class CameraHealth(BaseModel):
    id: str
    name: str = ""
    zones: Optional[list] = None          # zones the site computer is using right now
    processed_fps: Optional[float] = None
    dropped_pct: Optional[float] = None
    error: Optional[str] = None


class HeartbeatIn(BaseModel):
    cameras: list[CameraHealth]
    edge_version: Optional[str] = None
    host: Optional[str] = None


# ---------------------------------------------------------------- helpers
def _aware(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _iso(dt: Optional[datetime]) -> Optional[str]:
    dt = _aware(dt)
    return dt.isoformat(timespec="seconds") if dt else None


def _is_jpeg(b: bytes) -> bool:
    return b[:3] == b"\xff\xd8\xff"


def _is_mp4(b: bytes) -> bool:
    return len(b) > 12 and b[4:8] == b"ftyp"


def create_app(settings: Optional[Settings] = None, storage: Optional[Storage] = None,
               engine=None, web_dir: Optional[str] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = engine or make_engine(settings.database_url)
    init_db(engine)
    SessionLocal = make_sessionmaker(engine)
    storage = storage or make_storage(settings)

    app = FastAPI(title="SafeSight", version=__version__, docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.settings, app.state.engine, app.state.storage = settings, engine, storage
    app.state.sessionmaker = SessionLocal
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["*"],
                           allow_headers=["*"])

    def db():
        s = SessionLocal()
        try:
            yield s
        finally:
            s.close()

    def current_user(authorization: str = Header(default=""), s: Session = Depends(db)) -> User:
        token = authorization.removeprefix("Bearer ").strip()
        uid = read_token(settings.secret_key, token) if token else None
        user = s.get(User, uid) if uid else None
        if not user:
            raise HTTPException(401, "login required")
        return user

    def need(role: str):
        def dep(user: User = Depends(current_user)) -> User:
            if ROLES[user.role] < ROLES[role]:
                raise HTTPException(403, f"needs role {role}")
            return user
        return dep

    def current_site(x_api_key: str = Header(default=""), s: Session = Depends(db)) -> Site:
        site = s.scalar(select(Site).where(Site.api_key_hash == hash_api_key(x_api_key))) if x_api_key else None
        if not site:
            raise HTTPException(401, "valid X-API-Key required")
        return site

    def media_url(key: Optional[str]) -> Optional[str]:
        if not key:
            return None
        return f"/api/v1/media/{key}?{sign_media(settings.secret_key, key, settings.media_url_ttl_s)}"

    def event_out(e: Event, full: bool = False) -> dict:
        out = {"id": e.id, "site_id": e.site_id, "camera_id": e.camera_id, "camera_name": e.camera_name,
               "rule": e.rule, "label": e.label, "severity": e.severity, "track_id": e.track_id,
               "occurred_at": _iso(e.occurred_at), "received_at": _iso(e.received_at),
               "duration_s": e.duration_s, "confidence": e.confidence, "zone": e.zone,
               "review": e.review, "alert_status": e.alert_status,
               "snapshot_url": None if e.media_deleted else media_url(e.snapshot_key)}
        if full:
            out.update({"box_norm": e.box_norm, "model": e.model, "review_note": e.review_note,
                        "reviewed_by": e.reviewed_by, "reviewed_at": _iso(e.reviewed_at),
                        "media_deleted": e.media_deleted,
                        "clip_playable": bool((e.raw or {}).get("_clip_playable")),
                        "clip_url": None if e.media_deleted else media_url(e.clip_key)})
        return out

    # ------------------------------------------------------------ health
    @app.get("/api/v1/health")
    def health(s: Session = Depends(db)):
        s.execute(select(1))
        return {"ok": True, "version": __version__, "storage": settings.storage}

    # ------------------------------------------------------------ auth and users
    @app.post("/api/v1/auth/login")
    def login(body: LoginIn, s: Session = Depends(db)):
        user = s.scalar(select(User).where(User.email == body.email.lower().strip()))
        if not user or not verify_password(body.password, user.password_hash):
            raise HTTPException(401, "wrong email or password")
        token = make_token(settings.secret_key, user.id, settings.token_ttl_hours * 3600)
        return {"token": token, "user": {"id": user.id, "email": user.email, "name": user.name, "role": user.role}}

    @app.get("/api/v1/me")
    def me(user: User = Depends(current_user)):
        return {"id": user.id, "email": user.email, "name": user.name, "role": user.role}

    @app.post("/api/v1/users", status_code=201)
    def create_user(body: UserIn, s: Session = Depends(db), _: User = Depends(need("admin"))):
        email = body.email.lower().strip()
        if s.scalar(select(User).where(User.email == email)):
            raise HTTPException(409, "user exists")
        u = User(email=email, name=body.name, password_hash=hash_password(body.password), role=body.role)
        s.add(u)
        s.commit()
        return {"id": u.id, "email": u.email, "role": u.role}

    # ------------------------------------------------------------ sites (admin)
    def site_out(site: Site) -> dict:
        return {"id": site.id, "name": site.name, "timezone": site.timezone, "alert_routes": site.alert_routes,
                "created_at": _iso(site.created_at)}

    @app.post("/api/v1/sites", status_code=201)
    def create_site(body: SiteIn, s: Session = Depends(db), _: User = Depends(need("admin"))):
        if s.get(Site, body.id):
            raise HTTPException(409, "site exists")
        key = new_api_key()
        site = Site(id=body.id, name=body.name, api_key_hash=hash_api_key(key), alert_routes=[])
        s.add(site)
        s.commit()
        return {**site_out(site), "api_key": key, "note": "store the api_key now: it is not shown again"}

    @app.get("/api/v1/sites")
    def list_sites(s: Session = Depends(db), _: User = Depends(current_user)):
        return [site_out(x) for x in s.scalars(select(Site).order_by(Site.id))]

    @app.patch("/api/v1/sites/{site_id}")
    def patch_site(site_id: str, body: SitePatch, s: Session = Depends(db), _: User = Depends(need("admin"))):
        site = s.get(Site, site_id)
        if not site:
            raise HTTPException(404, "no such site")
        if body.name is not None:
            site.name = body.name
        if body.timezone is not None:
            from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
            try:
                ZoneInfo(body.timezone)
            except (ZoneInfoNotFoundError, ValueError):
                raise HTTPException(422, f"unknown time zone {body.timezone}")
            site.timezone = body.timezone
        if body.alert_routes is not None:
            site.alert_routes = [r.model_dump() for r in body.alert_routes]
        s.commit()
        return site_out(site)

    @app.post("/api/v1/sites/{site_id}/rotate-key")
    def rotate_key(site_id: str, s: Session = Depends(db), _: User = Depends(need("admin"))):
        site = s.get(Site, site_id)
        if not site:
            raise HTTPException(404, "no such site")
        key = new_api_key()
        site.api_key_hash = hash_api_key(key)
        s.commit()
        return {"api_key": key, "note": "the old key stops working now"}

    # ------------------------------------------------------------ edge ingest
    @app.post("/api/v1/ingest/events")
    async def ingest_event(event: str = Form(...), snapshot: Optional[UploadFile] = File(default=None),
                           clip: Optional[UploadFile] = File(default=None),
                           frame: Optional[UploadFile] = File(default=None),
                           site: Site = Depends(current_site), s: Session = Depends(db)):
        try:
            ev = json.loads(event)
        except json.JSONDecodeError:
            raise HTTPException(400, "event is not JSON")
        if ev.get("schema_version") not in EDGE_SCHEMA_VERSIONS:
            raise HTTPException(422, f"unsupported schema_version {ev.get('schema_version')}")
        for k in ("id", "camera_id", "rule", "label", "severity", "occurred_at"):
            if not ev.get(k):
                raise HTTPException(422, f"event field '{k}' missing")
        if ev["severity"] not in SEVERITY_ORDER:
            raise HTTPException(422, "bad severity")
        eid = str(ev["id"])
        if not eid.isalnum() or len(eid) > 64:
            raise HTTPException(422, "bad event id")
        existing = s.get(Event, eid)
        if existing and existing.site_id != site.id:
            raise HTTPException(409, "event id belongs to another site")

        limit = settings.max_upload_mb * 1024 * 1024
        blobs = {}
        for name, f, check, ext in (("snapshot", snapshot, _is_jpeg, "jpg"), ("clip", clip, _is_mp4, "mp4"),
                                    ("frame", frame, _is_jpeg, "jpg")):
            if f is None:
                continue
            data = await f.read(limit + 1)
            if len(data) > limit:
                raise HTTPException(413, f"{name} larger than {settings.max_upload_mb} MB")
            if not check(data):
                raise HTTPException(415, f"{name} is not a {ext.upper()} file")
            blobs[name] = (data, ext)

        try:
            occurred = datetime.fromisoformat(ev["occurred_at"])
        except ValueError:
            raise HTTPException(422, "occurred_at is not ISO 8601")
        occurred = _aware(occurred)
        prefix = f"{site.id}/{ev['camera_id']}/{occurred:%Y/%m/%d}/{eid}"
        keys = {}
        for name, (data, ext) in blobs.items():
            key = f"{prefix}.frame.jpg" if name == "frame" else f"{prefix}.{ext}"
            storage.put(key, data, "image/jpeg" if ext == "jpg" else "video/mp4")
            keys[name] = key

        if existing:                                   # retry from the edge: fill in missing media only
            existing.snapshot_key = existing.snapshot_key or keys.get("snapshot")
            existing.clip_key = existing.clip_key or keys.get("clip")
            existing.frame_key = existing.frame_key or keys.get("frame")
            s.commit()
            return JSONResponse({"status": "duplicate", "id": eid}, status_code=200)

        cam = s.scalar(select(Camera).where(Camera.site_id == site.id, Camera.camera_id == ev["camera_id"]))
        if not cam:
            cam = Camera(site_id=site.id, camera_id=ev["camera_id"], name=ev.get("camera_name", ""), health={})
            s.add(cam)
        cam.last_event_at = utcnow()
        e = Event(id=eid, site_id=site.id, camera_id=ev["camera_id"], camera_name=ev.get("camera_name", ""),
                  rule=ev["rule"], label=ev["label"], severity=ev["severity"],
                  track_id=int(ev.get("track_id", 0)), occurred_at=occurred,
                  duration_s=float(ev.get("duration_s", 0)), confidence=float(ev.get("confidence", 0)),
                  box_norm=ev.get("box_norm", []), zone=ev.get("zone"), model=str(ev.get("model", "")),
                  snapshot_key=keys.get("snapshot"), clip_key=keys.get("clip"), frame_key=keys.get("frame"),
                  alert_status="pending", raw=ev)
        s.add(e)
        s.commit()
        return JSONResponse({"status": "created", "id": eid}, status_code=201)

    @app.post("/api/v1/ingest/heartbeat")
    def heartbeat(body: HeartbeatIn, site: Site = Depends(current_site), s: Session = Depends(db)):
        now = utcnow()
        for c in body.cameras:
            cam = s.scalar(select(Camera).where(Camera.site_id == site.id, Camera.camera_id == c.id))
            if not cam:
                cam = Camera(site_id=site.id, camera_id=c.id, name=c.name, health={})
                s.add(cam)
            cam.name = c.name or cam.name
            cam.last_heartbeat = now
            cam.health = {"processed_fps": c.processed_fps, "dropped_pct": c.dropped_pct, "error": c.error,
                          "edge_version": body.edge_version, "host": body.host, "zones": c.zones}
        s.commit()
        return {"ok": True, "server_time": _iso(now)}

    # ------------------------------------------------------------ events (people)
    @app.get("/api/v1/events")
    def list_events(site: Optional[str] = None, camera: Optional[str] = None, rule: Optional[str] = None,
                    severity: Optional[str] = None,
                    review: Optional[str] = Query(default=None, pattern=r"^(unreviewed|true_alarm|false_alarm)$"),
                    since: Optional[datetime] = None, cursor: Optional[str] = None,
                    limit: int = Query(default=50, ge=1, le=200),
                    s: Session = Depends(db), _: User = Depends(current_user)):
        q = select(Event)
        if site:
            q = q.where(Event.site_id == site)
        if camera:
            q = q.where(Event.camera_id == camera)
        if rule:
            q = q.where(Event.rule == rule)
        if severity:
            q = q.where(Event.severity == severity)
        if review == "unreviewed":
            q = q.where(Event.review.is_(None))
        elif review:
            q = q.where(Event.review == review)
        if since:
            q = q.where(Event.occurred_at >= _aware(since))
        if cursor:                                   # "<time>|<id>" from the previous page
            from sqlalchemy import and_, or_
            try:
                ts_s, cid = cursor.rsplit("|", 1)
                ts = _aware(datetime.fromisoformat(ts_s.replace("Z", "+00:00")))
            except ValueError:
                raise HTTPException(422, "bad cursor")
            q = q.where(or_(Event.occurred_at < ts, and_(Event.occurred_at == ts, Event.id < cid)))
        rows = list(s.scalars(q.order_by(Event.occurred_at.desc(), Event.id.desc()).limit(limit + 1)))
        more = len(rows) > limit
        rows = rows[:limit]
        nxt = None
        if more and rows:
            nxt = _aware(rows[-1].occurred_at).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            nxt = f"{nxt}|{rows[-1].id}"
        return {"events": [event_out(e) for e in rows], "next_cursor": nxt}

    @app.get("/api/v1/events/{event_id}")
    def get_event(event_id: str, s: Session = Depends(db), _: User = Depends(current_user)):
        e = s.get(Event, event_id)
        if not e:
            raise HTTPException(404, "no such event")
        return event_out(e, full=True)

    @app.put("/api/v1/events/{event_id}/review")
    def review_event(event_id: str, body: ReviewIn, s: Session = Depends(db),
                     user: User = Depends(need("reviewer"))):
        e = s.get(Event, event_id)
        if not e:
            raise HTTPException(404, "no such event")
        if body.verdict == "clear":
            e.review, e.review_note, e.reviewed_by, e.reviewed_at = None, None, None, None
        else:
            e.review, e.review_note = body.verdict, body.note
            e.reviewed_by, e.reviewed_at = user.email, utcnow()
        s.commit()
        return event_out(e, full=True)

    @app.get("/api/v1/media/{key:path}")
    def media(key: str, request: Request, exp: int = 0, sig: str = ""):
        if not check_media(settings.secret_key, key, exp, sig):
            raise HTTPException(403, "link expired or invalid")
        if not storage.exists(key):
            raise HTTPException(404, "media deleted")
        data = storage.get(key)
        ctype = "video/mp4" if key.endswith(".mp4") else "image/jpeg"
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=3600"}
        rng = request.headers.get("range")
        if rng and rng.startswith("bytes="):            # video seeking in browsers needs ranges
            a, _, b = rng[6:].partition("-")
            start = int(a or 0)
            end = min(int(b) if b else len(data) - 1, len(data) - 1)
            if start > end:
                return Response(status_code=416, headers={"Content-Range": f"bytes */{len(data)}"})
            headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
            return Response(data[start:end + 1], status_code=206, media_type=ctype, headers=headers)
        return Response(data, media_type=ctype, headers=headers)

    # ------------------------------------------------------------ cameras and stats
    @app.get("/api/v1/cameras")
    def cameras(site: Optional[str] = None, s: Session = Depends(db), _: User = Depends(current_user)):
        q = select(Camera)
        if site:
            q = q.where(Camera.site_id == site)
        now = utcnow()
        since = now - timedelta(hours=24)
        counts = Counter((e.site_id, e.camera_id) for e in s.scalars(select(Event).where(Event.occurred_at >= since)))
        out = []
        for c in s.scalars(q.order_by(Camera.site_id, Camera.camera_id)):
            hb = _aware(c.last_heartbeat)
            online = bool(hb and (now - hb).total_seconds() <= settings.camera_offline_after_s)
            out.append({"site_id": c.site_id, "camera_id": c.camera_id, "name": c.name,
                        "online": online, "last_heartbeat": _iso(hb), "last_event_at": _iso(c.last_event_at),
                        "events_24h": counts.get((c.site_id, c.camera_id), 0), "health": c.health or {}})
        return out

    @app.get("/api/v1/stats")
    def stats(days: int = Query(default=7, ge=1, le=90), site: Optional[str] = None,
              s: Session = Depends(db), _: User = Depends(current_user)):
        since = utcnow() - timedelta(days=days)
        q = select(Event.occurred_at, Event.severity, Event.label, Event.camera_id, Event.camera_name,
                   Event.review, Event.rule, Event.model).where(Event.occurred_at >= since)
        if site:
            q = q.where(Event.site_id == site)
        per_day = defaultdict(Counter)
        by_label, by_camera = Counter(), Counter()
        rev = defaultdict(lambda: {"true_alarm": 0, "false_alarm": 0, "unreviewed": 0})
        rev_label = defaultdict(lambda: {"true_alarm": 0, "false_alarm": 0, "unreviewed": 0})
        rev_model = defaultdict(lambda: {"true_alarm": 0, "false_alarm": 0, "unreviewed": 0})
        names = {}
        for occ, sev, label, cam, cam_name, review, rule, model in s.execute(q):
            rev_model[model or "unknown"][review or "unreviewed"] += 1
            per_day[_aware(occ).date().isoformat()][sev] += 1
            by_label[label] += 1
            by_camera[cam] += 1
            names[cam] = cam_name or cam
            rev[cam][review or "unreviewed"] += 1
            rev_label[rule][review or "unreviewed"] += 1

        def precision(d):
            n = d["true_alarm"] + d["false_alarm"]
            return round(d["true_alarm"] / n, 3) if n else None

        total = sum(by_camera.values())
        reviewed = sum(d["true_alarm"] + d["false_alarm"] for d in rev.values())
        false = sum(d["false_alarm"] for d in rev.values())
        day_list = [(since + timedelta(days=i + 1)).date().isoformat() for i in range(days)]
        return {
            "days": days, "total": total, "reviewed": reviewed,
            "precision": round((reviewed - false) / reviewed, 3) if reviewed else None,
            "false_alarms_per_day": round(false / days, 2),
            "per_day": [{"date": d, **{k: per_day[d].get(k, 0) for k in SEVERITY_ORDER}} for d in day_list],
            "by_label": dict(by_label.most_common()),
            "by_camera": [{"camera_id": c, "name": names[c], "events": n, **rev[c], "precision": precision(rev[c])}
                          for c, n in by_camera.most_common()],
            "by_rule": [{"rule": r, **d, "precision": precision(d)} for r, d in sorted(rev_label.items())],
            # compare model versions on the same cameras: did the new model reduce false alarms?
            "by_model": [{"model": m, **d, "precision": precision(d)} for m, d in sorted(rev_model.items())],
        }

    @app.get("/api/v1/alerts")
    def alerts(limit: int = Query(default=50, le=200), s: Session = Depends(db), _: User = Depends(current_user)):
        rows = s.scalars(select(AlertLog).order_by(AlertLog.created_at.desc()).limit(limit))
        return [{"id": a.id, "site_id": a.site_id, "channel": a.channel, "to": a.to, "event_ids": a.event_ids,
                 "text": a.text, "status": a.status, "error": a.error, "created_at": _iso(a.created_at)}
                for a in rows]

    # ------------------------------------------------------------ camera settings, previews, heatmaps
    def get_camera(s: Session, site_id: str, camera_id: str) -> Camera:
        cam = s.scalar(select(Camera).where(Camera.site_id == site_id, Camera.camera_id == camera_id))
        if not cam:
            raise HTTPException(404, "no such camera")
        return cam

    @app.post("/api/v1/ingest/preview")
    async def ingest_preview(camera_id: str = Form(...), preview: UploadFile = File(...),
                             site: Site = Depends(current_site), s: Session = Depends(db)):
        data = await preview.read(5 * 1024 * 1024 + 1)
        if len(data) > 5 * 1024 * 1024 or not _is_jpeg(data):
            raise HTTPException(415, "preview must be a JPEG under 5 MB")
        if not camera_id.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(422, "bad camera id")
        cam = s.scalar(select(Camera).where(Camera.site_id == site.id, Camera.camera_id == camera_id))
        if not cam:
            cam = Camera(site_id=site.id, camera_id=camera_id, name="", health={})
            s.add(cam)
        key = f"{site.id}/{camera_id}/preview.jpg"
        storage.put(key, data, "image/jpeg")
        cam.preview_key, cam.preview_at = key, utcnow()
        s.commit()
        return {"ok": True}

    @app.get("/api/v1/ingest/config")
    def ingest_config(site: Site = Depends(current_site), s: Session = Depends(db)):
        """Settings the site computer should apply: only cameras edited in the dashboard."""
        cams = s.scalars(select(Camera).where(Camera.site_id == site.id, Camera.config_version > 0))
        return {"cameras": {c.camera_id: {"version": c.config_version, **(c.config or {})} for c in cams}}

    def camera_out(c: Camera) -> dict:
        from .tuning import RULE_DEFAULTS, effective_rule
        return {"site_id": c.site_id, "camera_id": c.camera_id, "name": c.name,
                "config": c.config or {"rules": {}}, "config_version": c.config_version,
                "site_zones": (c.health or {}).get("zones"),   # what the site computer reports it uses
                "config_updated_by": c.config_updated_by, "config_updated_at": _iso(c.config_updated_at),
                "effective_rules": {r: effective_rule(c.config, r) for r in RULE_DEFAULTS},
                "preview_url": media_url(c.preview_key), "preview_at": _iso(c.preview_at),
                "health": c.health or {}, "last_heartbeat": _iso(c.last_heartbeat)}

    @app.get("/api/v1/cameras/{site_id}/{camera_id}")
    def camera_detail(site_id: str, camera_id: str, s: Session = Depends(db), _: User = Depends(current_user)):
        return camera_out(get_camera(s, site_id, camera_id))

    @app.put("/api/v1/cameras/{site_id}/{camera_id}/config")
    def put_camera_config(site_id: str, camera_id: str, body: dict, s: Session = Depends(db),
                          user: User = Depends(need("admin"))):
        from .models import ConfigChange
        from .tuning import ConfigError, validate_config
        cam = get_camera(s, site_id, camera_id)
        try:
            cfg = validate_config(body)
        except (ConfigError, TypeError, ValueError) as exc:
            raise HTTPException(422, str(exc))
        cam.config = cfg
        cam.config_version = (cam.config_version or 0) + 1
        cam.config_updated_by, cam.config_updated_at = user.email, utcnow()
        s.add(ConfigChange(site_id=site_id, camera_id=camera_id, version=cam.config_version, config=cfg,
                           changed_by=user.email))
        s.commit()
        return camera_out(cam)

    @app.get("/api/v1/cameras/{site_id}/{camera_id}/history")
    def camera_history(site_id: str, camera_id: str, s: Session = Depends(db), _: User = Depends(current_user)):
        from .models import ConfigChange
        rows = s.scalars(select(ConfigChange).where(ConfigChange.site_id == site_id,
                                                    ConfigChange.camera_id == camera_id)
                         .order_by(ConfigChange.version.desc()).limit(50))
        return [{"version": r.version, "changed_by": r.changed_by, "changed_at": _iso(r.changed_at),
                 "zones": len(r.config.get("zones", [])), "config": r.config} for r in rows]

    @app.get("/api/v1/cameras/{site_id}/{camera_id}/heatmap")
    def camera_heatmap(site_id: str, camera_id: str, days: int = Query(default=30, ge=1, le=365),
                       s: Session = Depends(db), _: User = Depends(current_user)):
        """Where on the image events happened: the person's feet (bottom centre of the box)."""
        get_camera(s, site_id, camera_id)
        since = utcnow() - timedelta(days=days)
        pts = []
        for box, label, rule, review in s.execute(
                select(Event.box_norm, Event.label, Event.rule, Event.review).where(
                    Event.site_id == site_id, Event.camera_id == camera_id, Event.occurred_at >= since)):
            if box and len(box) == 4:
                pts.append({"x": round((box[0] + box[2]) / 2, 4), "y": round(box[3], 4), "label": label,
                            "rule": rule, "review": review})
        return {"days": days, "count": len(pts), "points": pts}

    @app.get("/api/v1/advice")
    def advice(days: int = Query(default=30, ge=1, le=365), site: Optional[str] = None,
               s: Session = Depends(db), _: User = Depends(current_user)):
        from .tuning import advise
        since = utcnow() - timedelta(days=days)
        q = select(Event.site_id, Event.camera_id, Event.camera_name, Event.rule, Event.zone, Event.box_norm,
                   Event.review, Event.occurred_at).where(Event.occurred_at >= since)
        if site:
            q = q.where(Event.site_id == site)
        all_cams = list(s.scalars(select(Camera)))
        changed = {(c.site_id, c.camera_id): _aware(c.config_updated_at) for c in all_cams if c.config_updated_at}
        # judge each camera only on events since its settings last changed: older reviews describe
        # settings that no longer apply, and would make the advice repeat itself
        evs = [dict(r._mapping) for r in s.execute(q)]
        evs = [e for e in evs if not changed.get((e["site_id"], e["camera_id"]))
               or _aware(e["occurred_at"]) >= changed[(e["site_id"], e["camera_id"])]]
        cams = {(c.site_id, c.camera_id): c.config for c in all_cams}
        return advise(evs, cams)

    @app.post("/api/v1/cameras/{site_id}/{camera_id}/apply-advice")
    def apply_advice(site_id: str, camera_id: str, body: dict, s: Session = Depends(db),
                     user: User = Depends(need("admin"))):
        from .tuning import merge_patch
        cam = get_camera(s, site_id, camera_id)
        return put_camera_config(site_id, camera_id, merge_patch(cam.config, body.get("patch") or {}), s, user)

    @app.get("/metrics", include_in_schema=False)
    def metrics(authorization: str = Header(default=""), s: Session = Depends(db)):
        """Prometheus text format. Set SAFESIGHT_METRICS_TOKEN to require 'Authorization: Bearer <token>'."""
        tok = os.environ.get("SAFESIGHT_METRICS_TOKEN")
        if tok and authorization.removeprefix("Bearer ").strip() != tok:
            raise HTTPException(401)
        from sqlalchemy import func
        lines = []

        def metric(name, help_, typ, rows):
            lines.append(f"# HELP {name} {help_}")
            lines.append(f"# TYPE {name} {typ}")
            for labels, v in rows:
                lab = ",".join(f'{k}="{str(val)}"' for k, val in labels.items())
                lines.append(f"{name}{{{lab}}} {v}" if lab else f"{name} {v}")

        metric("safesight_events_total", "Events received", "counter",
               [({"site": a, "severity": b}, n) for a, b, n in
                s.execute(select(Event.site_id, Event.severity, func.count()).group_by(Event.site_id, Event.severity))])
        metric("safesight_events_alert_status", "Events by alert status", "gauge",
               [({"status": a}, n) for a, n in s.execute(select(Event.alert_status, func.count())
                                                          .group_by(Event.alert_status))])
        metric("safesight_alerts_total", "Alert messages", "counter",
               [({"channel": a, "status": b}, n) for a, b, n in
                s.execute(select(AlertLog.channel, AlertLog.status, func.count())
                          .group_by(AlertLog.channel, AlertLog.status))])
        now = utcnow()
        cams = list(s.scalars(select(Camera)))
        online = sum(1 for c in cams if c.last_heartbeat and
                     (now - _aware(c.last_heartbeat)).total_seconds() <= settings.camera_offline_after_s)
        metric("safesight_cameras", "Known cameras", "gauge", [({"state": "online"}, online),
                                                                 ({"state": "offline"}, len(cams) - online)])
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    # ------------------------------------------------------------ dashboard (built React app)
    web = Path(web_dir) if web_dir else Path(__file__).resolve().parent.parent / "web" / "dist"
    if web.is_dir():
        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            f = (web / path).resolve()
            if path and web in f.parents and f.is_file():
                return FileResponse(f)
            return FileResponse(web / "index.html")

    return app
