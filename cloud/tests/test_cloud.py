import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from safesight_cloud import security
from safesight_cloud.alerts import Dispatcher, LogChannel, TelegramChannel, WhatsAppChannel
from safesight_cloud.api import create_app
from safesight_cloud.media import apply_retention, make_clips_playable
from safesight_cloud.models import AlertLog, Event, User
from safesight_cloud.settings import Settings

ROOT = Path(__file__).resolve().parents[2]


def jpeg() -> bytes:
    return cv2.imencode(".jpg", np.full((60, 80, 3), 128, np.uint8))[1].tobytes()


def mp4(path: Path) -> bytes:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for i in range(10):
        w.write(np.full((48, 64, 3), i * 20, np.uint8))
    w.release()
    return path.read_bytes()


def event_json(eid="e1", camera="cam1", label="no_helmet", rule="ppe", severity="medium", when=None):
    when = when or datetime.now(timezone.utc)
    return {"id": eid, "schema_version": 1, "camera_id": camera, "camera_name": f"Camera {camera}",
            "rule": rule, "label": label, "severity": severity, "track_id": 3, "started_at_s": 1.0,
            "fired_at_s": 4.0, "duration_s": 3.0, "occurred_at": when.isoformat(timespec="seconds"),
            "confidence": 0.8, "box_norm": [0.1, 0.1, 0.3, 0.6], "zone": None, "model": "test",
            "snapshot": f"{eid}.jpg", "clip": f"{eid}.mp4", "status": "ready"}


@pytest.fixture()
def env(tmp_path):
    # SAFESIGHT_TEST_DATABASE_URL=postgresql+psycopg://... runs the same tests on PostgreSQL
    url = os.environ.get("SAFESIGHT_TEST_DATABASE_URL", f"sqlite:///{tmp_path}/t.db")
    if not url.startswith("sqlite"):
        from safesight_cloud.db import make_engine
        from safesight_cloud.models import Base
        eng = make_engine(url)
        Base.metadata.drop_all(eng)
        eng.dispose()
    settings = Settings(database_url=url, storage_dir=str(tmp_path / "media"),
                        secret_key="test-secret", public_url="https://ss.test", alert_group_window_s=60,
                        alert_max_per_camera_hour=3, alert_max_age_s=600)
    app = create_app(settings, web_dir=str(tmp_path / "noweb"))
    client = TestClient(app)
    with app.state.sessionmaker() as s:
        s.add(User(email="admin@x.com", name="A", password_hash=security.hash_password("adminpass1"), role="admin"))
        s.commit()
    tok = client.post("/api/v1/auth/login", json={"email": "admin@x.com", "password": "adminpass1"}).json()["token"]
    admin = {"Authorization": f"Bearer {tok}"}
    r = client.post("/api/v1/sites", json={"id": "wh3", "name": "Warehouse 3"}, headers=admin)
    key = r.json()["api_key"]
    return {"app": app, "client": client, "admin": admin, "key": key, "tmp": tmp_path, "settings": settings}


def upload(env, ev, snapshot=True, clip=True, key=None):
    files = {}
    if snapshot:
        files["snapshot"] = ("s.jpg", jpeg(), "image/jpeg")
    if clip:
        files["clip"] = ("c.mp4", mp4(env["tmp"] / f"{ev['id']}.mp4"), "video/mp4")
    return env["client"].post("/api/v1/ingest/events", data={"event": json.dumps(ev)}, files=files or None,
                              headers={"X-API-Key": key or env["key"]})


# ---------------------------------------------------------------- security
def test_password_and_tokens():
    h = security.hash_password("correct horse")
    assert security.verify_password("correct horse", h) and not security.verify_password("wrong", h)
    t = security.make_token("k", 7, 60)
    assert security.read_token("k", t) == 7
    assert security.read_token("other", t) is None
    assert security.read_token("k", security.make_token("k", 7, -1)) is None
    q = security.sign_media("k", "a/b.jpg", 60)
    exp, sig = q.split("&")
    assert security.check_media("k", "a/b.jpg", int(exp[4:]), sig[4:])
    assert not security.check_media("k", "a/OTHER.jpg", int(exp[4:]), sig[4:])


# ---------------------------------------------------------------- API
def test_auth_required_and_roles(env):
    c = env["client"]
    assert c.get("/api/v1/events").status_code == 401
    assert c.post("/api/v1/auth/login", json={"email": "admin@x.com", "password": "nope"}).status_code == 401
    c.post("/api/v1/users", json={"email": "v@x.com", "password": "viewerpass", "role": "viewer"}, headers=env["admin"])
    vt = c.post("/api/v1/auth/login", json={"email": "v@x.com", "password": "viewerpass"}).json()["token"]
    viewer = {"Authorization": f"Bearer {vt}"}
    upload(env, event_json("e1"))
    assert c.get("/api/v1/events", headers=viewer).status_code == 200
    assert c.put("/api/v1/events/e1/review", json={"verdict": "false_alarm"}, headers=viewer).status_code == 403
    assert c.post("/api/v1/sites", json={"id": "x1", "name": "x"}, headers=viewer).status_code == 403


def test_ingest_idempotent_and_validated(env):
    assert upload(env, event_json("e1")).json()["status"] == "created"
    assert upload(env, event_json("e1")).json()["status"] == "duplicate"      # safe retries
    assert upload(env, event_json("e2"), key="ssk_wrong").status_code == 401
    bad = event_json("e3")
    bad["schema_version"] = 99
    assert upload(env, bad).status_code == 422
    r = env["client"].post("/api/v1/ingest/events", data={"event": json.dumps(event_json("e4"))},
                           files={"snapshot": ("s.jpg", b"not a jpeg at all", "image/jpeg")},
                           headers={"X-API-Key": env["key"]})
    assert r.status_code == 415
    sneaky = event_json("../../etc")
    assert upload(env, sneaky).status_code == 422                             # ids cannot touch paths
    # another site cannot overwrite this site's event
    r = env["client"].post("/api/v1/sites", json={"id": "other", "name": "O"}, headers=env["admin"])
    assert upload(env, event_json("e1"), key=r.json()["api_key"]).status_code == 409


def test_list_filter_review_and_media(env):
    c, admin = env["client"], env["admin"]
    upload(env, event_json("e1", label="no_helmet"))
    upload(env, event_json("e2", label="fall", rule="fall", severity="critical"))
    evs = c.get("/api/v1/events", headers=admin).json()["events"]
    assert {e["id"] for e in evs} == {"e1", "e2"}
    assert [e["id"] for e in c.get("/api/v1/events?rule=fall", headers=admin).json()["events"]] == ["e2"]
    r = c.put("/api/v1/events/e1/review", json={"verdict": "false_alarm", "note": "shadow"}, headers=admin)
    assert r.json()["review"] == "false_alarm" and r.json()["reviewed_by"] == "admin@x.com"
    assert [e["id"] for e in c.get("/api/v1/events?review=unreviewed", headers=admin).json()["events"]] == ["e2"]

    full = c.get("/api/v1/events/e2", headers=admin).json()
    snap = c.get(full["snapshot_url"])
    assert snap.status_code == 200 and snap.content[:3] == b"\xff\xd8\xff"
    part = c.get(full["clip_url"], headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    assert c.get(full["clip_url"].replace("sig=", "sig=x")).status_code == 403


def test_pagination(env):
    base = datetime.now(timezone.utc)
    for i in range(5):                                   # p1 and p2 share a timestamp: the cursor must not skip one
        upload(env, event_json(f"p{i}", when=base - timedelta(minutes=min(i, 1) if i < 3 else i)),
               snapshot=False, clip=False)
    c, admin = env["client"], env["admin"]
    page1 = c.get("/api/v1/events?limit=2", headers=admin).json()
    page2 = c.get("/api/v1/events", params={"limit": 2, "cursor": page1["next_cursor"]}, headers=admin).json()
    raw = c.get(f"/api/v1/events?limit=2&cursor={page1['next_cursor']}", headers=admin).json()  # unencoded
    assert [e["id"] for e in raw["events"]] == ["p1", "p3"]
    assert [e["id"] for e in page1["events"]] == ["p0", "p2"]      # same time: higher id first
    assert [e["id"] for e in page2["events"]] == ["p1", "p3"]


def test_stats_and_cameras(env):
    c, admin = env["client"], env["admin"]
    for i, cam in enumerate(["cam1", "cam1", "cam2"]):
        upload(env, event_json(f"s{i}", camera=cam), snapshot=False, clip=False)
    c.put("/api/v1/events/s0/review", json={"verdict": "true_alarm"}, headers=admin)
    c.put("/api/v1/events/s1/review", json={"verdict": "false_alarm"}, headers=admin)
    st = c.get("/api/v1/stats?days=7", headers=admin).json()
    assert st["total"] == 3 and st["reviewed"] == 2 and st["precision"] == 0.5
    cam1 = next(x for x in st["by_camera"] if x["camera_id"] == "cam1")
    assert cam1["precision"] == 0.5 and cam1["unreviewed"] == 0
    assert sum(d["medium"] for d in st["per_day"]) == 3

    c.post("/api/v1/ingest/heartbeat", json={"cameras": [{"id": "cam1", "name": "Dock", "processed_fps": 9.5}]},
           headers={"X-API-Key": env["key"]})
    cams = {x["camera_id"]: x for x in c.get("/api/v1/cameras", headers=admin).json()}
    assert cams["cam1"]["online"] and cams["cam1"]["health"]["processed_fps"] == 9.5
    assert not cams["cam2"]["online"]                        # known from events, never sent a heartbeat


# ---------------------------------------------------------------- alerts
def make_dispatcher(env, routes):
    c = env["client"]
    c.patch("/api/v1/sites/wh3", json={"alert_routes": routes}, headers=env["admin"])
    log_ch = LogChannel()
    d = Dispatcher(env["settings"], env["app"].state.storage, {"log": log_ch})
    return d, log_ch


def run(env, d, now=None):
    with env["app"].state.sessionmaker() as s:
        return d.run_once(s, now=now)


def statuses(env):
    with env["app"].state.sessionmaker() as s:
        return {e.id: e.alert_status for e in s.query(Event)}


def test_alert_routing_grouping_and_summary(env):
    d, ch = make_dispatcher(env, [{"channel": "log", "to": "ops", "min_severity": "medium"}])
    now = datetime.now(timezone.utc)
    upload(env, event_json("a1", when=now))
    upload(env, event_json("a2", when=now + timedelta(seconds=5)), snapshot=False, clip=False)
    run(env, d, now + timedelta(seconds=6))
    assert len(ch.sent) == 1 and ch.sent[0]["photo"] and "No helmet" in ch.sent[0]["text"]
    assert "https://ss.test/#/events/a1" in ch.sent[0]["text"]
    assert statuses(env) == {"a1": "sent", "a2": "grouped"}
    run(env, d, now + timedelta(seconds=30))                 # window still open: nothing new
    assert len(ch.sent) == 1
    with env["app"].state.sessionmaker() as s:                # make the first alert look old
        for a in s.query(AlertLog):
            a.created_at = now - timedelta(minutes=5)
        s.commit()
    run(env, d, now + timedelta(seconds=70))
    assert len(ch.sent) == 2 and "1 more: No helmet" in ch.sent[1]["text"]
    assert statuses(env)["a2"] == "sent"


def test_alert_severity_filter_rate_limit_and_critical(env):
    d, ch = make_dispatcher(env, [{"channel": "log", "to": "ops", "min_severity": "high"}])
    now = datetime.now(timezone.utc)
    upload(env, event_json("low1", severity="medium"), snapshot=False, clip=False)
    run(env, d, now)
    assert ch.sent == [] and statuses(env)["low1"] == "sent"   # handled: nobody wants medium
    with env["app"].state.sessionmaker() as s:                 # pretend 3 alerts already went out this hour
        for i in range(3):
            s.add(AlertLog(site_id="wh3", channel="log", to="ops", group_key=f"wh3/cam1/x{i}", status="sent",
                           created_at=now - timedelta(minutes=10)))
        s.commit()
    upload(env, event_json("z1", label="zone_intrusion:Lane", rule="zone", severity="high"), snapshot=False, clip=False)
    upload(env, event_json("f1", label="fall", rule="fall", severity="critical"), snapshot=False, clip=False)
    run(env, d, now)
    st = statuses(env)
    assert st["z1"] == "suppressed" and st["f1"] == "sent"     # falls always go through
    assert any("Person down" in m["text"] for m in ch.sent)


def test_late_uploads_get_one_summary(env):
    d, ch = make_dispatcher(env, [{"channel": "log", "to": "ops", "min_severity": "medium"}])
    old = datetime.now(timezone.utc) - timedelta(hours=3)
    for i in range(4):
        upload(env, event_json(f"old{i}", when=old + timedelta(minutes=i)), snapshot=False, clip=False)
    run(env, d)
    assert len(ch.sent) == 1 and ch.sent[0]["text"].startswith("[LATE] 4 events")
    assert set(statuses(env).values()) == {"late_sent"}


def test_failing_channel_is_retried_then_given_up(env):
    class Broken:
        name = "log"

        def send(self, *a, **k):
            raise RuntimeError("network down")

    env["client"].patch("/api/v1/sites/wh3", json={"alert_routes": [{"channel": "log", "to": "ops",
                                                                      "min_severity": "low"}]}, headers=env["admin"])
    d = Dispatcher(env["settings"], env["app"].state.storage, {"log": Broken()})
    upload(env, event_json("r1"), snapshot=False, clip=False)
    for _ in range(3):
        run(env, d)
    assert statuses(env)["r1"] == "failed"
    with env["app"].state.sessionmaker() as s:
        assert s.query(AlertLog).filter_by(status="failed").count() == 3


def test_telegram_and_whatsapp_payloads():
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    TelegramChannel("TOKEN", client).send("123", "hello", photo=b"\xff\xd8\xffjpeg")
    assert seen[-1].url.path == "/botTOKEN/sendPhoto" and b"hello" in seen[-1].content
    TelegramChannel("TOKEN", client).send("123", "text only")
    assert seen[-1].url.path == "/botTOKEN/sendMessage"
    wa = WhatsAppChannel("WT", "PID", template="safety_alert", client=client)
    wa.send("+911234", "x", params=["Fall", "Dock", "now", "url"])
    body = json.loads(seen[-1].content)
    assert seen[-1].url.path == "/v21.0/PID/messages" and body["to"] == "911234"
    assert body["template"]["name"] == "safety_alert" and len(body["template"]["components"][0]["parameters"]) == 4
    assert seen[-1].headers["authorization"] == "Bearer WT"

    blocked = httpx.Response(403, json={"ok": False, "description": "bot blocked"})
    fail = httpx.Client(transport=httpx.MockTransport(lambda r: blocked))
    with pytest.raises(RuntimeError, match="bot blocked"):
        TelegramChannel("T", fail).send("1", "x")


# ---------------------------------------------------------------- media jobs
@pytest.mark.skipif(not __import__("shutil").which("ffmpeg"), reason="ffmpeg not installed")
def test_clips_are_made_browser_playable(env):
    upload(env, event_json("v1"))
    with env["app"].state.sessionmaker() as s:
        assert make_clips_playable(s, env["app"].state.storage) == 1
    full = env["client"].get("/api/v1/events/v1", headers=env["admin"]).json()
    assert full["clip_playable"]
    from safesight_cloud.media import video_codec
    p = env["tmp"] / "check.mp4"
    p.write_bytes(env["client"].get(full["clip_url"]).content)
    assert video_codec(p) == "h264"


def test_retention_removes_old_media_keeps_records(env):
    upload(env, event_json("old", when=datetime.now(timezone.utc) - timedelta(days=40)))
    upload(env, event_json("new"))
    with env["app"].state.sessionmaker() as s:
        assert apply_retention(s, env["app"].state.storage, days=30) == 1
    old = env["client"].get("/api/v1/events/old", headers=env["admin"]).json()
    assert old["media_deleted"] and old["clip_url"] is None
    assert env["client"].get("/api/v1/events/new", headers=env["admin"]).json()["clip_url"]


# ---------------------------------------------------------------- edge uploader -> cloud, end to end
def test_edge_uploader_end_to_end(env, tmp_path):
    sys.path.insert(0, str(ROOT / "edge"))
    from safesight_edge.uploader import AuthError, Uploader

    outbox = tmp_path / "outbox"
    folder = outbox / "cam1" / "20261222"
    folder.mkdir(parents=True)
    for eid in ("u1", "u2"):
        ev = event_json(eid)
        (folder / f"{eid}.json").write_text(json.dumps(ev))
        (folder / f"{eid}.jpg").write_bytes(jpeg())
        (folder / f"{eid}.mp4").write_bytes(mp4(tmp_path / f"{eid}_src.mp4"))
    rec = event_json("u3")
    rec["status"] = "recording"                             # clip not finished: must wait
    (folder / "u3.json").write_text(json.dumps(rec))

    up = Uploader(outbox, "http://testserver", env["key"], client=env["client"])
    assert up.run_once() == {"uploaded": 2}
    assert (folder / "u1.uploaded").exists() and json.loads((folder / "u1.json").read_text())["status"] == "uploaded"
    assert up.run_once() == {}                              # nothing left (u3 still recording)
    evs = env["client"].get("/api/v1/events", headers=env["admin"]).json()["events"]
    assert {e["id"] for e in evs} == {"u1", "u2"}

    assert up.heartbeat([{"id": "cam1", "name": "Dock", "processed_fps": 10}], "0.3.0", "edge-pc")
    with pytest.raises(AuthError):
        Uploader(outbox, "http://testserver", "ssk_bad", client=env["client"]).heartbeat([], "", "")

    # cloud down: the event waits and is retried later, nothing is lost
    rec["status"] = "ready"
    (folder / "u3.json").write_text(json.dumps(rec))
    down = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    up2 = Uploader(outbox, "http://testserver", env["key"], client=down)
    assert up2.run_once() == {"retry": 1} and not (folder / "u3.uploaded").exists()
    assert Uploader(outbox, "http://testserver", env["key"], client=env["client"]).run_once() == {"uploaded": 1}
