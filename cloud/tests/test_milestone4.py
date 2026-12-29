"""Camera settings from the dashboard, previews, heatmaps, advice, model comparison, metrics."""
import json
import sys
from pathlib import Path

import pytest
from test_cloud import env, event_json, jpeg, upload  # noqa: F401  (fixture and helpers)

from safesight_cloud.tuning import ConfigError, advise, edge_distance, merge_patch, validate_config

ROOT = Path(__file__).resolve().parents[2]
LANE = [[0.6, 0.5], [0.95, 0.5], [0.95, 0.95], [0.6, 0.95]]


def test_validate_config_rules():
    ok = validate_config({"zones": [{"name": "Lane", "polygon": LANE}],
                          "rules": {"ppe": {"min_duration_s": 5, "params": {"required": ["helmet"]}}}})
    assert ok["zones"][0]["kind"] == "restricted" and ok["rules"]["ppe"]["params"]["required"] == ["helmet"]
    bad = [
        {"zones": [{"name": "A", "polygon": [[0, 0], [1, 1]]}]},                   # 2 points
        {"zones": [{"name": "A", "polygon": [[0, 0], [2, 0], [1, 1]]}]},           # outside the image
        {"zones": [{"name": "A", "polygon": [[0, 0], [0.5, 0.5], [1, 1]]}]},       # no area
        {"zones": [{"name": "A", "polygon": LANE}, {"name": "A", "polygon": LANE}]},
        {"rules": {"ppe": {"min_duration_s": 0}}},                                  # below range
        {"rules": {"ppe": {"params": {"required": ["gloves"]}}}},
        {"rules": {"zone": {"source": "rtsp://evil"}}},                             # not editable
        {"rules": {"smoke": {}}},
        {"detector": {}},
    ]
    for b in bad:
        with pytest.raises((ConfigError, ValueError)):
            validate_config(b)


def test_settings_versions_history_and_edge_pull(env):
    c, admin, key = env["client"], env["admin"], {"X-API-Key": env["key"]}
    upload(env, event_json("e1", camera="dock-1"), snapshot=False, clip=False)
    assert c.get("/api/v1/ingest/config", headers=key).json() == {"cameras": {}}     # nothing edited yet
    r = c.put("/api/v1/cameras/wh3/dock-1/config", json={"zones": [{"name": "Lane", "polygon": LANE}]},
              headers=admin)
    assert r.status_code == 200 and r.json()["config_version"] == 1
    assert c.put("/api/v1/cameras/wh3/dock-1/config", json={"zones": [{"name": "x", "polygon": [[0, 0]]}]},
                 headers=admin).status_code == 422
    c.put("/api/v1/cameras/wh3/dock-1/config", json={"zones": [], "rules": {"zone": {"min_duration_s": 2}}},
          headers=admin)
    pulled = c.get("/api/v1/ingest/config", headers=key).json()["cameras"]["dock-1"]
    assert pulled["version"] == 2 and pulled["zones"] == [] and pulled["rules"]["zone"]["min_duration_s"] == 2
    hist = c.get("/api/v1/cameras/wh3/dock-1/history", headers=admin).json()
    assert [h["version"] for h in hist] == [2, 1] and hist[0]["changed_by"] == "admin@x.com"
    detail = c.get("/api/v1/cameras/wh3/dock-1", headers=admin).json()
    assert detail["effective_rules"]["zone"]["min_duration_s"] == 2
    assert detail["effective_rules"]["ppe"]["min_duration_s"] == 3.0             # untouched default
    # reviewers cannot change settings
    c.post("/api/v1/users", json={"email": "r@x.com", "password": "reviewer1", "role": "reviewer"}, headers=admin)
    rt = c.post("/api/v1/auth/login", json={"email": "r@x.com", "password": "reviewer1"}).json()["token"]
    assert c.put("/api/v1/cameras/wh3/dock-1/config", json={"zones": []},
                 headers={"Authorization": f"Bearer {rt}"}).status_code == 403


def test_preview_and_heatmap(env):
    c, admin, key = env["client"], env["admin"], {"X-API-Key": env["key"]}
    r = c.post("/api/v1/ingest/preview", data={"camera_id": "dock-1"},
               files={"preview": ("p.jpg", jpeg(), "image/jpeg")}, headers=key)
    assert r.status_code == 200
    assert c.post("/api/v1/ingest/preview", data={"camera_id": "dock-1"},
                  files={"preview": ("p.jpg", b"nope", "image/jpeg")}, headers=key).status_code == 415
    detail = c.get("/api/v1/cameras/wh3/dock-1", headers=admin).json()
    assert c.get(detail["preview_url"]).content[:3] == b"\xff\xd8\xff"
    for i in range(3):
        upload(env, event_json(f"h{i}", camera="dock-1"), snapshot=False, clip=False)
    hm = c.get("/api/v1/cameras/wh3/dock-1/heatmap", headers=admin).json()
    assert hm["count"] == 3 and hm["points"][0]["x"] == 0.2 and hm["points"][0]["y"] == 0.6   # feet of box_norm


def test_advice_and_one_click_apply(env):
    c, admin = env["client"], env["admin"]
    for i in range(6):                                  # PPE alarms on people far away, mostly wrong
        ev = event_json(f"p{i}")
        ev["box_norm"] = [0.4, 0.3, 0.43, 0.4]          # 10% of the frame tall
        upload(env, ev, snapshot=False, clip=False)
        c.put(f"/api/v1/events/p{i}/review", json={"verdict": "false_alarm" if i < 5 else "true_alarm"}, headers=admin)
    adv = c.get("/api/v1/advice", headers=admin).json()
    a = next(x for x in adv if x["rule"] == "ppe")
    assert a["level"] == "high" and a["precision"] == pytest.approx(1 / 6, abs=0.01)
    assert a["patch"] == {"rules": {"ppe": {"params": {"min_person_height_px": 100}}}}
    r = c.post("/api/v1/cameras/wh3/cam1/apply-advice", json={"patch": a["patch"]}, headers=admin)
    assert r.json()["effective_rules"]["ppe"]["params"]["min_person_height_px"] == 100
    # after the change, old reviews no longer count: no repeated advice for the same problem
    assert not [x for x in c.get("/api/v1/advice", headers=admin).json() if x["camera_id"] == "cam1"]
    # the camera's zones were never edited in the dashboard: the site must keep its own zones
    assert "zones" not in c.get("/api/v1/ingest/config", headers={"X-API-Key": env["key"]}).json()["cameras"]["cam1"]


def test_zone_advice_spots_edge_problems():
    events = [{"site_id": "s", "camera_id": "c", "camera_name": "C", "rule": "zone", "zone": "Lane",
               "box_norm": [0.55, 0.3, 0.65, 0.51], "review": "false_alarm"} for _ in range(5)]
    adv = advise(events, {("s", "c"): {"zones": [{"name": "Lane", "polygon": LANE}]}})
    assert adv[0]["patch"] is None and "zone edge" in adv[0]["message"]
    assert edge_distance((0.6, 0.7), LANE) == pytest.approx(0.0)
    assert "zones" not in merge_patch(None, {"rules": {"fall": {"min_duration_s": 4}}})
    assert merge_patch({"zones": [1], "rules": {"ppe": {"params": {"required": ["vest"]}}}},
                       {"rules": {"ppe": {"params": {"min_person_height_px": 90}}}}) == \
        {"zones": [1], "rules": {"ppe": {"params": {"required": ["vest"], "min_person_height_px": 90}}}}


def test_stats_by_model_and_metrics(env):
    c, admin = env["client"], env["admin"]
    for i, model in enumerate(["ppe_v1", "ppe_v1", "ppe_v2"]):
        ev = event_json(f"m{i}")
        ev["model"] = model
        upload(env, ev, snapshot=False, clip=False)
    c.put("/api/v1/events/m0/review", json={"verdict": "false_alarm"}, headers=admin)
    c.put("/api/v1/events/m2/review", json={"verdict": "true_alarm"}, headers=admin)
    by = {m["model"]: m for m in c.get("/api/v1/stats", headers=admin).json()["by_model"]}
    assert by["ppe_v1"]["precision"] == 0.0 and by["ppe_v2"]["precision"] == 1.0
    m = c.get("/metrics").text
    assert 'safesight_events_total{site="wh3",severity="medium"} 3' in m and "safesight_cameras" in m


def test_dashboard_zone_reaches_the_edge_and_changes_alarms(env, tmp_path):
    """Draw a zone in the dashboard -> the site computer pulls it -> the zone rule uses it."""
    sys.path.insert(0, str(ROOT / "edge"))
    import yaml
    from safesight_edge.site import SiteRunner, load_site
    from safesight_edge.synthetic import generate
    from safesight_edge.uploader import Uploader

    info = generate(tmp_path / "data")
    (tmp_path / "cam.yaml").write_text(yaml.safe_dump({
        "id": "dock-1", "name": "Dock", "source": info["video"], "out_dir": str(tmp_path / "out"),
        "detector": {"kind": "scripted", "truth_path": info["truth"]}}))        # no zones locally
    (tmp_path / "site.yaml").write_text(yaml.safe_dump({"site": "t", "cameras": ["cam.yaml"]}))
    runner = SiteRunner(load_site(tmp_path / "site.yaml"))
    runner.uploader = Uploader(tmp_path / "out", "http://testserver", env["key"], client=env["client"])
    import threading
    runner._cfg_lock, runner._pending_cfg = threading.Lock(), {}

    c, admin = env["client"], env["admin"]
    upload(env, event_json("seed", camera="dock-1"), snapshot=False, clip=False)          # camera known
    c.put("/api/v1/cameras/wh3/dock-1/config", json={"zones": [{"name": "Lane", "polygon": LANE}]}, headers=admin)
    assert runner.sync_config() == 1
    pipe = runner.pipelines["dock-1"]
    assert pipe.config_version == 1 and [z.name for z in pipe.cam.zones] == ["Lane"]
    assert any(r.name == "zone" for r in pipe.rules)
    cached = json.loads((tmp_path / "out" / "_config" / "dock-1.json").read_text())
    assert cached["version"] == 1                                                         # survives a restart
    assert runner.sync_config() == 0                                                      # nothing new
    # rule-only settings keep the site's own zones (no "zones" key means: do not touch)
    c.put("/api/v1/cameras/wh3/dock-1/config", json={"rules": {"zone": {"min_duration_s": 3}}}, headers=admin)
    assert runner.sync_config() == 1
    assert [z.name for z in pipe.cam.zones] == [] and pipe.cam.rules["zone"].min_duration_s == 3  # base had none
    c.put("/api/v1/cameras/wh3/dock-1/config", json={"zones": [{"name": "Lane", "polygon": LANE}]}, headers=admin)
    runner.sync_config()
    # a fresh runner (restart, no network) applies the cached settings
    runner2 = SiteRunner(load_site(tmp_path / "site.yaml"))
    runner2.load_cached_config()
    assert [z.name for z in runner2.pipelines["dock-1"].cam.zones] == ["Lane"]


def test_export_reviews_for_labelling(env, tmp_path):
    from safesight_cloud.export import export_reviews
    c, admin = env["client"], env["admin"]
    files = {"snapshot": ("s.jpg", jpeg(), "image/jpeg"), "frame": ("f.jpg", jpeg(), "image/jpeg")}
    for eid, verdict in (("x1", "false_alarm"), ("x2", "true_alarm"), ("x3", None)):
        c.post("/api/v1/ingest/events", data={"event": json.dumps(event_json(eid))}, files=files,
               headers={"X-API-Key": env["key"]})
        if verdict:
            c.put(f"/api/v1/events/{eid}/review", json={"verdict": verdict, "note": "shadow"}, headers=admin)
    with env["app"].state.sessionmaker() as s:
        r = export_reviews(s, env["app"].state.storage, tmp_path / "exp")
    assert r["images"] == 2 and r["false_alarm"] == 1                 # unreviewed events are not exported
    assert (tmp_path / "exp/labels/x1.txt").read_text().startswith("0 0.200000 0.350000 0.200000 0.500000")
    assert "person" in (tmp_path / "exp/data.yaml").read_text()
    assert "shadow" in (tmp_path / "exp/review.csv").read_text()
    # the export can go straight into the dataset converter once labelled (here: as is)
    sys.path.insert(0, str(ROOT / "ml"))
    import shutil

    from prepare_dataset import DEFAULT_MAP, convert
    shutil.copytree(tmp_path / "exp/images", tmp_path / "yolo/train/images")
    shutil.copytree(tmp_path / "exp/labels", tmp_path / "yolo/train/labels")
    shutil.copy(tmp_path / "exp/data.yaml", tmp_path / "yolo/data.yaml")
    stats = convert([tmp_path / "yolo"], tmp_path / "coco", DEFAULT_MAP)
    assert stats["train"]["images"] == 2 and stats["train"]["per_class"]["person"] == 2
