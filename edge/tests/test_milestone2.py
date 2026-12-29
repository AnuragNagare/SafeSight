"""Pose geometry, posture rule, multi-model detector, labeller, site runner."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from safesight_edge.config import ConfigError, RuleConfig, parse_camera
from safesight_edge.detectors.multi import MultiDetector
from safesight_edge.labeler import EventLabeler
from safesight_edge.pose import (
    K,
    crop_params,
    decode_simcc,
    head_box_from_keypoints,
    hip_height,
    knee_angle,
    torso_angle,
)
from safesight_edge.rules import FallRule, PostureRule
from safesight_edge.types import Detection, Track


def skeleton(torso_deg=0.0, knee_bend_deg=0.0, x=100.0, y=300.0, h=200.0):
    """17 keypoints of a person: hips at (x, y), torso tilted by torso_deg towards +x."""
    kp = np.zeros((17, 3), np.float32)
    kp[:, 2] = 0.9
    a = np.radians(torso_deg)
    torso = 0.35 * h
    sx, sy = x + np.sin(a) * torso, y - np.cos(a) * torso
    for side, dx in (("left", -10), ("right", 10)):
        kp[K[f"{side}_hip"]] = (x + dx, y, 0.9)
        kp[K[f"{side}_shoulder"]] = (sx + dx, sy, 0.9)
        b = np.radians(knee_bend_deg)
        kx, ky = x + dx, y + 0.25 * h
        kp[K[f"{side}_knee"]] = (kx, ky, 0.9)
        kp[K[f"{side}_ankle"]] = (kx - np.sin(b) * 0.25 * h, ky + np.cos(b) * 0.25 * h, 0.9)
    hx, hy = x + np.sin(a) * (torso + 25), y - np.cos(a) * (torso + 25)
    for name, (dx, dy) in {"nose": (0, 0), "left_eye": (-4, -4), "right_eye": (4, -4),
                           "left_ear": (-8, 0), "right_ear": (8, 0)}.items():
        kp[K[name]] = (hx + dx, hy + dy, 0.9)
    return kp


def lying(deg=85.0, x=100.0, y=300.0, h=200.0):
    """A person whose whole body is rotated by deg around the hips (90 = flat on the ground)."""
    kp = skeleton(0, 0, x, y, h)
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    d = kp[:, :2] - (x, y)
    kp[:, 0] = x + d[:, 0] * c - d[:, 1] * s
    kp[:, 1] = y + d[:, 0] * s + d[:, 1] * c
    return kp


def squat(torso_deg=70.0, x=100.0, y=300.0, h=200.0):
    """Squatting to work at ground level: thighs forward and level, shins upright, torso tilted."""
    kp = skeleton(torso_deg, 0, x, y, h)
    for side, dx in (("left", -10), ("right", 10)):
        kp[K[f"{side}_knee"]] = (x + dx + 0.22 * h, y + 0.04 * h, 0.9)
        kp[K[f"{side}_ankle"]] = (x + dx + 0.22 * h, y + 0.29 * h, 0.9)
    return kp


def track_with(kp, tid=1, t=0.0, box=(60, 60, 140, 360)):
    tr = Track(id=tid, box=np.array(box, np.float32), score=0.9, confirmed=True)
    tr.keypoints, tr.keypoints_t = kp, t
    return tr


# ---------------------------------------------------------------- pose geometry
def test_angles():
    assert torso_angle(skeleton(0)) == pytest.approx(0, abs=1)
    assert torso_angle(skeleton(70)) == pytest.approx(70, abs=1)
    assert knee_angle(skeleton(0, 0), "left") == pytest.approx(180, abs=1)
    assert knee_angle(skeleton(0, 60), "left") == pytest.approx(120, abs=1)
    low = skeleton(0)
    low[K["left_hip"], 2] = low[K["right_hip"], 2] = 0.1
    assert torso_angle(low) is None                     # hips not visible: no answer


def test_head_box_covers_face_points():
    kp = skeleton(0)
    x1, y1, x2, y2 = head_box_from_keypoints(kp)
    face = kp[[K["nose"], K["left_ear"], K["right_ear"]], :2]
    assert (face[:, 0] > x1).all() and (face[:, 0] < x2).all()
    assert (face[:, 1] > y1).all() and (face[:, 1] < y2).all()


def test_simcc_decode_and_crop_aspect():
    sx = np.zeros((1, 17, 384), np.float32)
    sy = np.zeros((1, 17, 512), np.float32)
    sx[0, :, 100] = 0.8
    sy[0, :, 300] = 0.6
    kp = decode_simcc(sx, sy)
    assert kp[0, 0, 0] == 50 and kp[0, 0, 1] == 150 and kp[0, 0, 2] == pytest.approx(0.6)
    cx, cy, w, h = crop_params([0, 0, 40, 200], 192, 256)
    assert w / h == pytest.approx(192 / 256) and h == pytest.approx(250)


# ---------------------------------------------------------------- rules with pose
def test_posture_rule_flags_stoop_not_squat():
    cfg = RuleConfig(min_duration_s=1.0, vote_ratio=0.7, cooldown_s=60,
                     params={"back_deg": 50, "straight_knee_deg": 150})
    stoop, squat = PostureRule(cfg), PostureRule(cfg)
    hits_stoop, hits_squat = [], []
    for i in range(20):
        t = i / 10
        hits_stoop += stoop.evaluate([track_with(skeleton(65, 5), t=t)], t, (640, 480))
        hits_squat += squat.evaluate([track_with(skeleton(65, 80), t=t)], t, (640, 480))
    assert [h.label for h in hits_stoop] == ["unsafe_bend"]
    assert hits_squat == []                             # bent knees: the safe way to lift


def run_fall(later_kp):
    """Upright for 1 s, then `later_kp` for 3 s; the box stays tall: only pose decides."""
    rule = FallRule(RuleConfig(min_duration_s=1.0, vote_ratio=0.8, cooldown_s=60, params={}))
    tr = track_with(skeleton(0))
    hits = []
    for i in range(40):
        t = i / 10
        tr.keypoints, tr.keypoints_t = (skeleton(0) if i < 10 else later_kp), t
        hits += rule.evaluate([tr], t, (640, 480))
    return [h.label for h in hits]


def test_fall_rule_uses_pose():
    assert run_fall(lying(85)) == ["fall"]
    assert run_fall(lying(-80)) == ["fall"]                  # falling the other way


def test_bending_kneeling_or_squatting_is_not_a_fall():
    assert hip_height(lying(85)) < 0.2 and hip_height(lying(-80)) < 0.2
    for kp in (skeleton(85), skeleton(75, knee_bend_deg=85), squat(70)):
        assert hip_height(kp) > 0.3
    assert run_fall(skeleton(85)) == []                      # bent over, legs straight
    assert run_fall(skeleton(75, knee_bend_deg=85)) == []    # kneeling, leaning forward (tying rebar)
    assert run_fall(squat(70)) == []                         # squatting to smooth concrete


def test_fall_without_visible_legs_falls_back_to_box_shape():
    kp = lying(85)
    for n in ("left_knee", "right_knee", "left_ankle", "right_ankle"):
        kp[K[n], 2] = 0.0                                    # legs hidden behind something
    assert hip_height(kp) is None
    assert run_fall(kp) == []                                # tall box: not enough evidence


# ---------------------------------------------------------------- detectors and config
class Fixed:
    def __init__(self, dets, version):
        self.dets, self.version = dets, version

    def detect(self, image, i):
        return list(self.dets)


def test_multi_detector_merges():
    a = Fixed([Detection(np.zeros(4, np.float32), 0.9, "person")], "a")
    b = Fixed([Detection(np.zeros(4, np.float32), 0.8, "helmet")], "b")
    m = MultiDetector([a, b])
    assert [d.label for d in m.detect(None, 0)] == ["person", "helmet"] and m.version == "a+b"


def test_multi_config_parses_and_resolves_paths(tmp_path):
    cam = parse_camera({"id": "c", "name": "c", "source": "0", "detector": {
        "kind": "multi", "models": [
            {"kind": "onnx-yolox", "model_path": "m/person.onnx", "classes": "coco", "keep": ["person"]},
            {"kind": "onnx-yolox", "model_path": "m/ppe.onnx", "classes": ["person", "helmet"],
             "keep": ["helmet"]}]}}, base_dir=tmp_path)
    assert cam.detector.models[0].model_path == str((tmp_path / "m/person.onnx").resolve())
    assert cam.detector.models[1].keep == ["helmet"]
    with pytest.raises(ConfigError):
        parse_camera({"id": "c", "name": "c", "source": "0", "detector": {"kind": "multi"}})


# ---------------------------------------------------------------- labeller
def test_labeler_state(tmp_path):
    lab = EventLabeler(["no_helmet", "fall"])
    lab.start(5.0)
    lab.select(1)
    assert not lab.end(6.0)                             # no open "fall" event
    lab.start(9.0)
    lab.end(12.0)
    lab.select(0)
    lab.end(8.0)
    lab.save(tmp_path / "e.json", "v.mp4")
    out = json.loads((tmp_path / "e.json").read_text())
    assert [(e["label"], e["window_s"]) for e in out] == [("no_helmet", [5.0, 8.0]), ("fall", [9.0, 12.0])]


# ---------------------------------------------------------------- site runner
def test_site_runs_two_cameras_with_shared_model(tmp_path):
    from safesight_edge.site import SiteRunner, load_site
    from safesight_edge.synthetic import ZONE, ZONE_NAME, generate
    info = generate(tmp_path / "data")
    for i in (1, 2):
        (tmp_path / f"cam{i}.yaml").write_text(yaml.safe_dump({
            "id": f"cam{i}", "name": f"cam {i}", "source": info["video"], "out_dir": str(tmp_path / "out"),
            "detector": {"kind": "scripted", "truth_path": info["truth"]},
            "zones": [{"name": ZONE_NAME, "polygon": ZONE}]}))
    (tmp_path / "site.yaml").write_text(yaml.safe_dump({"site": "test", "cameras": ["cam1.yaml", "cam2.yaml"],
                                                        "max_seconds": 8}))
    runner = SiteRunner(load_site(tmp_path / "site.yaml"))
    assert len(runner.shared) == 1                      # one detector for both cameras
    report = runner.run()
    assert report["cameras"] == 2
    for c in report["per_camera"].values():
        assert c["frames_processed"] > 50 and c["error"] is None
    assert Path(tmp_path / "out" / "site_report.json").exists()
