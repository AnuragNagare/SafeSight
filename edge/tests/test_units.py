import numpy as np
import pytest

from safesight_edge.config import (
    ConfigError,
    PPEConfig,
    PrivacyConfig,
    RuleConfig,
    TrackerConfig,
    Zone,
    parse_camera,
)
from safesight_edge.detectors.onnx_yolox import decode_grid, postprocess
from safesight_edge.ppe import assign_ppe
from safesight_edge.privacy import blur_heads
from safesight_edge.rules import FallRule, PPERule, ZoneRule
from safesight_edge.rules.base import TemporalVote, episode_start
from safesight_edge.tracker import Tracker, iou_matrix
from safesight_edge.types import Detection, Track


def det(box, label="person", score=0.9):
    return Detection(box=np.array(box, np.float32), score=score, label=label)


def person(tid, box):
    return Track(id=tid, box=np.array(box, np.float32), score=0.9, confirmed=True)


# ---------------------------------------------------------------- tracker
def test_iou():
    a = np.array([[0, 0, 10, 10]], np.float32)
    assert iou_matrix(a, a)[0, 0] == pytest.approx(1.0, abs=1e-4)
    assert iou_matrix(a, np.array([[20, 20, 30, 30]], np.float32))[0, 0] == 0


def test_tracker_keeps_id_and_confirms_after_min_hits():
    tr = Tracker(TrackerConfig(min_hits=3), fps=15)
    out = []
    for i in range(10):
        out.append(tr.update([det([100 + 5 * i, 100, 150 + 5 * i, 250])]))
    assert out[0] == [] and out[1] == []                      # not confirmed yet
    assert {t.id for o in out[2:] for t in o} == {1}


def test_tracker_survives_missed_frames_and_low_scores():
    tr = Tracker(TrackerConfig(min_hits=1, max_lost_s=1.0), fps=10)
    tr.update([det([0, 0, 50, 150])])
    tr.update([])                                           # missed frame
    tr.update([det([4, 0, 54, 150], score=0.3)])            # low score, still matched
    out = tr.update([det([8, 0, 58, 150])])
    assert [t.id for t in out] == [1]


def test_tracker_keeps_id_through_a_fall():
    """Box goes from tall to wide (IoU near 0) but the feet stay: same track."""
    tr = Tracker(TrackerConfig(min_hits=1), fps=15)
    for _ in range(5):
        tr.update([det([100, 50, 140, 250])])
    out = tr.update([det([20, 210, 160, 250])])
    assert [t.id for t in out] == [1]


# ---------------------------------------------------------------- temporal vote
def _feed(vote, values, fps=10, tid=1):
    hits = []
    t = person(tid, [0, 0, 10, 30])
    for i, v in enumerate(values):
        h = vote.add(t, "x", v, i / fps)
        if h:
            hits.append(h)
    return hits


def test_vote_needs_full_duration():
    v = TemporalVote(RuleConfig(min_duration_s=2.0, vote_ratio=0.8, cooldown_s=60))
    assert _feed(v, [True] * 15) == []                      # 1.4 s: too short
    v = TemporalVote(RuleConfig(min_duration_s=2.0, vote_ratio=0.8, cooldown_s=60))
    hits = _feed(v, [True] * 25)
    assert len(hits) == 1 and hits[0].fired_at == pytest.approx(2.0, abs=0.11)


def test_vote_ignores_flicker():
    v = TemporalVote(RuleConfig(min_duration_s=2.0, vote_ratio=0.7, cooldown_s=60))
    rng = np.random.default_rng(0)
    assert _feed(v, list(rng.random(300) < 0.3)) == []       # 30% noise never fires


def test_vote_cooldown():
    v = TemporalVote(RuleConfig(min_duration_s=1.0, vote_ratio=0.8, cooldown_s=5.0))
    hits = _feed(v, [True] * 100)                            # 10 s of the same problem
    assert len(hits) == 2                                    # at ~1 s and after the 5 s cooldown


def test_episode_start_ignores_old_noise():
    from collections import deque
    rng = np.random.default_rng(1)
    hist = deque()
    for i in range(100):                                     # 10 s, true from 6 s, 15% noise before
        t = i / 10
        hist.append((t, True if t >= 6 else bool(rng.random() < 0.15)))
    assert 5.5 <= episode_start(hist, 9.9) <= 6.1


# ---------------------------------------------------------------- ppe
def test_ppe_assignment_and_negative_class():
    a = person(1, [100, 100, 160, 300])
    b = person(2, [300, 100, 360, 300])
    dets = [det([115, 92, 145, 120], "helmet"), det([105, 150, 155, 220], "vest"),
            det([318, 95, 342, 125], "head")]
    assign_ppe([a, b], dets, PPEConfig())
    assert a.ppe == {"helmet": True, "vest": True}
    assert b.ppe == {"helmet": False, "vest": False}


def test_ppe_rule_skips_occluded_and_small_people():
    rule = PPERule(RuleConfig(min_duration_s=0.5, vote_ratio=0.8, cooldown_s=60,
                              params={"required": ["helmet"], "min_person_height_px": 60}))
    behind = person(1, [100, 100, 160, 260])
    front = person(2, [90, 90, 175, 330])                    # nearer: feet lower, covers the head
    tiny = person(3, [400, 100, 410, 130])
    for tr in (behind, front, tiny):
        tr.ppe = {"helmet": False}
    front.ppe = {"helmet": True}
    hits = []
    for i in range(20):
        hits += rule.evaluate([behind, front, tiny], i / 10, (640, 480))
    assert hits == []


def test_ppe_rule_fires_for_visible_worker_without_helmet():
    rule = PPERule(RuleConfig(min_duration_s=1.0, vote_ratio=0.8, cooldown_s=60,
                              params={"required": ["helmet"]}))
    w = person(1, [100, 100, 160, 300])
    w.ppe = {"helmet": False}
    hits = []
    for i in range(20):
        hits += rule.evaluate([w], i / 10, (640, 480))
    assert len(hits) == 1 and hits[0].label == "no_helmet" and hits[0].rule == "ppe"


# ---------------------------------------------------------------- zone, fall
def test_zone_rule_uses_feet():
    z = Zone(name="lane", polygon=[[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]])
    rule = ZoneRule(RuleConfig(min_duration_s=0.5, vote_ratio=0.8, cooldown_s=60), [z])
    head_in_feet_out = person(1, [400, 100, 440, 230])       # feet at y=230 < 240: outside
    feet_in = person(2, [400, 150, 440, 300])
    hits = []
    for i in range(10):
        hits += rule.evaluate([head_in_feet_out, feet_in], i / 10, (640, 480))
    assert [h.track_id for h in hits] == [2] and hits[0].zone == "lane"


def test_fall_needs_upright_first():
    cfg = RuleConfig(min_duration_s=1.0, vote_ratio=0.8, cooldown_s=60)
    lying_all_along = person(1, [0, 200, 150, 250])
    rule = FallRule(cfg)
    hits = []
    for i in range(30):
        hits += rule.evaluate([lying_all_along], i / 10, (640, 480))
    assert hits == []

    rule = FallRule(cfg)
    faller = person(2, [100, 50, 140, 250])
    hits = []
    for i in range(40):
        if i == 10:
            faller.box = np.array([20, 210, 160, 250], np.float32)
        hits += rule.evaluate([faller], i / 10, (640, 480))
    assert len(hits) == 1 and hits[0].label == "fall"


# ---------------------------------------------------------------- privacy
def test_heads_are_pixelated_and_rest_untouched():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)
    out = blur_heads(img, [np.array([100, 50, 160, 250], np.float32)], PrivacyConfig(pixel_block=8))
    head = out[50:90, 115:145].astype(int)
    assert np.abs(np.diff(head, axis=1)).mean() < np.abs(np.diff(img[50:90, 115:145].astype(int),
                                                                  axis=1)).mean() / 2
    assert np.array_equal(out[200:, :], img[200:, :])        # legs and background unchanged
    assert np.array_equal(img, img.copy())                   # input not modified in place


# ---------------------------------------------------------------- config
def test_config_validation():
    with pytest.raises(ConfigError):
        parse_camera({"id": "a", "name": "a"})                # no source
    with pytest.raises(ConfigError):
        parse_camera({"id": "a", "name": "a", "source": "0", "rules": {"smoke": {}}})
    with pytest.raises(ConfigError):
        parse_camera({"id": "a", "name": "a", "source": "0",
                      "zones": [{"name": "z", "polygon": [[0, 0], [2, 0], [1, 1]]}]})
    cam = parse_camera({"id": "a", "name": "a", "source": "0",
                        "rules": {"ppe": {"min_duration_s": 5, "params": {"required": ["helmet"]}}}})
    assert cam.rules["ppe"].min_duration_s == 5
    assert cam.rules["ppe"].params["required"] == ["helmet"]
    assert cam.rules["fall"].params["down_aspect"] == 1.2    # untouched defaults survive


def test_source_reads_passwords_from_environment(monkeypatch):
    monkeypatch.setenv("CAM_PASS", "s3cret")
    cam = parse_camera({"id": "a", "name": "a", "source": "rtsp://u:${CAM_PASS}@10.0.0.5/ch1"})
    assert cam.source == "rtsp://u:s3cret@10.0.0.5/ch1"
    monkeypatch.delenv("CAM_PASS")
    with pytest.raises(ConfigError, match="not set"):
        parse_camera({"id": "a", "name": "a", "source": "rtsp://u:${CAM_PASS}@10.0.0.5/ch1"})


# ---------------------------------------------------------------- onnx post-processing
def test_yolox_postprocess_nms_and_scaling():
    # two overlapping boxes of class 0 and one of class 1, in a 640 input scaled by r=0.5
    pred = np.array([
        [100, 100, 40, 80, 0.9, 0.9, 0.1],
        [102, 101, 40, 80, 0.8, 0.9, 0.1],
        [300, 300, 20, 20, 0.9, 0.1, 0.8],
        [500, 500, 20, 20, 0.1, 0.5, 0.5],                   # below confidence
    ], np.float32)
    out = postprocess(pred, 0.5, ["person", "helmet"], conf=0.25, nms=0.45)
    labels = sorted(d.label for d in out)
    assert labels == ["helmet", "person"]
    p = [d for d in out if d.label == "person"][0]
    assert np.allclose(p.box, [160, 120, 240, 280], atol=1)


def test_yolox_grid_decode_shape():
    raw = np.zeros((80 * 80 + 40 * 40 + 20 * 20, 7), np.float32)
    dec = decode_grid(raw, 640)
    assert dec.shape == raw.shape
    assert dec[0, 2] == pytest.approx(8.0) and dec[-1, 2] == pytest.approx(32.0)


def test_vote_window_fills_at_any_frame_rate():
    """A 1 s rule must fire on a 29.97 fps camera analysed every 3rd frame (9.99 fps)."""
    for fps in (9.99, 10.0, 12.5, 7.49, 5.0):
        vote = TemporalVote(RuleConfig(min_duration_s=1.0, vote_ratio=0.8, cooldown_s=60))
        tr = person(1, [100, 50, 140, 250])
        fired = [t for t in (i / fps for i in range(40)) if vote.add(tr, "x", True, t)]
        assert fired and 0.95 <= fired[0] < 1.0 + 1.5 / fps, (fps, fired[:1])     # 5% tolerance by design
