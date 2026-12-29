"""Whole pipeline on the synthetic clip: right alarms, no false ones, complete event files."""
import json
from pathlib import Path

import cv2
import pytest

from safesight_edge.config import parse_camera
from safesight_edge.evaluate import score_files
from safesight_edge.pipeline import CameraPipeline
from safesight_edge.synthetic import ZONE, ZONE_NAME, generate


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    return generate(tmp_path_factory.mktemp("data"))


def run(synth, out: Path, seed: int, helmet_drop: float = 0.15):
    cam = parse_camera({
        "id": "cam-test", "name": "test", "source": synth["video"], "out_dir": str(out),
        "detector": {"kind": "scripted", "truth_path": synth["truth"],
                     "noise": {"seed": seed, "jitter_px": 2.0, "false_positive_rate": 0.02,
                               "drop": {"helmet": helmet_drop, "vest": 0.1, "person": 0.03}}},
        "zones": [{"name": ZONE_NAME, "polygon": ZONE}],
    })
    summary = CameraPipeline(cam).run()
    return cam, summary, score_files(out / "cam-test" / "run_summary.json", synth["expected"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_all_alarms_and_no_false_alarms(synth, tmp_path, seed):
    _, summary, s = run(synth, tmp_path, seed)
    assert s["false_alarms"] == 0, s["false_alarm_list"]
    assert s["missed"] == 0, s["missed_list"]
    assert summary["frames"] == synth["frames"]


def test_event_files_are_complete(synth, tmp_path):
    cam, summary, _ = run(synth, tmp_path, seed=0)
    files = sorted((tmp_path / "cam-test").glob("*/*.json"))
    assert len(files) == 3
    for f in files:
        ev = json.loads(f.read_text())
        assert ev["status"] == "ready" and ev["schema_version"] == 1
        assert ev["started_at_s"] <= ev["fired_at_s"]
        assert all(0 <= v <= 1 for v in ev["box_norm"])
        clip = f.with_name(ev["clip"])
        cap = cv2.VideoCapture(str(clip))
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        # pre-roll + post-roll (5 s each at 15 fps), less at the end of the video
        assert n >= 60, f"{clip.name} has {n} frames"
        assert f.with_name(ev["snapshot"]).exists()
    assert not list((tmp_path / "cam-test").glob("*/*.tmp"))  # atomic writes left no temp files
