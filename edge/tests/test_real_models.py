"""Real models on real footage. Skipped unless the files exist:
    python scripts/download_models.py yolox_nano.onnx rtmpose_t.onnx
    python scripts/download_test_video.py
"""
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[2]
DET, POSE, VIDEO = ROOT / "models/yolox_nano.onnx", ROOT / "models/rtmpose_t.onnx", ROOT / "data/vtest.avi"
need = pytest.mark.skipif(not (DET.exists() and POSE.exists() and VIDEO.exists()),
                          reason="real models or test video not downloaded")


@pytest.fixture(scope="module")
def frame():
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
    ok, img = cap.read()
    assert ok
    return img


@need
def test_yolox_finds_the_walkers(frame):
    from safesight_edge.detectors.onnx_yolox import OnnxYoloxDetector
    det = OnnxYoloxDetector(str(DET), "coco", conf_threshold=0.5, keep=["person"])
    people = det.detect(frame, 200)
    assert 6 <= len(people) <= 10                        # 8 people are clearly visible in frame 200
    for p in people:
        x1, y1, x2, y2 = p.box
        assert (y2 - y1) > (x2 - x1)                     # standing people: taller than wide


@need
def test_pose_says_walkers_are_upright(frame):
    from safesight_edge.detectors.onnx_yolox import OnnxYoloxDetector
    from safesight_edge.pose import RTMPose, torso_angle
    people = OnnxYoloxDetector(str(DET), "coco", conf_threshold=0.5, keep=["person"]).detect(frame, 0)
    kps = RTMPose(str(POSE)).estimate(frame, [p.box for p in people if p.box[3] - p.box[1] > 50])
    angles = [a for a in (torso_angle(k) for k in kps) if a is not None]
    assert len(angles) >= 4 and max(angles) < 25
