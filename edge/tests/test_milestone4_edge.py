"""Runtime selection, batched detection, live settings in the pipeline, site status endpoint."""
import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

from safesight_edge.config import parse_camera
from safesight_edge.detectors.multi import MultiDetector
from safesight_edge.runtime import RuntimeError_, providers_for
from safesight_edge.types import Detection

ROOT = Path(__file__).resolve().parents[2]


def test_runtime_providers():
    cpu_only = ["CPUExecutionProvider"]
    gpu = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    assert providers_for("auto", False, "m.onnx", cpu_only) == ["CPUExecutionProvider"]
    assert providers_for("auto", False, "m.onnx", gpu)[0][0] == "CUDAExecutionProvider"   # TRT only when asked
    trt = providers_for("tensorrt", True, "/tmp/m.onnx", gpu)[0]
    assert trt[0] == "TensorrtExecutionProvider" and trt[1]["trt_fp16_enable"] is True
    with pytest.raises(RuntimeError_, match="onnxruntime-gpu"):
        providers_for("cuda", False, "m.onnx", cpu_only)
    with pytest.raises(RuntimeError_):
        providers_for("npu", False, "m.onnx", gpu)


class Counting:
    def __init__(self, label):
        self.label, self.calls, self.version = label, 0, label

    def detect_batch(self, images, idx):
        self.calls += 1
        return [[Detection(np.zeros(4, np.float32), 0.9, self.label)] for _ in images]


def test_multi_detector_batches_each_member_once():
    a, b = Counting("person"), Counting("helmet")
    out = MultiDetector([a, b]).detect_batch([None] * 3, [0, 1, 2])
    assert a.calls == 1 and b.calls == 1 and [[d.label for d in o] for o in out] == [["person", "helmet"]] * 3


def test_remote_settings_change_the_running_pipeline(tmp_path):
    from safesight_edge.pipeline import CameraPipeline
    from safesight_edge.synthetic import generate
    info = generate(tmp_path / "d")
    cam = parse_camera({"id": "c", "name": "c", "source": info["video"], "out_dir": str(tmp_path / "o"),
                        "detector": {"kind": "scripted", "truth_path": info["truth"]},
                        "zones": [{"name": "Local", "polygon": [[0, 0], [0.1, 0], [0.1, 0.1]]}]})
    pipe = CameraPipeline(cam)
    pipe.apply_remote_config({"version": 1, "rules": {"fall": {"enabled": False}}})     # no zones key
    assert [z.name for z in pipe.cam.zones] == ["Local"] and not any(r.name == "fall" for r in pipe.rules)
    lane = [[0.6, 0.5], [1, 0.5], [1, 1], [0.6, 1]]
    pipe.apply_remote_config({"version": 2, "zones": [{"name": "Lane", "polygon": lane}]})
    assert [z.name for z in pipe.cam.zones] == ["Lane"] and any(r.name == "fall" for r in pipe.rules)  # back to base
    pipe.apply_remote_config({"version": 1, "zones": []})                                 # older: ignored
    assert [z.name for z in pipe.cam.zones] == ["Lane"]
    s = pipe.run()
    assert "zone_intrusion:Lane" in s["events"] and "fall" in s["events"]
    frame = next((tmp_path / "o" / "c").glob("*/*.frame.jpg"))                           # clean frame saved
    assert frame.stat().st_size > 1000


def test_site_batches_and_serves_status(tmp_path):
    from safesight_edge.site import SiteRunner, load_site
    from safesight_edge.synthetic import generate
    info = generate(tmp_path / "d")
    for i in (1, 2):
        (tmp_path / f"c{i}.yaml").write_text(yaml.safe_dump({
            "id": f"c{i}", "name": f"c{i}", "source": info["video"], "out_dir": str(tmp_path / "o"),
            "detector": {"kind": "scripted", "truth_path": info["truth"]}}))
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({"site": "t", "cameras": ["c1.yaml", "c2.yaml"],
                                                     "max_seconds": 6, "status_port": 0}))
    runner = SiteRunner(load_site(tmp_path / "s.yaml"), batch=True)
    seen = {}

    def probe():                                         # read the status endpoint while running
        import time
        time.sleep(3)
        port = runner.status_server.server_address[1]
        seen["health"] = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health").read())
        seen["metrics"] = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()

    import threading
    t = threading.Thread(target=probe)
    t.start()
    report = runner.run()
    t.join()
    assert report["cameras"] == 2 and all(c["frames_processed"] > 30 for c in report["per_camera"].values())
    assert seen["health"]["ok"] and set(seen["health"]["cameras"]) == {"c1", "c2"}
    assert 'safesight_edge_frames_processed_total{camera="c1"}' in seen["metrics"]
    assert json.loads((tmp_path / "o" / "_status.json").read_text())["site"] == "t"
