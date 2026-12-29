#!/usr/bin/env python3
"""Score an exported ONNX detector the way the edge runs it.

Images go through SafeSight's own OnnxYoloxDetector (letterbox, decode, NMS), so the result
is what a camera will get, including any export or pre-processing mistake. Reports COCO mAP
overall and AP50 per class, plus speed.

    python ml/eval_onnx.py --model models/safesight_ppe_nano.onnx --data data/ppe_coco --split test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "edge"))
from safesight_edge.detectors.onnx_yolox import OnnxYoloxDetector  # noqa: E402

CLASSES = ["person", "helmet", "vest", "no_helmet", "no_vest"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", help="write the report as JSON here")
    a = ap.parse_args()

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    data = Path(a.data)
    gt = COCO(str(data / "annotations" / f"{a.split}.json"))
    det = OnnxYoloxDetector(a.model, CLASSES, conf_threshold=0.001, nms_threshold=0.65)
    name_to_id = {c["name"]: c["id"] for c in gt.loadCats(gt.getCatIds())}
    results, times = [], []
    for img_id in gt.getImgIds():
        info = gt.loadImgs(img_id)[0]
        img = cv2.imread(str(data / a.split / info["file_name"]))
        t = time.perf_counter()
        dets = det.detect(img, 0)
        times.append(time.perf_counter() - t)
        for d in dets:
            x1, y1, x2, y2 = (float(v) for v in d.box)
            results.append({"image_id": img_id, "category_id": name_to_id[d.label],
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d.score})
    ev = COCOeval(gt, gt.loadRes(results), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    per = {}
    for ci, name in enumerate(CLASSES):
        p = ev.eval["precision"][0, :, ci, 0, -1]
        p = p[p > -1]
        per[name] = round(float(p.mean()), 3) if p.size else None
    report = {"model": Path(a.model).name, "split": a.split, "images": len(times),
              "mAP50_95": round(float(ev.stats[0]), 3), "mAP50": round(float(ev.stats[1]), 3),
              "AP50_per_class": per, "ms_per_image": round(1000 * sum(times[3:]) / max(len(times) - 3, 1), 1)}
    print(json.dumps(report, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
