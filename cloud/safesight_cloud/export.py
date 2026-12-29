"""Export reviewed events as a labelling job, to improve the PPE model with each site's footage.

Output (YOLO format, opens in CVAT, Label Studio or Roboflow):
    images/<event id>.jpg   blurred frame without overlays (the snapshot if no frame was uploaded)
    labels/<event id>.txt   pre-filled: the person the alarm was about (class 0)
    review.csv              camera, rule, alarm, verdict and reviewer's note per image
    data.yaml               SafeSight's classes
False alarms are the valuable ones: they are exactly the scenes the model gets wrong.

The pre-filled labels are incomplete (other people and the PPE items are not marked), so the
images must be labelled fully before training: then pass the folder to ml/prepare_dataset.py.
"""
from __future__ import annotations

import csv
from datetime import timedelta
from pathlib import Path

from sqlalchemy import select

from .models import Event, utcnow

CLASSES = ["person", "helmet", "vest", "no_helmet", "no_vest"]
README = """SafeSight review export: {n} images ({false} false alarms, {true} true alarms)

1. Import this folder into a labelling tool as a YOLO dataset (CVAT, Label Studio, Roboflow).
2. Each image has the alarm's person pre-marked. Mark EVERY person, helmet, vest, no_helmet
   (head without helmet) and no_vest (torso without vest) in the image.
3. Export back in YOLO format into a folder with train/images and train/labels, keep data.yaml.
4. python ml/prepare_dataset.py --src data/ppe_raw <that folder> --out data/ppe_merged
   then train as usual (ml/README.md). Compare the new model's precision per camera on the
   dashboard's Statistics page ("By model version") before rolling it out everywhere.

Faces are pixelated in these frames, which also hides helmets on people's heads. For PPE
retraining, collect unblurred frames only under the pilot's written consent (docs/pilot.md).
"""


def export_reviews(s, storage, out: str | Path, days: int = 90, verdict: str = "all", site: str | None = None) -> dict:
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(exist_ok=True)
    q = select(Event).where(Event.review.is_not(None), Event.occurred_at >= utcnow() - timedelta(days=days),
                            Event.media_deleted.is_(False))
    if verdict != "all":
        q = q.where(Event.review == verdict)
    if site:
        q = q.where(Event.site_id == site)
    counts = {"true_alarm": 0, "false_alarm": 0, "skipped_no_image": 0}
    with open(out / "review.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "site", "camera", "rule", "alarm", "verdict", "note", "occurred_at", "model"])
        for e in s.scalars(q.order_by(Event.occurred_at)):
            key = e.frame_key if e.frame_key and storage.exists(e.frame_key) else e.snapshot_key
            if not key or not storage.exists(key):
                counts["skipped_no_image"] += 1
                continue
            (out / "images" / f"{e.id}.jpg").write_bytes(storage.get(key))
            lines = []
            if len(e.box_norm or []) == 4:
                x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in e.box_norm)
                if x2 > x1 and y2 > y1:
                    lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
            (out / "labels" / f"{e.id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            w.writerow([f"images/{e.id}.jpg", e.site_id, e.camera_id, e.rule, e.label, e.review,
                        (e.review_note or "").replace("\n", " "), e.occurred_at.isoformat(), e.model])
            counts[e.review] += 1
    (out / "data.yaml").write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)))
    n = counts["true_alarm"] + counts["false_alarm"]
    (out / "README.txt").write_text(README.format(n=n, false=counts["false_alarm"], true=counts["true_alarm"]))
    return {"images": n, **counts, "out": str(out)}
