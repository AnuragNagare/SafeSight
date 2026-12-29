"""Step 4: score alerts against the labels, for several rule settings.

    python eval/real_footage/score.py            # -> eval/real_footage/results.json, prints tables

PPE alerts are scored per tracked worker (labels.json):
  correct alert   "no helmet" on a worker labelled N for helmet (same for vest)
  false alarm     on a worker labelled Y, or on a track that is not a person (X)
  unclear         on a worker labelled U (left out of precision)
  recall          workers labelled N that got at least one alert, of all workers labelled N
Falls: none of the clips shows a real fall, so every fall alert is a false alarm.
"""
# ruff: noqa: I001  (common must be imported first: it puts the edge package on the path)
from __future__ import annotations

import json
import sys
from pathlib import Path

from common import clips
from replay import replay

HERE = Path(__file__).parent
LABELS = json.loads((HERE / "labels.json").read_text())

INSTANT = {"min_duration_s": "3 frames", "vote_ratio": 0.0}  # the shortest the vote allows: alert at once
VARIANTS = {
    "instant":          {"ppe": INSTANT, "fall": INSTANT, "zone": INSTANT},
    "wait 1 s":         {"ppe": {"min_duration_s": 1.0}},
    "wait 2 s":         {"ppe": {"min_duration_s": 2.0}},
    "wait 3 s (shipped)": {},
    "wait 5 s":         {"ppe": {"min_duration_s": 5.0}},
    "shipped, no visibility checks": {"ppe": {"params": {"min_person_height_px": 0, "top_edge_margin_px": -1,
                                                         "max_aspect": 99}}},
    "fall: torso only (old)": {"fall": {"params": {"check_hips": False}}},
}


def score(variant: str, rules: dict, which: list[dict]) -> dict:
    res = {"ppe": {"alerts": 0, "correct": 0, "false": 0, "unclear": 0, "unlabelled": 0,
                   "positives": 0, "found": 0, "by_item": {}},
           "fall": {"alerts": 0}, "zone": {"alerts": 0}, "minutes": 0.0, "false_alarm_list": [], "per_clip": {}}
    for clip in which:
        lab = LABELS.get(clip["id"], {})
        cache = json.loads((HERE / "cache" / f"{clip['id']}.json").read_text())
        ts = [f["t"] for f in cache["frames"]]
        gap = sorted(b - a for a, b in zip(ts, ts[1:]))[len(ts) // 2] if len(ts) > 2 else 0.1
        rules_here = {k: {**v, "min_duration_s": 2 * gap + 0.001} if v.get("min_duration_s") == "3 frames" else v
                      for k, v in rules.items()}
        r = replay(clip, rules_here)
        res["minutes"] += (cache["frames"][-1]["t"] if cache["frames"] else 0) / 60
        hit = set()
        res["per_clip"][clip["id"]] = sorted([e["label"], e["track_id"]] for e in r["events"])
        for ev in r["events"]:
            if ev["rule"] == "fall":
                res["fall"]["alerts"] += 1
                res["false_alarm_list"].append([clip["id"], ev["track_id"], "fall", ev["t_fired"]])
                continue
            if ev["rule"] == "zone":
                res["zone"]["alerts"] += 1
                continue
            if ev["rule"] != "ppe":
                continue
            item = "helmet" if ev["label"] == "no_helmet" else "vest"
            res["ppe"]["alerts"] += 1
            code = lab.get(str(ev["track_id"]))
            b = res["ppe"]["by_item"].setdefault(item, {"alerts": 0, "correct": 0, "false": 0, "unclear": 0,
                                                      "positives": 0, "found": 0})
            b["alerts"] += 1
            if code is None:
                res["ppe"]["unlabelled"] += 1
                continue
            truth = "X" if code == "X" else code[0 if item == "helmet" else 1]
            if truth == "N":
                res["ppe"]["correct"] += 1
                b["correct"] += 1
                hit.add((ev["track_id"], item))
            elif truth == "U":
                res["ppe"]["unclear"] += 1
                b["unclear"] += 1
            else:
                res["ppe"]["false"] += 1
                b["false"] += 1
                res["false_alarm_list"].append([clip["id"], ev["track_id"], ev["label"], ev["t_fired"]])
        for tid, code in lab.items():
            if code == "X":
                continue
            for k, item in enumerate(("helmet", "vest")):
                if code[k] == "N":
                    b = res["ppe"]["by_item"].setdefault(item, {"alerts": 0, "correct": 0, "false": 0,
                                                              "unclear": 0, "positives": 0, "found": 0})
                    b["positives"] += 1
                    res["ppe"]["positives"] += 1
                    if (int(tid), item) in hit:
                        b["found"] += 1
                        res["ppe"]["found"] += 1
    p = res["ppe"]
    judged = p["correct"] + p["false"]
    p["precision"] = round(p["correct"] / judged, 3) if judged else None
    p["recall"] = round(p["found"] / p["positives"], 3) if p["positives"] else None
    for b in p["by_item"].values():
        j = b["correct"] + b["false"]
        b["precision"] = round(b["correct"] / j, 3) if j else None
        b["recall"] = round(b["found"] / b["positives"], 3) if b["positives"] else None
    hours = res["minutes"] / 60
    res["false_alarms_per_camera_hour"] = round((p["false"] + res["fall"]["alerts"]) / hours, 1) if hours else None
    res["minutes"] = round(res["minutes"], 2)
    return res


def main(names: list[str], out_name: str = "results.json") -> int:
    which = [c for c in clips() if c["id"] in LABELS and (HERE / "cache" / f"{c['id']}.json").exists()]
    out = {}
    for name, rules in VARIANTS.items():
        if names and name not in names:
            continue
        out[name] = r = score(name, rules, which)
        p = r["ppe"]
        print(f"{name:32s} PPE alerts {p['alerts']:3d}  correct {p['correct']:3d}  false {p['false']:3d}  "
              f"unclear {p['unclear']:2d}  precision {p['precision']}  recall {p['recall']} "
              f"({p['found']}/{p['positives']})  falls {r['fall']['alerts']}  "
              f"false/cam-hour {r['false_alarms_per_camera_hour']}", flush=True)
    out["_clips"] = [c["id"] for c in which]
    (HERE / out_name).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    out_name = "results.json"
    if args and args[0].startswith("--out="):
        out_name, args = args[0][6:], args[1:]
    sys.exit(main(args, out_name))
