"""Event-level scoring: did the system raise the right alarms, and nothing else?

A predicted event matches an expected one when the labels agree and it fired inside the
expected window (plus a tolerance for the rule's own waiting time). Each expected event can
be matched once. Reported per label and overall, together with false alarms per hour, the
number a site manager cares about most.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def score(predicted: list[dict], expected: list[dict], stream_seconds: float,
          tolerance_s: float = 3.0) -> dict:
    used = set()
    tp, fp = [], []
    for p in sorted(predicted, key=lambda e: e["fired_at_s"]):
        match = None
        for i, e in enumerate(expected):
            a, b = e["window_s"]
            if i not in used and e["label"] == p["label"] and a <= p["fired_at_s"] <= b + tolerance_s:
                match = i
                break
        if match is None:
            fp.append(p)
        else:
            used.add(match)
            tp.append({**p, "expected_window_s": expected[match]["window_s"],
                       "delay_s": round(p["fired_at_s"] - expected[match]["window_s"][0], 2)})
    fn = [e for i, e in enumerate(expected) if i not in used]

    per_label = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    for p in tp:
        per_label[p["label"]]["tp"] += 1
    for p in fp:
        per_label[p["label"]]["fp"] += 1
    for e in fn:
        per_label[e["label"]]["fn"] += 1
    for v in per_label.values():
        v["precision"] = round(v["tp"] / max(v["tp"] + v["fp"], 1), 3)
        v["recall"] = round(v["tp"] / max(v["tp"] + v["fn"], 1), 3)

    hours = max(stream_seconds, 1e-6) / 3600
    return {
        "precision": round(len(tp) / max(len(tp) + len(fp), 1), 3),
        "recall": round(len(tp) / max(len(tp) + len(fn), 1), 3),
        "true_alarms": len(tp), "false_alarms": len(fp), "missed": len(fn),
        "false_alarms_per_hour": round(len(fp) / hours, 1),
        "mean_alert_delay_s": round(sum(p["delay_s"] for p in tp) / len(tp), 2) if tp else None,
        "per_label": dict(per_label),
        "false_alarm_list": fp, "missed_list": fn, "matched": tp,
    }


def score_files(summary_path: str | Path, expected_path: str | Path, tolerance_s: float = 3.0) -> dict:
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    expected = json.loads(Path(expected_path).read_text(encoding="utf-8"))
    return score(summary["event_list"], expected, summary["stream_seconds"], tolerance_s)
