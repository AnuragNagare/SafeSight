"""Command line: safesight-edge {run, demo, synth, evaluate}."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .config import ConfigError, load_camera, parse_camera


def _print_score(s: dict):
    print(f"\n  precision {s['precision']:.0%}   recall {s['recall']:.0%}   "
          f"true alarms {s['true_alarms']}   false alarms {s['false_alarms']}   missed {s['missed']}")
    print(f"  false alarms per hour: {s['false_alarms_per_hour']}   "
          f"mean alert delay: {s['mean_alert_delay_s']} s")
    for label, v in sorted(s["per_label"].items()):
        print(f"    {label:32s} tp={v['tp']} fp={v['fp']} fn={v['fn']}")
    for p in s["false_alarm_list"]:
        print(f"    FALSE ALARM: {p['label']} track {p['track_id']} at {p['fired_at_s']} s")
    for e in s["missed_list"]:
        print(f"    MISSED: {e['label']} in {e['window_s']}")


def cmd_run(a):
    from .pipeline import CameraPipeline
    cam = load_camera(a.config)
    if a.out:
        cam.out_dir = a.out
    summary = CameraPipeline(cam).run(show=a.show, max_frames=a.max_frames)
    print(json.dumps({k: v for k, v in summary.items() if k != "event_list"}, indent=2))


def cmd_synth(a):
    from .synthetic import generate
    print(json.dumps(generate(a.out), indent=2))


def cmd_demo(a):
    from .evaluate import score_files
    from .pipeline import CameraPipeline
    from .synthetic import ZONE, ZONE_NAME, generate

    out = Path(a.out)
    import shutil
    shutil.rmtree(out / "outbox", ignore_errors=True)        # a fresh outbox for each demo run
    info = generate(out / "data")
    cam = parse_camera({
        "id": "demo-cam-01", "name": "Synthetic warehouse", "source": info["video"],
        "out_dir": str(out / "outbox"),
        "detector": {"kind": "scripted", "truth_path": info["truth"],
                     "noise": {"seed": a.seed, "jitter_px": 2.0, "false_positive_rate": 0.02,
                               "drop": {"helmet": a.helmet_drop, "vest": 0.10, "person": 0.03,
                                        "head": 0.2}}},
        "zones": [{"name": ZONE_NAME, "polygon": ZONE}],
    })
    summary = CameraPipeline(cam).run(show=a.show)
    print(f"processed {summary['frames']} frames at {summary['processing_fps']} fps "
          f"(stage ms: {summary['stage_ms']})")
    print(f"events: {summary['events']}")
    summary_path = Path(cam.out_dir) / cam.id / "run_summary.json"
    s = score_files(summary_path, info["expected"])
    _print_score(s)
    (out / "evaluation.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(f"\n  outbox: {Path(cam.out_dir) / cam.id}\n  report: {out / 'evaluation.json'}")


def cmd_site(a):
    from .site import SiteRunner, load_site
    site = load_site(a.config)
    if a.max_seconds:
        site.max_seconds = a.max_seconds
    if a.out:
        site.out_dir = a.out
    report = SiteRunner(site).run()
    print(json.dumps(report, indent=2))


def cmd_bench(a):
    from .bench import run_bench
    cam = load_camera(a.config)
    if a.video:
        cam.source = a.video
    if a.cameras:
        from .bench import run_batch_bench
        print(json.dumps(run_batch_bench(cam, cameras=a.cameras), indent=2))
        return
    r = run_bench(cam, frames=a.frames, target_fps=a.target_fps)
    print(json.dumps(r, indent=2))
    print(f"\n  {r['frame_ms']} ms per frame with about {r['avg_people_per_frame']} people "
          f"-> about {r['cameras_supported']} cameras at {a.target_fps:g} fps each on this machine")


def cmd_label(a):
    from .labeler import DEFAULT_LABELS, run_ui
    labels = a.labels or DEFAULT_LABELS
    events = run_ui(a.video, a.out, labels)
    print(f"saved {len(events)} events to {a.out}")


def cmd_upload(a):
    import os

    from .uploader import Uploader
    key = a.key or os.environ.get("SAFESIGHT_API_KEY")
    if not key:
        raise ValueError("pass --key or set SAFESIGHT_API_KEY")
    up = Uploader(a.outbox, a.url, key)
    if a.once:
        print(json.dumps(up.run_once()))
    else:
        up.run_forever(a.interval)


def cmd_evaluate(a):
    from .evaluate import score_files
    s = score_files(a.summary, a.expected, a.tolerance)
    _print_score(s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="safesight-edge", description="SafeSight edge pipeline")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run one camera from a YAML config")
    p.add_argument("--config", required=True)
    p.add_argument("--out", help="override the outbox folder")
    p.add_argument("--show", action="store_true", help="preview window (q to quit)")
    p.add_argument("--max-frames", type=int)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("demo", help="generate a synthetic clip, run it and score the alarms")
    p.add_argument("--out", default="demo_output")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--helmet-drop", type=float, default=0.15,
                   help="share of helmet detections the fake model misses")
    p.add_argument("--show", action="store_true")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("synth", help="only generate the synthetic clip and its ground truth")
    p.add_argument("--out", default="demo_output/data")
    p.set_defaults(func=cmd_synth)

    p = sub.add_parser("site", help="run every camera of a site in one process, sharing models")
    p.add_argument("--config", required=True)
    p.add_argument("--out", help="override the outbox folder for all cameras")
    p.add_argument("--max-seconds", type=float)
    p.set_defaults(func=cmd_site)

    p = sub.add_parser("bench", help="measure speed and how many cameras this machine can run")
    p.add_argument("--config", required=True)
    p.add_argument("--video", help="video to use instead of the config's source")
    p.add_argument("--frames", type=int, default=150)
    p.add_argument("--target-fps", type=float, default=10.0)
    p.add_argument("--cameras", type=int, help="compare one-by-one and batched detection for N cameras")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("label", help="mark real events in a video (writes expected_events.json)")
    p.add_argument("--video", required=True)
    p.add_argument("--out", default="expected_events.json")
    p.add_argument("--labels", nargs="*", help="labels to choose from with keys 1-9")
    p.set_defaults(func=cmd_label)

    p = sub.add_parser("upload", help="send finished events from an outbox to the SafeSight cloud")
    p.add_argument("--outbox", default="outbox")
    p.add_argument("--url", required=True, help="cloud address, e.g. https://safesight.example.com")
    p.add_argument("--key", help="site API key (default: SAFESIGHT_API_KEY)")
    p.add_argument("--once", action="store_true", help="one round, then exit")
    p.add_argument("--interval", type=float, default=5.0)
    p.set_defaults(func=cmd_upload)

    p = sub.add_parser("evaluate", help="score a run_summary.json against expected events")
    p.add_argument("--summary", required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--tolerance", type=float, default=3.0)
    p.set_defaults(func=cmd_evaluate)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)   # no line per upload / heartbeat
    try:
        a.func(a)
    except (ConfigError, IOError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
