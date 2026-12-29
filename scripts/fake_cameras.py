#!/usr/bin/env python3
"""Publish video files as looping RTSP cameras, to test many streams without hardware.

    1. start MediaMTX with deploy/mediamtx.yml
    2. python scripts/fake_cameras.py demo_output/data/synthetic_warehouse.mp4 --count 8
    3. point camera configs at rtsp://localhost:8554/cam1 ... cam8

Each camera is one ffmpeg process copying the file in a loop at real-time speed.
With one input file and --count N, the same file feeds N cameras.
"""
import argparse
import shutil
import signal
import subprocess
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--count", type=int, default=None, help="number of cameras (default: one per file)")
    ap.add_argument("--server", default="rtsp://localhost:8554")
    a = ap.parse_args()

    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is not on PATH")
    n = a.count or len(a.videos)
    procs = []
    for i in range(n):
        video = a.videos[i % len(a.videos)]
        url = f"{a.server}/cam{i + 1}"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-re", "-stream_loop", "-1",
               "-i", video, "-an", "-c:v", "libx264", "-preset", "veryfast", "-tune", "zerolatency",
               "-f", "rtsp", "-rtsp_transport", "tcp", url]
        procs.append(subprocess.Popen(cmd))
        print(f"cam{i + 1}: {video} -> {url}")

    def stop(*_):
        for p in procs:
            p.terminate()
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    print("streaming; Ctrl+C to stop")
    while True:
        time.sleep(2)
        for i, p in enumerate(procs):
            if p.poll() is not None:
                print(f"cam{i + 1} stopped (exit {p.returncode}); is MediaMTX running?")
                stop()


if __name__ == "__main__":
    main()
