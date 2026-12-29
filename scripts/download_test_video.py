#!/usr/bin/env python3
"""Download OpenCV's pedestrian test clip (vtest.avi) into data/ for real-footage checks.

The clip is part of OpenCV's sample data (Apache-2.0). It is a fixed camera over a campus
path with people walking past a taped-off area: close to CCTV, but not a workplace.
"""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"
dst = Path(__file__).resolve().parents[1] / "data" / "vtest.avi"
dst.parent.mkdir(exist_ok=True)
if not dst.exists():
    urllib.request.urlretrieve(URL, dst)
print(dst)
