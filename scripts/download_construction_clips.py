"""Download six real construction-site clips for testing SafeSight on real footage.

The clips are Pexels videos (Pexels licence: free to use and modify, no attribution required),
as collected and trimmed to 1280x720 / 25 fps by the Hugging Face dataset
Mariiiiiiiia/construction-site-ppe. Two clips of that dataset are left out on purpose: one has
no clear licence and one is CC BY-SA.

    python scripts/download_construction_clips.py          # -> data/construction/*.mp4 (about 37 MB)
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/Mariiiiiiiia/construction-site-ppe/resolve/main/videos/"
CLIPS = {
    # file name in the dataset            -> original Pexels video
    "clip01_brickwork_no_ppe.mp4": "https://www.pexels.com/video/11355903/",
    "clip02_rebar_elevated.mp4": "https://www.pexels.com/video/12098511/",
    "clip03_roof_crane_view.mp4": "https://www.pexels.com/video/13261762/",
    "clip04_night_concrete.mp4": "https://www.pexels.com/video/14990727/",
    "clip05_scaffolding_no_ppe.mp4": "https://www.pexels.com/video/3078521/",
    "clip07_concrete_crew.mp4": "https://www.pexels.com/video/14117669/",
}


def main() -> int:
    out = Path(__file__).resolve().parent.parent / "data" / "construction"
    out.mkdir(parents=True, exist_ok=True)
    for name, source in CLIPS.items():
        dst = out / name
        if dst.exists() and dst.stat().st_size > 0:
            print(f"have {dst.name}")
            continue
        print(f"downloading {name}  (source: {source})")
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(BASE + name, tmp)
        tmp.replace(dst)
    print(f"done: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
