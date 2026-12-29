#!/usr/bin/env python3
"""Download the pretrained models SafeSight uses into models/ (not stored in git).

    python scripts/download_models.py            # person detector + pose model
    python scripts/download_models.py --all      # also the larger variants
    python scripts/download_models.py yolox_nano.onnx rtmpose_t.onnx   # just these

All are Apache-2.0: YOLOX (Megvii) from its GitHub releases, RTMPose (OpenMMLab) from the
RTMPose author's Hugging Face mirror of the official ONNX exports. The PPE model is trained
by ml/train_yolox.py and is not downloaded here.
"""
import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/{}.onnx"
RTMPOSE = ("https://huggingface.co/Tau-J/RTMPose/resolve/main/rtmposev1/onnx_sdk/"
           "rtmpose-{}_simcc-body7_pt-body7_420e-256x192-{}.zip")

MODELS = {  # name: (url, kind, default?)
    "yolox_nano.onnx": (YOLOX.format("yolox_nano"), "file", False),
    "yolox_tiny.onnx": (YOLOX.format("yolox_tiny"), "file", True),
    "yolox_s.onnx": (YOLOX.format("yolox_s"), "file", False),
    "rtmpose_t.onnx": (RTMPOSE.format("t", "026a1439_20230504"), "zip", True),
    "rtmpose_s.onnx": (RTMPOSE.format("s", "acd4a1ef_20230504"), "zip", False),
}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "models"))
    ap.add_argument("names", nargs="*", help="only these files, e.g. yolox_nano.onnx")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, (url, kind, default) in MODELS.items():
        if a.names and name not in a.names:
            continue
        if not a.names and not (default or a.all):
            continue
        dst = out / name
        if dst.exists():
            print(f"have {name}")
            continue
        print(f"downloading {name} ...", flush=True)
        try:
            data = fetch(url)
        except Exception as e:
            print(f"  failed: {e}", file=sys.stderr)
            continue
        if kind == "zip":
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                member = next(m for m in z.namelist() if m.endswith("end2end.onnx"))
                with z.open(member) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
        else:
            dst.write_bytes(data)
        print(f"  {dst}  sha256 {hashlib.sha256(dst.read_bytes()).hexdigest()[:16]}...")


if __name__ == "__main__":
    main()
