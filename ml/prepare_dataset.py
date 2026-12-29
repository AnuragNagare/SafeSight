#!/usr/bin/env python3
"""Turn one or more YOLO-format datasets into a single COCO-format dataset for YOLOX.

Different public PPE datasets name the same thing differently ("helmet", "hardhat",
"no-helmet", "head"...). A class map renames them into SafeSight's fixed schema; classes not
in the map are dropped. Output layout (what yolox.data.COCODataset expects):

    out/annotations/train.json   out/train/images/*.jpg
    out/annotations/valid.json   out/valid/images/*.jpg
    out/annotations/test.json    out/test/images/*.jpg

Example:
    python ml/prepare_dataset.py --src data/ppe_raw --out data/ppe_coco
    python ml/prepare_dataset.py --src data/a data/b --out data/merged --class-map ml/class_map.yaml
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import yaml

SCHEMA = ["person", "helmet", "vest", "no_helmet", "no_vest"]

DEFAULT_MAP = {
    "person": "person", "worker": "person",
    "helmet": "helmet", "hardhat": "helmet", "hard-hat": "helmet", "hard_hat": "helmet",
    "vest": "vest", "safety-vest": "vest", "safety_vest": "vest",
    "no-helmet": "no_helmet", "no_helmet": "no_helmet", "no-hardhat": "no_helmet", "head": "no_helmet",
    "no-vest": "no_vest", "no_vest": "no_vest", "no-safety-vest": "no_vest",
}

SPLIT_ALIASES = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}


def read_names(src: Path) -> list[str]:
    data = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = data["names"]
    return list(names.values()) if isinstance(names, dict) else list(names)


def convert(srcs: list[Path], out: Path, class_map: dict, copy: bool = True) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(exist_ok=True)
    categories = [{"id": i, "name": n} for i, n in enumerate(SCHEMA)]
    cat_id = {n: i for i, n in enumerate(SCHEMA)}
    stats = {}
    for split_dir, split in SPLIT_ALIASES.items():
        images, anns = [], []
        for si, src in enumerate(srcs):
            names = read_names(src)
            img_dir, lbl_dir = src / split_dir / "images", src / split_dir / "labels"
            if not img_dir.is_dir():
                continue
            dst = out / split / "images"
            dst.mkdir(parents=True, exist_ok=True)
            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                    continue
                im = cv2.imread(str(img_path))
                if im is None:
                    continue
                h, w = im.shape[:2]
                fname = f"s{si}_{img_path.name}"
                if copy:
                    shutil.copy2(img_path, dst / fname)
                image_id = len(images) + 1
                images.append({"id": image_id, "file_name": f"images/{fname}", "width": w, "height": h})
                lbl = lbl_dir / (img_path.stem + ".txt")
                if not lbl.exists():
                    continue
                for line in lbl.read_text().splitlines():
                    parts = line.split()
                    if len(parts) != 5:          # skip polygons / malformed lines
                        continue
                    c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                    target = class_map.get(names[c].lower())
                    if target not in cat_id:
                        continue
                    x, y = (cx - bw / 2) * w, (cy - bh / 2) * h
                    bw, bh = bw * w, bh * h
                    if bw < 2 or bh < 2:
                        continue
                    anns.append({"id": len(anns) + 1, "image_id": image_id, "category_id": cat_id[target],
                                 "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                                 "area": round(bw * bh, 2), "iscrowd": 0})
        if not images:
            continue
        (out / "annotations" / f"{split}.json").write_text(
            json.dumps({"images": images, "annotations": anns, "categories": categories}), encoding="utf-8")
        per_class = {n: 0 for n in SCHEMA}
        for a in anns:
            per_class[SCHEMA[a["category_id"]]] += 1
        stats[split] = {"images": len(images), "boxes": len(anns), "per_class": per_class}
    (out / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, help="YOLO dataset folders (with data.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--class-map", help="YAML mapping source class names to SafeSight names")
    a = ap.parse_args()
    cmap = dict(DEFAULT_MAP)
    if a.class_map:
        cmap.update({k.lower(): v for k, v in yaml.safe_load(Path(a.class_map).read_text()).items()})
    print(json.dumps(convert([Path(s) for s in a.src], Path(a.out), cmap), indent=2))


if __name__ == "__main__":
    main()
