#!/usr/bin/env python3
"""Fine-tune a COCO-pretrained YOLOX on SafeSight's PPE classes, then export ONNX.

Works on a GPU (fast) or CPU (slow but works). Uses YOLOX's model, loss and augmentation
(mosaic, affine, HSV, flips) with a small training loop that does not need CUDA.

Setup (once):
    git clone https://github.com/Megvii-BaseDetection/YOLOX.git third_party/YOLOX
    pip install torch torchvision loguru tabulate pycocotools psutil onnx onnxruntime opencv-python
    # COCO weights: https://github.com/Megvii-BaseDetection/YOLOX/releases (yolox_nano.pth, yolox_s.pth...)

Train:
    python ml/train_yolox.py --data data/ppe_coco --model yolox-nano --weights yolox_nano.pth \
        --epochs 60 --batch 32 --out runs/ppe_nano          # GPU: about an hour
    python ml/train_yolox.py ... --max-minutes 90           # CPU: stop after a time budget

Re-export a checkpoint (e.g. older batch-1 exports, or the official COCO weights) so it accepts
any batch size:
    python ml/train_yolox.py --data x --export-only runs/ppe_nano/best.pth --out runs/ppe_nano
    python ml/train_yolox.py --data x --model yolox-tiny --export-only yolox_tiny.pth --out models/coco_tiny

Outputs in --out: best.pth, last.pth, model.onnx (raw YOLOX head, as SafeSight expects),
metrics.json (mAP per epoch and per class), classes.txt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

CLASSES = ["person", "helmet", "vest", "no_helmet", "no_vest"]
MODEL_SIZES = {  # name: (depth, width, input size, depthwise)
    "yolox-nano": (0.33, 0.25, 416, True),
    "yolox-tiny": (0.33, 0.375, 416, False),
    "yolox-s": (0.33, 0.50, 640, False),
    "yolox-m": (0.67, 0.75, 640, False),
}


def add_yolox_to_path(yolox_dir: str | None):
    for p in [yolox_dir, "third_party/YOLOX", "YOLOX"]:
        if p and (Path(p) / "yolox").is_dir():
            sys.path.insert(0, str(Path(p).resolve()))
            return
    try:
        import yolox  # noqa: F401
    except ImportError:
        sys.exit("YOLOX not found: clone it to third_party/YOLOX or pass --yolox-dir")


def build_model(name: str, num_classes: int):
    from yolox.models import YOLOPAFPN, YOLOX, YOLOXHead
    depth, width, _, dw = MODEL_SIZES[name]
    in_channels = [256, 512, 1024]
    backbone = YOLOPAFPN(depth, width, in_channels=in_channels, depthwise=dw, act="silu")
    head = YOLOXHead(num_classes, width, in_channels=in_channels, depthwise=dw, act="silu")
    model = YOLOX(backbone, head)
    for m in model.modules():                      # YOLOX's BN settings
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eps, m.momentum = 1e-3, 0.03
    model.head.initialize_biases(1e-2)
    return model


def load_pretrained(model, path: str) -> tuple[int, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    own = model.state_dict()
    keep = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(keep, strict=False)
    return len(keep), len(own)                    # class layers differ, so they start fresh


def make_loaders(data: Path, size: int, batch: int, workers: int):
    from yolox.data import COCODataset, MosaicDetection, TrainTransform, ValTransform
    train = COCODataset(data_dir=str(data), json_file="train.json", name="train",
                        img_size=(size, size), preproc=TrainTransform(max_labels=50))
    train = MosaicDetection(train, mosaic=True, img_size=(size, size),
                            preproc=TrainTransform(max_labels=120, flip_prob=0.5, hsv_prob=1.0),
                            degrees=10.0, translate=0.1, mosaic_scale=(0.5, 1.5), mixup_scale=(0.5, 1.5),
                            shear=2.0, enable_mixup=False, mosaic_prob=1.0, mixup_prob=0.0)
    val = COCODataset(data_dir=str(data), json_file="valid.json", name="valid",
                      img_size=(size, size), preproc=ValTransform(legacy=False))
    tl = torch.utils.data.DataLoader(train, batch_size=batch, shuffle=True, num_workers=workers,
                                     drop_last=True, pin_memory=torch.cuda.is_available(),
                                     persistent_workers=workers > 0)
    return train, tl, val


@torch.no_grad()
def evaluate(model, val, device, size: int, max_images: int | None = None) -> dict:
    """COCO mAP on the validation split, overall and per class."""
    from pycocotools.cocoeval import COCOeval
    from yolox.utils import postprocess
    model.eval()
    model.head.decode_in_inference = True
    results = []
    n = len(val) if max_images is None else min(len(val), max_images)
    for i in range(n):
        img, _, info, img_id = val.pull_item(i)     # img already resized to fit `size`
        img_id = int(np.asarray(img_id).reshape(-1)[0])
        img_t, _ = val.preproc(img, None, (size, size))
        out = model(torch.from_numpy(img_t).unsqueeze(0).float().to(device))
        det = postprocess(out, len(CLASSES), conf_thre=0.001, nms_thre=0.65)[0]
        if det is None:
            continue
        det = det.cpu().numpy()
        r = min(size / info[0], size / info[1])
        boxes = det[:, :4] / r
        scores = det[:, 4] * det[:, 5]
        for b, s, c in zip(boxes, scores, det[:, 6]):
            results.append({"image_id": int(img_id), "category_id": int(c),
                            "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                            "score": float(s)})
    model.train()
    if not results:
        return {"mAP50_95": 0.0, "mAP50": 0.0, "per_class_AP50": {}}
    coco = val.coco
    dt = coco.loadRes(results)
    ev = COCOeval(coco, dt, "bbox")
    ev.params.imgIds = [int(val.ids[i]) for i in range(n)]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    per = {}
    prec = ev.eval["precision"]                     # [iou, recall, class, area, maxdet]
    for ci, name in enumerate(CLASSES):
        p = prec[0, :, ci, 0, -1]
        p = p[p > -1]
        per[name] = round(float(p.mean()), 4) if p.size else None
    return {"mAP50_95": round(float(ev.stats[0]), 4), "mAP50": round(float(ev.stats[1]), 4),
            "per_class_AP50": per}


def export_onnx(model, size: int, path: Path):
    """Raw grid output (like the official YOLOX ONNX), any batch size: the edge can run frames
    from several cameras in one call."""
    model.eval()
    model.head.decode_in_inference = False
    dummy = torch.zeros(1, 3, size, size)
    torch.onnx.export(model, dummy, str(path), input_names=["images"], output_names=["output"],
                      dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
                      opset_version=13, dynamo=False)
    model.head.decode_in_inference = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="COCO-format folder from prepare_dataset.py")
    ap.add_argument("--model", default="yolox-nano", choices=list(MODEL_SIZES))
    ap.add_argument("--weights", help="COCO-pretrained .pth to start from")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=None, help="default: 0.01 * batch / 64")
    ap.add_argument("--no-mosaic-epochs", type=int, default=None, help="default: 15%% of epochs")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after this long")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--eval-images", type=int, default=None, help="limit validation images (speed)")
    ap.add_argument("--out", default="runs/ppe")
    ap.add_argument("--yolox-dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on GPU")
    ap.add_argument("--export-only", metavar="CKPT", help="only export this checkpoint to ONNX")
    a = ap.parse_args()

    add_yolox_to_path(a.yolox_dir)
    if a.export_only:
        ck = torch.load(a.export_only, map_location="cpu", weights_only=False)
        arch = ck.get("arch", a.model)
        state = ck.get("model", ck)
        n_cls = state["head.cls_preds.0.weight"].shape[0]   # 5 for SafeSight PPE, 80 for COCO weights
        m = build_model(arch, n_cls)
        m.load_state_dict(state)
        dst = Path(a.out) / "model.onnx"
        dst.parent.mkdir(parents=True, exist_ok=True)
        export_onnx(m, MODEL_SIZES[arch][2], dst)
        print(f"exported {dst} ({arch}, {n_cls} classes, epoch {ck.get('epoch')}, any batch size)")
        return
    from yolox.utils import ModelEMA
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    size = MODEL_SIZES[a.model][2]
    device = torch.device(a.device)
    use_amp = device.type == "cuda" and not a.no_amp
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}, mixed precision {'on' if use_amp else 'off'}")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    torch.manual_seed(0)

    model = build_model(a.model, len(CLASSES))
    if a.weights:
        n, total = load_pretrained(model, a.weights)
        print(f"loaded {n}/{total} tensors from {a.weights}")
    model.to(device).train()

    train_ds, loader, val = make_loaders(Path(a.data), size, a.batch, a.workers)
    iters = len(loader)
    lr0 = a.lr or 0.01 * a.batch / 64
    no_aug = a.no_mosaic_epochs if a.no_mosaic_epochs is not None else max(1, round(0.15 * a.epochs))
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
    opt = torch.optim.SGD([{"params": no_decay, "weight_decay": 0.0},
                           {"params": decay, "weight_decay": 5e-4}], lr=lr0, momentum=0.9, nesterov=True)
    ema = ModelEMA(model, 0.9998)
    warmup = iters                                  # one epoch of warmup
    total = a.epochs * iters
    t0 = time.time()
    history, best = [], -1.0
    stop = False
    print(f"{a.model} at {size}px on {device}: {len(train_ds)} train images, {iters} batches/epoch, "
          f"lr {lr0:.4g}, mosaic off for the last {no_aug} epochs")

    for epoch in range(a.epochs):
        if epoch == a.epochs - no_aug:
            train_ds.enable_mosaic = False             # last epochs on plain images
            model.head.use_l1 = True
            print("mosaic off, L1 loss on")
        te, losses = time.time(), []
        for it, (imgs, targets, _, _) in enumerate(loader):
            step = epoch * iters + it
            if step < warmup:
                lr = lr0 * (step / warmup) ** 2
            else:
                progress = (step - warmup) / max(total - warmup, 1)
                lr = 0.05 * lr0 + 0.95 * lr0 * 0.5 * (1 + math.cos(math.pi * progress))
            for g in opt.param_groups:
                g["lr"] = lr
            imgs, targets = imgs.to(device).float(), targets.to(device).float()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = model(imgs, targets)
            opt.zero_grad()
            scaler.scale(loss["total_loss"]).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            losses.append(float(loss["total_loss"].detach()))
            if it % 20 == 0:
                el = (time.time() - t0) / 60
                print(f"epoch {epoch + 1}/{a.epochs} it {it}/{iters} loss {np.mean(losses[-20:]):.3f} "
                      f"lr {lr:.4g} {el:.1f} min", flush=True)
            if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
                stop = True
                break
        m = evaluate(ema.ema, val, device, size, a.eval_images)
        m.update({"epoch": epoch + 1, "train_loss": round(float(np.mean(losses)), 4) if losses else None,
                  "epoch_minutes": round((time.time() - te) / 60, 2), "partial_epoch": stop})
        history.append(m)
        print(json.dumps(m), flush=True)
        ckpt = {"model": ema.ema.state_dict(), "epoch": epoch + 1, "classes": CLASSES, "arch": a.model}
        torch.save(ckpt, out / "last.pth")
        if m["mAP50_95"] > best:
            best = m["mAP50_95"]
            torch.save(ckpt, out / "best.pth")
        (out / "metrics.json").write_text(json.dumps({"model": a.model, "input_size": size,
                                                      "classes": CLASSES, "history": history}, indent=2))
        if stop:
            print(f"time budget of {a.max_minutes} min reached")
            break

    best_model = build_model(a.model, len(CLASSES))
    best_model.load_state_dict(torch.load(out / "best.pth", map_location="cpu", weights_only=False)["model"])
    export_onnx(best_model, size, out / "model.onnx")
    print(f"done: best mAP50-95 {best:.4f}; exported {out / 'model.onnx'}")


if __name__ == "__main__":
    main()
