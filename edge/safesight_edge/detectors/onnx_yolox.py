"""YOLOX detector through ONNX Runtime (YOLOX is Apache-2.0, safe for closed B2B use).

Expects a model exported by YOLOX's export_onnx.py: one output of shape (1, N, 5 + C) with
rows [cx, cy, w, h, objectness, class scores...]. Export with --decode_in_inference to get
boxes already in input pixels; otherwise the raw grid outputs are decoded here.

Preprocessing follows YOLOX: letterbox to a square, pad value 114, BGR, no normalisation.
Checked against the official YOLOX COCO weights (yolox_nano/tiny/s.onnx from the YOLOX
releases) on OpenCV's pedestrian clip, and against SafeSight's own trained PPE model.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..types import Detection

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


def grid_size(size: int, strides=(8, 16, 32)) -> int:
    return sum((size // s) ** 2 for s in strides)


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    resized = cv2.resize(image, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, r


def decode_grid(raw: np.ndarray, size: int, strides=(8, 16, 32)) -> np.ndarray:
    """Turn raw YOLOX grid outputs (offsets, log sizes) into input-pixel cx, cy, w, h."""
    grids, expanded = [], []
    for s in strides:
        n = size // s
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        expanded.append(np.full((n * n, 1), s))
    grid = np.concatenate(grids).astype(np.float32)
    stride = np.concatenate(expanded).astype(np.float32)
    out = raw.copy()
    out[:, :2] = (out[:, :2] + grid) * stride
    out[:, 2:4] = np.exp(out[:, 2:4]) * stride
    return out


def postprocess(pred: np.ndarray, ratio: float, classes: list[str], conf: float, nms: float,
                ) -> list[Detection]:
    """pred: (N, 5 + C) decoded rows. Returns detections in original image pixels."""
    if pred.size == 0:
        return []
    scores_all = pred[:, 4:5] * pred[:, 5:]
    cls = scores_all.argmax(1)
    scores = scores_all[np.arange(len(cls)), cls]
    keep = scores >= conf
    if not keep.any():
        return []
    b = pred[keep, :4]
    boxes = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                      b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1) / ratio
    scores, cls = scores[keep], cls[keep]
    out = []
    for c in np.unique(cls):                                   # class-wise NMS
        idx = np.flatnonzero(cls == c)
        xywh = [[float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in boxes[idx]]
        kept = cv2.dnn.NMSBoxes(xywh, scores[idx].tolist(), conf, nms)
        for k in np.asarray(kept).reshape(-1):
            i = idx[int(k)]
            out.append(Detection(box=boxes[i].astype(np.float32), score=float(scores[i]),
                                 label=classes[int(c)] if int(c) < len(classes) else str(int(c))))
    return out


class OnnxYoloxDetector:
    name = "onnx-yolox"

    def __init__(self, model_path: str, classes: list[str] | str, input_size: int | None = None,
                 conf_threshold: float = 0.25, nms_threshold: float = 0.45,
                 keep: list[str] | None = None, rename: dict | None = None, threads: int = 0,
                 device: str = "auto", fp16: bool = False):
        from ..runtime import batch_dim, make_session
        self.session = make_session(model_path, device, fp16, threads)
        self.fixed_batch = batch_dim(self.session)          # None: any batch size (batched cameras)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        model_size = inp.shape[2] if isinstance(inp.shape[2], int) else None
        if model_size and input_size and int(input_size) != model_size:
            raise ValueError(f"{model_path} takes {model_size}px input, config says {input_size}")
        self.size = int(input_size or model_size or 640)
        self.classes = COCO_CLASSES if classes == "coco" else list(classes)
        n_out = self.session.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != 5 + len(self.classes):
            raise ValueError(f"{model_path} predicts {n_out - 5} classes, config lists {len(self.classes)}")
        self.conf, self.nms = conf_threshold, nms_threshold
        self.keep = set(keep or [])
        self.rename = dict(rename or {})
        self.version = f"yolox:{Path(model_path).name}"
        self.provider = self.session.get_providers()[0]

    def detect(self, image: np.ndarray, frame_index: int) -> list[Detection]:
        return self.detect_batch([image], [frame_index])[0]

    def detect_batch(self, images: list[np.ndarray], frame_indices: list[int]) -> list[list[Detection]]:
        """One model run for several frames (e.g. one per camera) when the model allows any batch size."""
        if not images:
            return []
        if self.fixed_batch == 1 and len(images) > 1:            # old exports: one at a time
            return [self.detect_batch([im], [i])[0] for im, i in zip(images, frame_indices)]
        boxes = [letterbox(im, self.size) for im in images]
        blob = np.stack([b[0] for b in boxes]).transpose(0, 3, 1, 2).astype(np.float32)
        preds = self.session.run(None, {self.input_name: blob})[0]
        results = []
        for pred, (_, r) in zip(preds, boxes):
            if pred.shape[0] == grid_size(self.size) and pred[:, 2:4].max() < 20:
                pred = decode_grid(pred, self.size)  # raw head output: decode here
            out = []
            for d in postprocess(pred, r, self.classes, self.conf, self.nms):
                d.label = self.rename.get(d.label, d.label)
                if not self.keep or d.label in self.keep:
                    out.append(d)
            results.append(out)
        return results
