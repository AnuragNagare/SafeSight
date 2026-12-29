"""Detector backends. Every backend returns list[Detection] in pixel coordinates."""
from __future__ import annotations

from ..config import DetectorConfig
from .base import Detector


def build_detector(cfg: DetectorConfig) -> Detector:
    if cfg.kind == "scripted":
        from .scripted import ScriptedDetector
        if not cfg.truth_path:
            raise ValueError("scripted detector needs detector.truth_path")
        return ScriptedDetector(cfg.truth_path, noise=cfg.noise)
    if cfg.kind == "onnx-yolox":
        from .onnx_yolox import OnnxYoloxDetector
        if not cfg.model_path or not cfg.classes:
            raise ValueError("onnx-yolox detector needs detector.model_path and detector.classes")
        from pathlib import Path
        if not Path(cfg.model_path).exists():
            raise ValueError(f"model not found: {cfg.model_path} (run scripts/download_models.py)")
        return OnnxYoloxDetector(cfg.model_path, cfg.classes, input_size=cfg.input_size,
                                 conf_threshold=cfg.conf_threshold, nms_threshold=cfg.nms_threshold,
                                 keep=cfg.keep, rename=cfg.rename, device=cfg.device, fp16=cfg.fp16)
    if cfg.kind == "multi":
        from .multi import MultiDetector
        return MultiDetector([build_detector(m) for m in cfg.models])
    raise ValueError(f"unknown detector kind '{cfg.kind}' (scripted | onnx-yolox | multi)")


__all__ = ["Detector", "build_detector"]
