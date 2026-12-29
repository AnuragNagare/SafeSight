"""Camera configuration: one YAML file per camera (or per site with several cameras).

All zone coordinates are normalised (0..1) so a config survives a resolution change.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class DetectorConfig:
    kind: str = "scripted"                 # scripted | onnx-yolox
    model_path: Optional[str] = None
    truth_path: Optional[str] = None       # scripted detector only
    classes: list = field(default_factory=list)
    conf_threshold: float = 0.25
    nms_threshold: float = 0.45
    input_size: Optional[int] = None       # read from the ONNX model when not given
    keep: list = field(default_factory=list)      # labels to keep (empty: all)
    rename: dict = field(default_factory=dict)    # model label -> SafeSight label
    models: list = field(default_factory=list)    # kind "multi": several detector configs
    device: str = "auto"                          # auto | cpu | cuda | tensorrt  (see runtime.py)
    fp16: bool = False
    # scripted detector noise, to test how the rules cope with an imperfect model
    noise: dict = field(default_factory=dict)


@dataclass
class PoseConfig:
    """Top-down pose (RTMPose) on tracked people: falls, posture, tighter head blurring."""

    enabled: bool = False
    model_path: Optional[str] = None
    every_n_frames: int = 2          # pose is reused in between; people move little in 1/5 s
    min_box_height: int = 60         # smaller people give unreliable keypoints
    keypoint_threshold: float = 0.3
    max_people: int = 16             # per frame, largest first
    device: str = "auto"
    fp16: bool = False


@dataclass
class TrackerConfig:
    high_threshold: float = 0.5
    low_threshold: float = 0.1
    iou_threshold: float = 0.3
    min_hits: int = 3
    max_lost_s: float = 1.0
    foot_match_distance: float = 0.35   # in track heights, for the shape-change match pass


@dataclass
class PPEConfig:
    """Which detector classes mean 'wearing it' and which mean 'not wearing it'."""

    positive: dict = field(default_factory=lambda: {"helmet": ["helmet"], "vest": ["vest"]})
    negative: dict = field(default_factory=lambda: {"helmet": ["no_helmet", "head"]})


@dataclass
class RuleConfig:
    enabled: bool = True
    min_duration_s: float = 3.0     # the condition must hold this long
    vote_ratio: float = 0.7         # share of samples in that window that must agree
    cooldown_s: float = 60.0        # no repeat event for the same person and rule
    params: dict = field(default_factory=dict)


@dataclass
class Zone:
    name: str
    polygon: list                   # [[x, y], ...] normalised 0..1
    kind: str = "restricted"


@dataclass
class PrivacyConfig:
    blur_heads: bool = True
    head_fraction: float = 0.22     # top share of a person box treated as the head
    pixel_block: int = 12


@dataclass
class ClipConfig:
    pre_s: float = 5.0
    post_s: float = 5.0
    max_width: int = 960            # clips are downscaled to bound pre-roll memory


@dataclass
class CameraConfig:
    id: str
    name: str
    source: str
    out_dir: str = "outbox"
    realtime: bool = False          # pace a file like a live camera
    process_fps: Optional[float] = None
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    ppe: PPEConfig = field(default_factory=PPEConfig)
    rules: dict = field(default_factory=dict)       # name -> RuleConfig
    zones: list = field(default_factory=list)       # list[Zone]
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    clips: ClipConfig = field(default_factory=ClipConfig)
    pose: PoseConfig = field(default_factory=PoseConfig)


DEFAULT_RULES = {
    "ppe": RuleConfig(min_duration_s=3.0, vote_ratio=0.7, cooldown_s=60.0,
                      params={"required": ["helmet", "vest"]}),
    "zone": RuleConfig(min_duration_s=1.0, vote_ratio=0.8, cooldown_s=30.0),
    "fall": RuleConfig(min_duration_s=2.0, vote_ratio=0.8, cooldown_s=60.0,
                       params={"down_aspect": 1.2, "upright_aspect": 0.8, "upright_within_s": 5.0,
                               "down_torso_deg": 60.0, "upright_torso_deg": 30.0,
                               "check_hips": True, "down_hip_height": 0.3, "down_aspect_no_legs": 1.0}),
    "posture": RuleConfig(min_duration_s=2.0, vote_ratio=0.7, cooldown_s=120.0,
                          params={"back_deg": 50.0, "straight_knee_deg": 150.0}),
}


def _build(cls, data: dict, where: str):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected a mapping, got {type(data).__name__}")
    known = set(cls.__dataclass_fields__)
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)} (allowed: {sorted(known)})")
    return cls(**data)


def _validate_zone(z: Zone, i: int):
    if len(z.polygon) < 3:
        raise ConfigError(f"zones[{i}] '{z.name}': a polygon needs at least 3 points")
    for p in z.polygon:
        if len(p) != 2 or not all(0.0 <= float(v) <= 1.0 for v in p):
            raise ConfigError(f"zones[{i}] '{z.name}': points must be [x, y] in 0..1, got {p}")


def _resolve(p: str, base_dir: Path) -> str:
    return p if Path(p).is_absolute() else str((base_dir / p).resolve())


def parse_detector(data, base_dir: Path, where: str) -> DetectorConfig:
    det = _build(DetectorConfig, data, where)
    for attr in ("model_path", "truth_path"):           # paths are relative to the config file
        p = getattr(det, attr)
        if p:
            setattr(det, attr, _resolve(p, base_dir))
    det.models = [parse_detector(m, base_dir, f"{where}.models[{i}]") for i, m in enumerate(det.models)]
    if det.kind == "multi" and not det.models:
        raise ConfigError(f"{where}: kind 'multi' needs a list of models")
    return det


def parse_camera(data: dict, base_dir: Path = Path(".")) -> CameraConfig:
    for key in ("id", "name", "source"):
        if key not in data:
            raise ConfigError(f"camera config is missing '{key}'")
    rules = {k: RuleConfig(**vars(v)) for k, v in DEFAULT_RULES.items()}
    for name, r in (data.get("rules") or {}).items():
        if name not in DEFAULT_RULES:
            raise ConfigError(f"unknown rule '{name}' (known: {sorted(DEFAULT_RULES)})")
        merged = dict(vars(rules[name]))
        params = dict(merged["params"])
        params.update((r or {}).get("params", {}))
        merged.update({k: v for k, v in (r or {}).items() if k != "params"})
        merged["params"] = params
        rules[name] = _build(RuleConfig, merged, f"rules.{name}")
    zones = [_build(Zone, z, f"zones[{i}]") for i, z in enumerate(data.get("zones") or [])]
    for i, z in enumerate(zones):
        _validate_zone(z, i)

    det = parse_detector(data.get("detector"), base_dir, "detector")
    pose = _build(PoseConfig, data.get("pose"), "pose")
    if pose.model_path:
        pose.model_path = _resolve(pose.model_path, base_dir)
    source = os.path.expandvars(str(data["source"]))      # rtsp://...${CAM_PASS}@... keeps passwords out of files
    if "${" in source:
        raise ConfigError(f"camera '{data['id']}': environment variable in source is not set: {data['source']}")
    if "://" not in source and not source.isdigit() and not Path(source).is_absolute():
        source = str((base_dir / source).resolve())

    return CameraConfig(
        id=str(data["id"]), name=str(data["name"]), source=source,
        out_dir=data.get("out_dir", "outbox"), realtime=bool(data.get("realtime", False)),
        process_fps=data.get("process_fps"),
        detector=det,
        tracker=_build(TrackerConfig, data.get("tracker"), "tracker"),
        ppe=_build(PPEConfig, data.get("ppe"), "ppe"),
        rules=rules, zones=zones,
        privacy=_build(PrivacyConfig, data.get("privacy"), "privacy"),
        clips=_build(ClipConfig, data.get("clips"), "clips"),
        pose=pose,
    )


def load_camera(path: str | Path) -> CameraConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return parse_camera(data, base_dir=path.parent)
