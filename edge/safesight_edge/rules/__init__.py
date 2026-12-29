"""Safety rules. Each one turns per-frame track state into rare, trustworthy events."""
from __future__ import annotations

from ..config import CameraConfig
from .base import Rule, TemporalVote
from .fall_rule import FallRule
from .posture_rule import PostureRule
from .ppe_rule import PPERule
from .zone_rule import ZoneRule


def build_rules(cam: CameraConfig) -> list[Rule]:
    rules: list[Rule] = []
    if cam.rules["ppe"].enabled:
        rules.append(PPERule(cam.rules["ppe"]))
    if cam.rules["zone"].enabled and cam.zones:
        rules.append(ZoneRule(cam.rules["zone"], cam.zones))
    if cam.rules["fall"].enabled:
        rules.append(FallRule(cam.rules["fall"]))
    if cam.rules["posture"].enabled and cam.pose.enabled:
        rules.append(PostureRule(cam.rules["posture"]))
    return rules


__all__ = ["Rule", "TemporalVote", "PPERule", "ZoneRule", "FallRule", "PostureRule", "build_rules"]
