"""Camera settings that can be changed from the dashboard, and advice from reviews.

Settings: zones and a whitelisted set of rule settings, validated here so a typo in the
dashboard can never push something the site computer cannot run.

Advice: when reviews show a camera and rule raising too many false alarms, suggest a concrete
settings change (that the dashboard can apply in one click) and say why.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Optional

RULE_DEFAULTS = {          # must match the edge's defaults (edge/safesight_edge/config.py)
    "ppe": {"enabled": True, "min_duration_s": 3.0, "vote_ratio": 0.7, "cooldown_s": 60.0,
            "params": {"required": ["helmet", "vest"], "min_person_height_px": 60}},
    "zone": {"enabled": True, "min_duration_s": 1.0, "vote_ratio": 0.8, "cooldown_s": 30.0, "params": {}},
    "fall": {"enabled": True, "min_duration_s": 2.0, "vote_ratio": 0.8, "cooldown_s": 60.0, "params": {}},
    "posture": {"enabled": True, "min_duration_s": 2.0, "vote_ratio": 0.7, "cooldown_s": 120.0,
                "params": {"back_deg": 50.0}},
}
LIMITS = {"min_duration_s": (0.5, 60.0), "vote_ratio": (0.3, 1.0), "cooldown_s": (0.0, 3600.0)}
PARAM_LIMITS = {"min_person_height_px": (20, 600), "back_deg": (30.0, 80.0)}
PPE_ITEMS = {"helmet", "vest"}


class ConfigError(ValueError):
    pass


def validate_config(cfg: dict) -> dict:
    """Return a clean copy of a camera config, or raise ConfigError explaining what is wrong."""
    if not isinstance(cfg, dict):
        raise ConfigError("config must be an object")
    unknown = set(cfg) - {"zones", "rules"}
    if unknown:
        raise ConfigError(f"unknown keys {sorted(unknown)}")
    zones = []
    names = set()
    for i, z in enumerate(cfg.get("zones") or []):  # no "zones" key: the site keeps its own zones
        name = str(z.get("name", "")).strip()
        if not name or len(name) > 60:
            raise ConfigError(f"zone {i + 1}: name must be 1-60 characters")
        if name in names:
            raise ConfigError(f"zone name '{name}' is used twice")
        names.add(name)
        pts = z.get("polygon") or []
        if not 3 <= len(pts) <= 32:
            raise ConfigError(f"zone '{name}': needs 3 to 32 points")
        clean = []
        for p in pts:
            if not (isinstance(p, (list, tuple)) and len(p) == 2):
                raise ConfigError(f"zone '{name}': points must be [x, y]")
            x, y = float(p[0]), float(p[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) or math.isnan(x) or math.isnan(y):
                raise ConfigError(f"zone '{name}': points must be inside the image (0 to 1)")
            clean.append([round(x, 4), round(y, 4)])
        if abs(_area(clean)) < 1e-4:
            raise ConfigError(f"zone '{name}': the area is too small (points in a line?)")
        zones.append({"name": name, "polygon": clean, "kind": "restricted"})

    rules = {}
    for rname, r in (cfg.get("rules") or {}).items():
        if rname not in RULE_DEFAULTS:
            raise ConfigError(f"unknown rule '{rname}'")
        out = {}
        for k, v in (r or {}).items():
            if k == "enabled":
                out[k] = bool(v)
            elif k in LIMITS:
                lo, hi = LIMITS[k]
                v = float(v)
                if not lo <= v <= hi:
                    raise ConfigError(f"{rname}.{k} must be between {lo} and {hi}")
                out[k] = v
            elif k == "params":
                params = {}
                for pk, pv in (v or {}).items():
                    if pk == "required" and rname == "ppe":
                        items = list(dict.fromkeys(pv))
                        if not items or not set(items) <= PPE_ITEMS:
                            raise ConfigError(f"ppe.required must be a non-empty list of {sorted(PPE_ITEMS)}")
                        params[pk] = items
                    elif pk in PARAM_LIMITS and pk in RULE_DEFAULTS[rname]["params"]:
                        lo, hi = PARAM_LIMITS[pk]
                        pv = float(pv)
                        if not lo <= pv <= hi:
                            raise ConfigError(f"{rname}.{pk} must be between {lo} and {hi}")
                        params[pk] = pv
                    else:
                        raise ConfigError(f"{rname}: setting '{pk}' cannot be changed from the dashboard")
                out["params"] = params
            else:
                raise ConfigError(f"{rname}: setting '{k}' cannot be changed from the dashboard")
        rules[rname] = out
    out_cfg = {"rules": rules}
    if cfg.get("zones") is not None:
        out_cfg["zones"] = zones
    return out_cfg


def effective_rule(config: Optional[dict], rule: str) -> dict:
    base = {**RULE_DEFAULTS[rule], "params": dict(RULE_DEFAULTS[rule]["params"])}
    over = ((config or {}).get("rules") or {}).get(rule) or {}
    base.update({k: v for k, v in over.items() if k != "params"})
    base["params"].update(over.get("params") or {})
    return base


def _area(poly) -> float:
    return 0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]))


def edge_distance(pt, poly) -> float:
    """Distance (in image fractions) from a point to the nearest edge of a polygon."""
    px, py = pt
    best = 9.0
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        dx, dy = x2 - x1, y2 - y1
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy or 1e-12)))
        best = min(best, math.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))
    return best


def advise(events: list, cameras: dict, min_reviews: int = 5) -> list[dict]:
    """events: dicts with site_id, camera_id, camera_name, rule, zone, box_norm, review.
    cameras: (site_id, camera_id) -> config dict or None. Returns advice, worst first."""
    groups = defaultdict(list)
    for e in events:
        groups[(e["site_id"], e["camera_id"], e["rule"])].append(e)
    out = []
    for (site, cam, rule), evs in groups.items():
        reviewed = [e for e in evs if e["review"]]
        false = [e for e in reviewed if e["review"] == "false_alarm"]
        name = evs[0]["camera_name"] or cam
        cfg = cameras.get((site, cam))
        base = {"site_id": site, "camera_id": cam, "camera_name": name, "rule": rule,
                "events": len(evs), "reviewed": len(reviewed), "false_alarms": len(false)}
        if len(reviewed) < min_reviews:
            if len(evs) >= 10 and len(reviewed) < 3:
                out.append({**base, "level": "info", "precision": None, "patch": None,
                            "message": f"{len(evs)} {rule} events but almost none reviewed: review a few "
                                       "so this camera's accuracy can be measured."})
            continue
        precision = 1 - len(false) / len(reviewed)
        if precision >= 0.7 or rule not in RULE_DEFAULTS:
            continue
        level = "high" if precision < 0.5 else "medium"
        current = effective_rule(cfg, rule)
        patch, msg = None, ""
        if rule == "zone":
            zones = {z["name"]: z["polygon"] for z in (cfg or {}).get("zones") or []}
            near = 0
            for e in false:
                b, poly = e["box_norm"], zones.get(e["zone"] or "")
                if poly and len(b) == 4 and edge_distance(((b[0] + b[2]) / 2, b[3]), poly) < 0.04:
                    near += 1
            if false and near / len(false) >= 0.5:
                msg = (f"{near} of {len(false)} false zone alarms had the person's feet within a few pixels of "
                       "the zone edge: redraw the zone edge more tightly.")
            else:
                new = min(60.0, current["min_duration_s"] + 1.0)
                patch = {"rules": {"zone": {"min_duration_s": new}}}
                msg = (f"False zone alarms are not at the edge: people pass through briefly. Require "
                       f"{new:g} s inside the zone instead of {current['min_duration_s']:g} s.")
        elif rule == "ppe":
            small = [e for e in false if len(e["box_norm"]) == 4 and e["box_norm"][3] - e["box_norm"][1] < 0.2]
            if false and len(small) / len(false) >= 0.5:
                h = int(current["params"].get("min_person_height_px", 60))
                new = min(600, h + 40)
                patch = {"rules": {"ppe": {"params": {"min_person_height_px": new}}}}
                msg = (f"Most false PPE alarms were for people far from the camera, where helmets are only a "
                       f"few pixels: only judge people taller than {new} px (now {h} px).")
            else:
                new = min(60.0, current["min_duration_s"] + 2.0)
                patch = {"rules": {"ppe": {"min_duration_s": new}}}
                msg = (f"PPE alarms on this camera are often wrong: require the item to be missing for {new:g} s "
                       f"(now {current['min_duration_s']:g} s). If it stays bad, the camera angle or light may be "
                       "the problem, or the model needs footage from this site.")
        elif rule == "fall":
            new = min(60.0, current["min_duration_s"] + 2.0)
            patch = {"rules": {"fall": {"min_duration_s": new}}}
            msg = (f"False fall alarms: someone working low (kneeling, lying under equipment)? Require {new:g} s "
                   f"on the ground (now {current['min_duration_s']:g} s).")
        elif rule == "posture":
            deg = float(current["params"].get("back_deg", 50.0))
            new = min(80.0, deg + 10)
            patch = {"rules": {"posture": {"params": {"back_deg": new}}}}
            msg = f"Posture alarms are often wrong: only flag a back bent more than {new:g} degrees (now {deg:g})."
        out.append({**base, "level": level, "precision": round(precision, 3), "patch": patch, "message": msg})
    order = {"high": 0, "medium": 1, "info": 2}
    return sorted(out, key=lambda a: (order[a["level"]], -(a["false_alarms"])))


def merge_patch(config: Optional[dict], patch: dict) -> dict:
    """Apply an advice patch to a camera config (deep merge of rules; zones unchanged)."""
    cfg = {"rules": {k: dict(v) for k, v in ((config or {}).get("rules") or {}).items()}}
    if (config or {}).get("zones") is not None:     # never invent an empty zone list: it would wipe local zones
        cfg["zones"] = list(config["zones"])
    for rname, r in (patch.get("rules") or {}).items():
        cur = cfg["rules"].setdefault(rname, {})
        for k, v in r.items():
            if k == "params":
                cur["params"] = {**(cur.get("params") or {}), **v}
            else:
                cur[k] = v
    return cfg
