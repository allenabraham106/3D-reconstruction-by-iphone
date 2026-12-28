"""How heavy each piece of furniture is and how it grips the floor. Estimates, not measurements."""
import math

# label: (kg of a typical one, its width x depth x height in m, sliding friction on an indoor floor)
TYPICAL = {
    "couch": (60, (2.0, 0.9, 0.85), 0.6),
    "armchair": (30, (0.9, 0.9, 0.9), 0.6),
    "coffee table": (20, (1.1, 0.6, 0.45), 0.5),
    "side table": (10, (0.5, 0.5, 0.55), 0.5),
    "desk": (35, (1.4, 0.7, 0.75), 0.5),
    "dining table": (35, (1.6, 0.9, 0.75), 0.5),
    "bed": (80, (2.0, 1.5, 0.6), 0.6),
    "bookshelf": (35, (0.8, 0.35, 1.8), 0.6),
    "chair": (7, (0.55, 0.55, 0.9), 0.5),
    "office chair": (12, (0.65, 0.65, 1.0), 0.1),   # rolls on casters
    "stool": (4, (0.45, 0.45, 0.55), 0.5),
}
FRICTION = 0.5                      # anything not listed
SCALE_LIMITS = (0.6, 1.6)           # a scanned box includes clutter and misses hidden sides, so don't trust it too far


def mass_of(info):
    """kg. "mass_override" in objects.json wins; else the typical weight scaled by the scanned size."""
    if info.get("mass_override") is not None:
        return float(info["mass_override"])
    if info["label"] not in TYPICAL or "size" not in info:
        return float(info["mass"])
    kg, typical, _ = TYPICAL[info["label"]]
    ratio = (math.prod(info["size"]) / math.prod(typical)) ** 0.7       # big furniture is more hollow than small
    return kg * min(max(ratio, SCALE_LIMITS[0]), SCALE_LIMITS[1])


def friction_of(info):
    if info.get("friction_override") is not None:
        return float(info["friction_override"])
    return TYPICAL.get(info["label"], (None, None, FRICTION))[2]
