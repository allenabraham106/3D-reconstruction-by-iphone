"""Draw an object with a downloaded 3D model instead of its own mesh. Looks only: the collision pieces stay as they are.

    out/<scan>/objects/library/<name>.json  ->  {"glb": "out/objaverse/glbs/x.glb", "credit": "...", "tint": true}

The object needs a shape file (see shapes.py): the model is turned so its tall end (backrest, headboard) is where the
shape's is, and stretched to the shape's box. "turn": degrees, overrides that guess. Delete the json to go back.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh

from shapes import shape_path

ROOT = Path(__file__).resolve().parents[2]


def load(glb):
    """Vertices (Z up), faces and a colour per vertex, cut fine enough that a colour per face keeps the texture."""
    V, F, C, n = [], [], [], 0
    for g in trimesh.load(glb, force="scene").dump():
        v, f = np.asarray(g.vertices, float), np.asarray(g.faces)
        material = getattr(g.visual, "material", None)
        image = getattr(material, "baseColorTexture", None)
        uv = getattr(g.visual, "uv", None)
        if image is None or uv is None:
            factor = getattr(material, "baseColorFactor", None)
            uv = None
        else:
            uv = np.asarray(uv, float)
        while len(f) * 4 <= 200000:
            if uv is None:
                v, f = trimesh.remesh.subdivide(v, f)
            else:
                v, f, more = trimesh.remesh.subdivide(v, f, vertex_attributes={"uv": uv})
                uv = more["uv"]
        if uv is None:
            colour = np.tile(np.asarray(factor[:3] if factor is not None else (150, 150, 150), float), (len(v), 1))
        else:
            px = np.asarray(image.convert("RGB"), float)
            at = (np.mod(uv, 1.0) * [px.shape[1] - 1, px.shape[0] - 1]).round().astype(int)
            colour = px[px.shape[0] - 1 - at[:, 1], at[:, 0]]
        V.append(v); F.append(f + n); C.append(colour); n += len(v)
    v = np.concatenate(V)
    return np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]), np.concatenate(F), np.concatenate(C)      # glTF is Y up


def tall_end(points):
    """Which way, seen from above, the highest quarter of a thing lies from its middle."""
    lo, hi = points.min(0), points.max(0)
    top = points[points[:, 2] > hi[2] - 0.25 * (hi[2] - lo[2])]
    return (top[:, :2].mean(0) - (lo[:2] + hi[:2]) / 2) / (hi[:2] - lo[:2])


def apply_library(body, objects_dir):
    """For build_snapped_scene.py, after apply_shape."""
    name = body["info"]["name"]
    pick, shape = Path(objects_dir) / "library" / f"{name}.json", shape_path(objects_dir, name)
    if not pick.exists() or not shape.exists():
        return body
    pick, shape = json.loads(pick.read_text()), json.loads(shape.read_text())
    corners = np.array([np.array(p["center"]) + np.array(p["size"]) * (np.array(s) - 0.5)
                        for p in shape["parts"] for s in np.ndindex(2, 2, 2)])
    lo, hi = corners.min(0), corners.max(0)
    filled = np.concatenate([trimesh.creation.box(p["size"], trimesh.transformations.translation_matrix(p["center"])).sample(3000)
                             for p in shape["parts"]])
    v, f, col = load(ROOT / pick["glb"])

    def turned(deg):
        a = math.radians(deg)
        return v @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])

    def misfit(deg):                                # the right turn keeps proportions and puts the tall end where it was
        w = turned(deg)
        stretch = np.log((hi - lo) / np.ptp(w, axis=0))
        return float(np.std(stretch) - tall_end(w) @ tall_end(filled))

    w = turned(pick.get("turn", min((0, 90, 180, 270), key=misfit)))
    w = (w - w.min(0)) / np.ptp(w, axis=0) * (hi - lo) + lo
    turn = trimesh.transformations.rotation_matrix(math.radians(shape.get("yaw", 0)), [0, 0, 1])[:3, :3]
    w = w @ turn.T + [*shape["origin"], 0]
    if pick.get("tint"):                            # nudge its overall colour towards the scanned one
        col = col * np.clip(np.median(body["col"][:, :3], axis=0) / np.maximum(np.median(col, axis=0), 1), 0.6, 1.6)
    print(f"  {name}: drawn with {pick['glb']}")
    return dict(body, v=w - body["center"], f=f, col=np.clip(col, 0, 255), library=True)
