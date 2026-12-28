"""Clean furniture from a few boxes, to replace an object's rough scanned mesh. See SHAPES.md.

    python sim/mujoco/shapes.py look  out/<scan> desk_1     # photos and plan/front/side views of the scanned points
    python sim/mujoco/shapes.py fit   out/<scan> desk_1     # nudge the shape file onto the scan, then check
    python sim/mujoco/shapes.py check out/<scan> desk_1     # score the shape file and draw it over the photos

A shape file is out/<scan>/objects/shapes/<name>.json (map metres, Z up, floor at 0):
    {"origin": [x, y], "yaw": degrees, "parts": [{"name": "top", "center": [x, y, z], "size": [x, y, z]}]}
Part centers are relative to origin and turned by yaw.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh


def shape_path(objects_dir, name):
    return Path(objects_dir) / "shapes" / f"{name}.json"


def part_meshes(shape):
    """One box mesh per part, in map coordinates."""
    turn = trimesh.transformations.rotation_matrix(math.radians(shape.get("yaw", 0)), [0, 0, 1])
    turn[:2, 3] = shape["origin"]
    return [trimesh.creation.box(p["size"], trimesh.transformations.translation_matrix(p["center"])).apply_transform(turn)
            for p in shape["parts"]]


def apply_shape(body, objects_dir):
    """For build_snapped_scene.py: if the object has a shape file, use its boxes to draw and collide with it."""
    path = shape_path(objects_dir, body["info"]["name"])
    if not path.exists():
        return body
    meshes = part_meshes(json.loads(path.read_text()))
    whole = trimesh.util.concatenate(meshes)
    c = np.append(whole.bounds.mean(0)[:2], whole.bounds[0, 2])
    colour = np.median(body["col"][:, :3], axis=0)
    return dict(body, center=c, v=whole.vertices - c, f=np.array(whole.faces), col=np.tile(colour, (len(whole.vertices), 1)),
                pieces=[(np.array(m.vertices) - c, np.array(m.faces)) for m in meshes])


def scanned_points(scan, name):
    info = next(o for o in json.loads((scan / "objects" / "objects.json").read_text()) if o["name"] == name)
    d = np.load(scan / "objects" / "objects.npz")
    return info, (d["keys"][d["owner"] == info["id"]] + 0.5) * float(d["voxel_size"])


def score(points, meshes, tol=0.05):
    """(share of scanned points near the shape, share of the shape's surface near a scanned point)."""
    from scipy.spatial import cKDTree
    surf = np.concatenate([trimesh.sample.sample_surface(m, max(200, int(m.area * 1500)), seed=0)[0] for m in meshes])
    return (float((cKDTree(surf).query(points)[0] < tol).mean()),
            float((cKDTree(points).query(surf)[0] < tol).mean()))


def fit(points, shape, slack=0.12, tol=0.05):
    """Nudges the shape onto the points: its place, turn, and each part's center and size, by at most `slack` m (30 deg)."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree
    n = len(shape["parts"])
    x0 = np.r_[shape["origin"], shape.get("yaw", 0), np.ravel([p["center"] + p["size"] for p in shape["parts"]])]
    low, high = x0 - slack, x0 + slack
    low[2], high[2] = x0[2] - 30, x0[2] + 30
    low[3:] = np.where(np.tile([0, 0, 0, 1, 1, 1], n), np.maximum(low[3:], np.minimum(x0[3:], 0.03)), low[3:])   # no vanishing parts
    tree = cKDTree(points)
    rng = np.random.default_rng(0)
    u = [(rng.integers(0, 3, 250), rng.choice([-0.5, 0.5], 250), rng.random((250, 3)) - 0.5) for _ in range(n)]

    def unpack(x):
        q = x[3:].reshape(n, 6)
        return dict(origin=x[:2].tolist(), yaw=float(x[2]), parts=[dict(p, center=r[:3].tolist(), size=r[3:].tolist()) for p, r in zip(shape["parts"], q)])

    def residuals(x):
        a, q = math.radians(x[2]), x[3:].reshape(n, 6)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        o = np.r_[x[:2], 0]
        local = (points - o) @ R
        d = np.full(len(points), np.inf)
        surface = []
        for (axis, side, v), r in zip(u, q):
            w = np.abs(local - r[:3]) - r[3:] / 2
            d = np.minimum(d, np.abs(np.linalg.norm(np.maximum(w, 0), axis=1) + np.minimum(w.max(1), 0)))
            v = v.copy(); v[np.arange(len(v)), axis] = side
            surface.append((v * r[3:] + r[:3]) @ R.T + o)
        back = tree.query(np.concatenate(surface))[0]
        return np.r_[np.minimum(d, 3 * tol) / math.sqrt(len(d)), np.minimum(back, 3 * tol) / math.sqrt(len(back))]

    r = least_squares(residuals, x0, bounds=(low, high), loss="soft_l1", f_scale=0.002, max_nfev=200, diff_step=1e-3)
    out = unpack(r.x)
    for p in out["parts"]:
        bottom, top = p["center"][2] - p["size"][2] / 2, p["center"][2] + p["size"][2] / 2
        if bottom < 0.25:                       # the scan rarely sees the last bit above the floor
            p["center"][2], p["size"][2] = top / 2, top
        p["center"], p["size"] = [round(c, 3) for c in p["center"]], [round(c, 3) for c in p["size"]]
    return dict(out, origin=[round(c, 3) for c in out["origin"]], yaw=round(out["yaw"], 1))


def photos(scan, points, meshes=(), n=4):
    """The n frames that see the object best (spread over the walk), with its points or its shape drawn on."""
    import cv2
    cams = json.loads((scan / "robot" / "cameras_metric.json").read_text())
    lo, hi = points.min(0), points.max(0)
    seen = []
    for i, c in enumerate(cams):
        p = points @ np.array(c["R"]).T + c["t"]
        uv = p[:, :2] / np.maximum(p[:, 2:], 1e-6) * [c["fx"], c["fy"]] + [c["w"] / 2, c["h"] / 2]
        inside = (p[:, 2] > 0.3) & (uv >= 0).all(1) & (uv[:, 0] < c["w"]) & (uv[:, 1] < c["h"])
        seen.append(inside.mean())
    part = max(1, len(cams) // n)
    best = [max(range(k, min(k + part, len(cams))), key=lambda i: seen[i]) for k in range(0, part * n, part)]
    tiles = []
    for i in best:
        c = cams[i]
        img = cv2.imread(str(scan / "frames" / c["name"]))
        img = cv2.resize(img, (c["w"], c["h"]))
        for m in meshes:
            for a, b in m.vertices[m.face_adjacency_edges[m.face_adjacency_angles > 0.1]]:
                e = a + np.linspace(0, 1, 40)[:, None] * (b - a)
                p = e @ np.array(c["R"]).T + c["t"]
                if (p[:, 2] > 0.2).all():
                    uv = p[:, :2] / p[:, 2:] * [c["fx"], c["fy"]] + [c["w"] / 2, c["h"] / 2]
                    cv2.polylines(img, [uv.astype(np.int32)], False, (0, 255, 0), 2)
        if not meshes:
            p = points @ np.array(c["R"]).T + c["t"]
            p = p[p[:, 2] > 0.3]
            for u, v in (p[:, :2] / p[:, 2:] * [c["fx"], c["fy"]] + [c["w"] / 2, c["h"] / 2]).astype(int):
                cv2.circle(img, (int(u), int(v)), 1, (0, 255, 255), -1)
        cv2.putText(img, c["name"], (20, 40), 0, 1, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (640, 480)))       # as filmed: a phone held upright shows up sideways
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])


def views(points, meshes=()):
    """Plan, front and side views of the points (black) and the shape's edges (green), 10 cm grid."""
    import cv2
    lo, hi = points.min(0) - 0.2, points.max(0) + 0.2
    lo[2] = min(lo[2], -0.05)
    px, tiles = 300, []
    for title, a, b in (("plan x-y", 0, 1), ("front x-z", 0, 2), ("side y-z", 1, 2)):
        w, h = int((hi[a] - lo[a]) * px), int((hi[b] - lo[b]) * px)
        img = np.full((h, w, 3), 255, np.uint8)
        at = lambda q: np.stack([(q[..., a] - lo[a]) * px, h - (q[..., b] - lo[b]) * px], -1).astype(np.int32)
        for axis, size in ((a, w), (b, h)):
            for g in np.arange(math.ceil(lo[axis] * 10) / 10, hi[axis], 0.1):
                q = int((g - lo[axis]) * px)
                label = f"{g:.1f}"
                if axis == a:
                    cv2.line(img, (q, 0), (q, h), (225, 225, 225), 1); cv2.putText(img, label, (q + 1, h - 3), 0, 0.3, (120, 120, 120))
                else:
                    cv2.line(img, (0, h - q), (w, h - q), (225, 225, 225), 1); cv2.putText(img, label, (2, h - q - 2), 0, 0.3, (120, 120, 120))
        for u, v in at(points):
            cv2.circle(img, (int(u), int(v)), 2, (40, 40, 40), -1)
        for m in meshes:
            cv2.polylines(img, list(at(m.vertices[m.face_adjacency_edges[m.face_adjacency_angles > 0.1]])), False, (0, 160, 0), 2)
        cv2.putText(img, title, (10, 20), 0, 0.6, (0, 0, 200), 1)
        tiles.append(img)
    H = max(t.shape[0] for t in tiles)
    return np.hstack([cv2.copyMakeBorder(t, 0, H - t.shape[0], 0, 20, 0, value=(255, 255, 255)) for t in tiles])


def main():
    import cv2
    what, scan, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    info, points = scanned_points(scan, name)
    out = scan / "objects" / "shapes" / name
    out.mkdir(parents=True, exist_ok=True)
    meshes = []
    if what == "fit":
        path = shape_path(scan / "objects", name)
        shape = json.loads(path.read_text())
        path.with_suffix(".before_fit.json").write_text(json.dumps(shape, indent=1))
        path.write_text(json.dumps(fit(points, shape), indent=1))
        what = "check"
    if what == "check":
        meshes = part_meshes(json.loads(shape_path(scan / "objects", name).read_text()))
        covered, supported = score(points, meshes)
        print(f"{name}: {len(meshes)} parts | scan points near shape {covered:.0%} | shape surface near scan {supported:.0%}")
    cv2.imwrite(str(out / f"{what}_photos.jpg"), photos(scan, points, meshes))
    cv2.imwrite(str(out / f"{what}_views.png"), views(points, meshes))
    print(f"{name}: {info['label']}, {len(points)} points, x {points[:, 0].min():.2f}..{points[:, 0].max():.2f}, "
          f"y {points[:, 1].min():.2f}..{points[:, 1].max():.2f}, z {points[:, 2].min():.2f}..{points[:, 2].max():.2f} -> {out}")


if __name__ == "__main__":
    main()
