"""Paint an object's shape boxes (shapes.py) with the scanned video frames. Looks only: the boxes stay as they are.

Each box face is a rectangle of texels in one atlas. A texel takes its colour from a photo that sees that point head-on and
close, with nothing in the way (another box of the shape, or something else in the scan mesh). Texels no photo sees get the
object's flat median colour.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from shapes import shape_path

ONLY = {("2026-12-22_09-11-03", "bed_1")}     # (scan, object) painted so far; anything else keeps its flat colour
TEXEL = 0.004                                 # metres
PAD = 6                                       # texels around each face, so neighbours don't bleed in
IN_FRONT = 0.12                               # the scan this much nearer than the box: something is in the way
BEHIND = 0.35                                 # sides only: the scan this much farther means the photo shows what is past the object
                                              # (not tops: the scanned surface has holes there, and throws good photos away)
MAX_VIEWS = 8                                 # photos per face


def box_faces(shape):
    """(part, corner, right edge, down edge, outward normal) of every box face, seen from outside, in map coordinates."""
    a = math.radians(shape.get("yaw", 0))
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    origin = np.r_[shape["origin"], 0]
    X, Y, Z = np.eye(3)
    for k, p in enumerate(shape["parts"]):
        c, s = np.array(p["center"], float), np.array(p["size"], float)
        for n, right, up in ((X, Y, Z), (-X, -Y, Z), (Y, -X, Z), (-Y, X, Z), (Z, X, Y), (-Z, X, -Y)):
            r, u, d = right * (np.abs(right) @ s), up * (np.abs(up) @ s), n * (np.abs(n) @ s)
            corner = c + (d - r + u) / 2
            yield k, R @ corner + origin, R @ r, R @ -u, R @ n


def hidden_by_boxes(eye, pts, shape, gap=0.005):
    """Which points can't be seen from eye because a box of the shape is in the way (or they are inside one)."""
    a = math.radians(shape.get("yaw", 0))
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    o = (eye - np.r_[shape["origin"], 0]) @ R
    d = (pts - np.r_[shape["origin"], 0]) @ R - o
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    dist = np.linalg.norm(d, axis=1)
    out = np.zeros(len(pts), bool)
    for p in shape["parts"]:
        half = np.array(p["size"]) / 2
        t1, t2 = (np.array(p["center"]) - half - o) / d, (np.array(p["center"]) + half - o) / d
        near, far = np.minimum(t1, t2).max(1), np.maximum(t1, t2).min(1)
        out |= (near < far) & (near > 0) & (near < 1 - gap / dist)       # entered before reaching the point
    return out


class Views:
    def __init__(self, robot_dir):
        import open3d as o3d
        self.o3d = o3d
        robot_dir = Path(robot_dir)
        self.frames = robot_dir.parent / "frames"
        self.cams = json.loads((robot_dir / "cameras_metric.json").read_text())
        self.R = np.array([c["R"] for c in self.cams]); self.t = np.array([c["t"] for c in self.cams])
        self.C = -np.einsum("nij,ni->nj", self.R, self.t)
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(o3d.io.read_triangle_mesh(str(robot_dir / "mesh_metric.ply"))))
        self.cache = {}

    def image(self, i):
        if i not in self.cache:
            c = self.cams[i]
            img = cv2.resize(cv2.imread(str(self.frames / c["name"])), (c["w"], c["h"]))
            sharp = cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
            self.cache[i] = img, float(sharp)
        return self.cache[i]

    def project(self, i, pts):
        c = self.cams[i]
        p = pts @ self.R[i].T + self.t[i]
        uv = p[:, :2] / np.maximum(p[:, 2:], 1e-6) * [c["fx"], c["fy"]] + [c["w"] / 2, c["h"] / 2]
        inside = (p[:, 2] > 0.3) & (uv > 4).all(1) & (uv[:, 0] < c["w"] - 5) & (uv[:, 1] < c["h"] - 5)
        return uv, inside

    def seen(self, i, pts, normal, shape):
        """(how well photo i sees each point, 0 = not at all; where in the photo it is)."""
        uv, ok = self.project(i, pts)
        d = self.C[i] - pts
        dist = np.linalg.norm(d, axis=1)
        cos = (d @ normal) / dist
        ok &= cos > 0.25
        if ok.any():
            ok[ok] = ~hidden_by_boxes(self.C[i], pts[ok], shape)
        if ok.any():
            rays = np.concatenate([np.tile(self.C[i], (ok.sum(), 1)), -d[ok] / dist[ok, None]], 1)
            hit = self.scene.cast_rays(self.o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
            ok[ok] = (hit > dist[ok] - IN_FRONT) & (hit < dist[ok] + (np.inf if normal[2] > 0.9 else BEHIND))
        return np.where(ok, cos / np.maximum(dist, 0.6), 0.0), uv


def paint_face(views, shape, pts, normal, w, h, flat):
    """The face's picture (h, w, 3), BGR. Fills from the best photo first, then others for what is still missing."""
    img = np.zeros((h, w, 3), np.float32); have = np.zeros((h, w), bool)
    step = max(1, len(pts) // 600)
    sample = pts[::step]
    ranked = []
    for i in range(len(views.cams)):
        if (views.C[i] - pts.mean(0)) @ normal <= 0 or not views.project(i, sample)[1].any():
            continue
        score = views.seen(i, sample, normal, shape)[0]
        if (score > 0).mean() > 0.02:
            ranked.append((score.sum() * min(views.image(i)[1], 150) ** 0.5, i, score > 0))
    ranked.sort(key=lambda r: -r[0])
    covered = np.zeros(len(sample), bool)
    for _ in range(MAX_VIEWS):
        if not ranked:
            break
        k = max(range(len(ranked)), key=lambda j: ranked[j][0] * (ranked[j][2] & ~covered).sum() / max(ranked[j][2].sum(), 1))
        _, i, mask = ranked.pop(k)
        if (mask & ~covered).mean() < 0.01:
            continue
        covered |= mask
        score, uv = views.seen(i, pts, normal, shape)
        mine = (score > 0).reshape(h, w)
        mine = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
        if not mine.any():
            continue
        m = uv.reshape(h, w, 2).astype(np.float32)
        shot = cv2.remap(views.image(i)[0], m[..., 0], m[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        both = mine & have
        if both.sum() > 200:                                             # even out exposure between photos
            shot *= np.clip(np.median(img[both], 0) / np.maximum(np.median(shot[both], 0), 1), 0.7, 1.4)
        ramp = np.clip(cv2.distanceTransform(np.pad(mine, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1] / 12, 0, 1)
        if have.any():                                                   # soft edge where it meets what is painted
            old = np.clip(cv2.distanceTransform((~have).astype(np.uint8), cv2.DIST_L2, 3) / 12, 0, 1)
            blend = both & (old < 1)
            alpha = (ramp * old)[blend][:, None]
            img[blend] = img[blend] * (1 - alpha) + shot[blend] * alpha
        new = mine & ~have
        img[new] = shot[new]
        have |= mine
    if not have.any():
        return np.full((h, w, 3), flat, np.uint8), 0.0
    share = float(have.mean())
    fill = np.median(img[have], 0)
    img[~have] = fill if share > 0.3 else flat
    img = np.clip(img, 0, 255).astype(np.uint8)
    gaps = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)).astype(bool) & ~have
    if share > 0.75:                                                     # nearly whole: continue the pattern over what's left
        gaps = ~have
    if gaps.any():
        img = cv2.inpaint(img, gaps.astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return img, share


def write_photo_obj(body, objects_dir, robot_dir, out_dir, grade):
    """For build_snapped_scene.py: write <name>.obj and <name>.png with photos on the shape's faces.
    False (nothing written) if this object isn't one to paint."""
    name = body["info"]["name"]
    path = shape_path(objects_dir, name)
    if (Path(robot_dir).resolve().parent.name, name) not in ONLY or not path.exists():
        return False
    shape = json.loads(path.read_text())
    views = Views(robot_dir)
    flat = np.clip(np.median(body["col"][:, :3], axis=0), 0, 255).astype(np.uint8)[::-1]     # BGR
    faces = []
    for part, corner, right, down, normal in box_faces(shape):
        w, h = (max(int(np.ceil(np.linalg.norm(e) / TEXEL)), 8) for e in (right, down))
        x, y = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
        pts = corner + x.reshape(-1, 1) * right + y.reshape(-1, 1) * down
        pic, share = paint_face(views, shape, pts, normal, w, h, flat)
        faces.append((corner, right, down, pic))
        side = ("+x", "-x", "+y", "-y", "top", "bottom")[(len(faces) - 1) % 6]
        print(f"  {name} {shape['parts'][part]['name']:<10} {side:<6} {share:4.0%} from photos")

    # shelf-pack the faces, tallest first
    width = max(1024, max(p.shape[1] for *_, p in faces) + 2 * PAD)
    at, x, y, row = [None] * len(faces), 0, 0, 0
    for i in sorted(range(len(faces)), key=lambda i: -faces[i][3].shape[0]):
        h, w = faces[i][3].shape[:2]
        if x + w + 2 * PAD > width:
            x, y, row = 0, y + row, 0
        at[i] = (x + PAD, y + PAD)
        x, row = x + w + 2 * PAD, max(row, h + 2 * PAD)
    height = y + row
    atlas = np.full((height, width, 3), flat, np.uint8)
    for (*_, pic), (px, py) in zip(faces, at):
        h, w = pic.shape[:2]
        atlas[py - PAD:py + h + PAD, px - PAD:px + w + PAD] = cv2.copyMakeBorder(pic, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    atlas = grade(cv2.cvtColor(atlas, cv2.COLOR_BGR2RGB))                # same colour grade as the rest of the room
    cv2.imwrite(str(Path(out_dir) / f"{name}.png"), cv2.cvtColor(atlas, cv2.COLOR_RGB2BGR))

    with open(Path(out_dir) / f"{name}.obj", "w") as fh:
        fh.write(f"o {name}\n")
        for k, ((corner, right, down, pic), (px, py)) in enumerate(zip(faces, at)):
            h, w = pic.shape[:2]
            for dx, dy in ((0, 0), (0, 1), (1, 1), (1, 0)):              # top left, then counter-clockwise from outside
                p = corner + dx * right + dy * down - body["center"]
                fh.write(f"v {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}\nvt {(px + dx * w) / width:.6f} {1 - (py + dy * h) / height:.6f}\n")
            a, b, c, d = range(4 * k + 1, 4 * k + 5)
            fh.write(f"f {a}/{a} {b}/{b} {c}/{c}\nf {a}/{a} {c}/{c} {d}/{d}\n")
    return True
