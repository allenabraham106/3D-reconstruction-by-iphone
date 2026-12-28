"""What a furniture model script uses (see START_HERE.md). `from kit import *` inside <work>/models/<name>.py.

All coordinates are world coordinates of the scan: metres, z up, floor at z = 0. Colours are BGR (as OpenCV reads them).
Pixel positions are (u, v) in the UPRIGHT picture of a frame, the one `tool.py view` shows.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import trimesh

__all__ = ["cv2", "np", "math", "trimesh", "Z", "Obj", "Frame", "frame", "upright", "project", "ray", "on", "tri", "crop",
           "med", "sample", "smooth", "rng", "BRIEF", "cams"]

WORK = Path(os.environ["FURNITURE_WORK"])                       # <scan>/<tag>_furniture
SCAN = WORK.parent
CAMS = json.loads((SCAN / "robot" / "cameras_metric.json").read_text())
BRIEF = json.loads((WORK / "brief.json").read_text())           # every detected object: label, center, size, frames
Z = np.array([0, 0, 1.0])
rng = np.random.default_rng(5)


def cams():
    return CAMS


def frame(i):
    """Frame i as filmed (may be sideways)."""
    c = CAMS[i]
    return cv2.resize(cv2.imread(str(SCAN / "frames" / c["name"])), (c["w"], c["h"]))


def _turns(i):
    """np.rot90 count that puts world up at the top of the picture."""
    x, y = np.array(CAMS[i]["R"])[:, 2][:2]                      # world Z in camera coords (x right, y down)
    if abs(y) > abs(x):
        return 0 if y < 0 else 2
    return 1 if x > 0 else 3


def upright(i):
    return np.rot90(frame(i), _turns(i)).copy()


def _to_filmed(i, u, v):
    k = _turns(i); dims = [(CAMS[i]["w"], CAMS[i]["h"])]
    for _ in range(k):
        dims.append(dims[-1][::-1])
    for n in range(k, 0, -1):
        u, v = dims[n - 1][0] - 1 - v, u
    return u, v


def project(i, pts):
    """World points (n, 3) -> (upright pixels (n, 2), depth (n,)). Pixels mean nothing where depth <= 0."""
    c = CAMS[i]
    p = np.atleast_2d(pts) @ np.array(c["R"]).T + c["t"]
    uv = p[:, :2] / np.maximum(p[:, 2:], 1e-6) * [c["fx"], c["fy"]] + [c["w"] / 2, c["h"] / 2]
    w, h = c["w"], c["h"]
    for _ in range(_turns(i)):                                  # same turn the picture gets
        uv = np.stack([uv[:, 1], w - 1 - uv[:, 0]], 1)
        w, h = h, w
    return uv, p[:, 2]


def ray(i, u, v):
    """(camera position, direction) through an upright pixel."""
    u, v = _to_filmed(i, u, v)
    c = CAMS[i]
    d = np.array([(u - c["w"] / 2) / c["fx"], (v - c["h"] / 2) / c["fy"], 1.0]) @ np.array(c["R"])
    return -np.array(c["t"]) @ np.array(c["R"]), d


def on(i, u, v, normal, point):
    """Where the pixel's ray meets the plane through `point` with `normal`. on(i, u, v, Z, (0, 0, h)) = at height h."""
    o, d = ray(i, u, v); n = np.array(normal, float)
    return o + d * ((np.array(point) - o) @ n) / (d @ n)


def tri(*observations):
    """The point seen at (frame, u, v) in two or more frames -> (xyz, how far the rays miss each other, m).
    Prints the widest angle between the rays: under about 15 degrees the distance is unreliable whatever the miss."""
    A = np.zeros((3, 3)); b = np.zeros(3); rays = []
    for i, u, v in observations:
        o, d = ray(i, u, v); d = d / np.linalg.norm(d); P = np.eye(3) - np.outer(d, d)
        A += P; b += P @ o; rays.append((o, d))
    x = np.linalg.solve(A, b)
    spread = max(math.degrees(math.acos(min(abs(float(p @ q)), 1.0))) for _, p in rays for _, q in rays)
    print(f"tri: rays {spread:.0f} degrees apart" + ("  (too close together, do not trust)" if spread < 15 else ""))
    return x, float(max(np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (x - o)) for o, d in rays))


def crop(i, quad, gain=1.08, max_side=340):
    """The picture inside a 4-corner outline (top-left, top-right, bottom-right, bottom-left) of frame i, straightened."""
    q = np.array(quad, np.float32)
    w = max(int(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))), 16)
    h = max(int(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))), 16)
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    img = cv2.warpPerspective(upright(i), M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    k = min(1.0, max_side / max(w, h))
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return np.clip(img * gain, 0, 255).astype(np.uint8)


def med(img):
    return np.median(img.reshape(-1, 3), 0)


def sample(i, u, v, r=6):
    """Median colour around an upright pixel."""
    return med(upright(i)[max(int(v) - r, 0):int(v) + r, max(int(u) - r, 0):int(u) + r])


def smooth(pts, n):
    """A smooth curve (Catmull-Rom) through the points, n samples."""
    P = np.array(pts, float); P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); out = []
    for t in np.linspace(0, len(pts) - 1 - 1e-9, n):
        i = int(t); u = t - i; p0, p1, p2, p3 = P[i:i + 4]
        out.append(.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    return np.array(out)


class Frame:
    """A vertical reference plane for one piece of furniture: s runs along it, z is up, depth goes into it."""

    def __init__(self, origin, direction):
        self.o = np.array([origin[0], origin[1], 0.0])
        self.d = np.array([direction[0], direction[1], 0.0]); self.d /= np.linalg.norm(self.d)
        self.n = np.array([-self.d[1], self.d[0], 0.0])

    def p(self, s, z, depth=0.0):
        return self.o + s * self.d + depth * self.n + z * Z

    def px(self, i, u, v, depth=0.0):
        return on(i, u, v, self.n, self.o + depth * self.n)


class Obj:
    """One thing in the room: a textured mesh, the boxes that collide for it, and what to do with it.

    name    a detected object from brief.json (replaces it), or a new name for something the detector missed
    movable False for what should never be pushed (wall shelf, built-in)
    mass    kg as it stands in the room, contents included
    friction  sliding friction on this floor, if the usual value for its label is wrong
    label   what it is ("chair", "desk", ...), sets friction and typical weight
    """

    SIZE = 2048

    def __init__(self, name, label=None, movable=True, mass=None, friction=None):
        self.name, self.movable, self.mass, self.friction = name, movable, mass, friction
        self.label = label or BRIEF["objects"].get(name, {}).get("label", name.rsplit("_", 1)[0])
        self.atlas = np.zeros((self.SIZE, self.SIZE, 3), np.uint8); self.x = self.y = 4; self.row = 0
        self.v, self.t, self.f, self.cache, self.boxes = [], [], [], {}, []

    # ---- paint
    def tex(self, img):
        """Puts a picture into the object's texture; returns a handle to pass to the shape calls."""
        h, w = img.shape[:2]
        if self.x + w + 8 > self.SIZE:
            self.x, self.y, self.row = 4, self.y + self.row + 8, 0
        assert self.y + h + 4 <= self.SIZE and w + 8 <= self.SIZE, "texture full: use smaller crops"
        x, y = self.x, self.y
        self.atlas[y - 4:y + h + 4, x - 4:x + w + 4] = cv2.copyMakeBorder(img, 4, 4, 4, 4, cv2.BORDER_REPLICATE)
        self.x += w + 8; self.row = max(self.row, h)
        return (x + 1, y + 1, w - 2, h - 2)

    def col(self, bgr, grain=.04, wood=False):
        """A plain (or wood grain) colour."""
        key = (tuple(int(c) for c in bgr), wood, grain)
        if key not in self.cache:
            n = rng.standard_normal((160 if wood else 16, 4 if wood else 16)).astype(np.float32)
            n = cv2.resize(n, (160, 160) if wood else (48, 48), interpolation=cv2.INTER_CUBIC)[..., None]
            self.cache[key] = self.tex(np.clip(np.array(bgr, np.float32) * (1 + n * (.07 if wood else grain)), 0, 255).astype(np.uint8))
        return self.cache[key]

    # ---- shapes (paint `r` comes from col() or tex())
    def face(self, P, UV, r):
        """Polygon P (n,3) with UV (n,2) in 0..1 of r, counter-clockwise seen from outside."""
        x, y, w, h = r; k = len(self.v)
        for p, (u, v) in zip(P, UV):
            self.v.append(np.array(p, float))
            self.t.append(((x + min(max(u, 0), 1) * w) / self.SIZE, 1 - (y + min(max(v, 0), 1) * h) / self.SIZE))
        for j in range(1, len(P) - 1):
            self.f.append((k, k + j, k + j + 1))

    def grid(self, P, r, UV=None):
        """A sheet of points (m, n, 3): cloth, cushions, curved panels. Drawn from both sides."""
        P = np.asarray(P, float); m, n = P.shape[:2]
        if UV is None:
            UV = np.dstack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m)))
        for i in range(m - 1):
            for j in range(n - 1):
                idx = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
                self.face([P[a] for a in idx], [UV[a] for a in idx], r)
                self.face([P[a] for a in idx[::-1]], [UV[a] for a in idx[::-1]], r)

    def solid(self, V, F, r):
        """A closed triangle mesh."""
        V = np.asarray(V, float)
        vol = sum(np.dot(V[a] - V[0], np.cross(V[b] - V[0], V[c] - V[0])) for a, b, c in F)
        lo, ext = V.min(0), np.maximum(np.ptp(V, axis=0), 1e-6)
        for f in F:
            f = list(f) if vol > 0 else list(f)[::-1]
            p = V[f]; ax = int(np.argmax(np.abs(np.cross(p[1] - p[0], p[2] - p[0]))))
            a, b = [i for i in (2, 0, 1) if i != ax]              # grain runs up
            self.face(p, np.stack([(p[:, b] - lo[b]) / max(ext[b], .5), (p[:, a] - lo[a]) / max(ext[a], .5)], 1), r)

    def hull(self, pts, r):
        t = trimesh.convex.convex_hull(np.asarray(pts, float))
        self.solid(t.vertices, t.faces, r)

    def loft(self, rings, r):
        """A solid through a list of rings with the same number of corners: legs, rails, shaped boards."""
        rings = np.asarray(rings, float); k, n = rings.shape[:2]
        F = []
        for i in range(k - 1):
            for j in range(n):
                a, b = i * n + j, i * n + (j + 1) % n
                F += [(a, b, b + n), (a, b + n, a + n)]
        F += [(0, j + 1, j) for j in range(1, n - 1)]
        F += [((k - 1) * n, (k - 1) * n + j, (k - 1) * n + j + 1) for j in range(1, n - 1)]
        self.solid(rings.reshape(-1, 3), F, r)

    def prism(self, front, back, r, front_r=None):
        """Two matching polygons (n,3). With front_r and 4 corners (tl, tr, br, bl) the front shows that picture."""
        front, back = np.asarray(front, float), np.asarray(back, float); n = len(front)
        V = np.vstack([front, back]); c = V.mean(0)
        polys = [list(range(n)), list(range(n, 2 * n))[::-1]] + [[i, i + n, (i + 1) % n + n, (i + 1) % n] for i in range(n)]
        for k, idx in enumerate(polys):
            p = V[idx]; nrm = sum(np.cross(p[i] - p[0], p[i + 1] - p[0]) for i in range(1, len(p) - 1))
            if nrm @ (p.mean(0) - c) < 0:
                idx = idx[::-1]
            p = V[idx]
            if k == 0 and front_r is not None:
                corner = [[0, 0], [1, 0], [1, 1], [0, 1]]
                self.face(p, [corner[i] for i in idx], front_r)
            else:
                self.face(p, [[(i in (1, 2)) * .3, (i in (2, 3)) * .3] for i in range(len(p))], r)

    def box(self, o, ax, ay, az, r):
        """Box with corner o and three edge vectors."""
        o = np.asarray(o, float)
        self.hull([o + i * np.asarray(ax) + j * np.asarray(ay) + k * np.asarray(az) for i in (0, 1) for j in (0, 1) for k in (0, 1)], r)

    def cyl(self, a, b, radius, r, r1=None, n=18):
        a, b = np.asarray(a, float), np.asarray(b, float); d = (b - a) / np.linalg.norm(b - a)
        u = np.cross(d, [1, 0, 0] if abs(d[0]) < .9 else [0, 1, 0]); u /= np.linalg.norm(u); v = np.cross(d, u)
        th = np.linspace(0, 2 * math.pi, n, endpoint=False); ring = np.cos(th)[:, None] * u + np.sin(th)[:, None] * v
        self.hull(np.vstack([a + ring * radius, b + ring * (radius if r1 is None else r1)]), r)

    def tube(self, pts, radius, r, n=8):
        for a, b in zip(pts[:-1], pts[1:]):
            self.cyl(a, b, radius, r, n=n)

    def ball(self, c, radius, r, scale=(1, 1, 1)):
        t = trimesh.creation.icosphere(2, radius)
        self.solid(t.vertices * scale + c, t.faces, r)

    # ---- collision
    def collide(self, center, size, yaw=0.0):
        """One collision box: centre (x, y, z), full size along its own axes, turned `yaw` degrees about z.
        Use a few boxes that follow the shape (legs, seat, back), so things can go under and against it."""
        self.boxes.append(dict(center=[float(x) for x in center], size=[float(x) for x in size], yaw=float(yaw)))

    def save(self):
        assert self.f, f"{self.name}: nothing was built"
        assert self.boxes, f"{self.name}: no collision boxes, call collide()"
        out = WORK / "built"; out.mkdir(exist_ok=True)
        with open(out / f"{self.name}.obj", "w") as fh:
            fh.write(f"o {self.name}\n")
            fh.writelines("v %.5f %.5f %.5f\n" % tuple(p) for p in self.v)
            fh.writelines("vt %.6f %.6f\n" % t for t in self.t)
            fh.writelines(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n" for a, b, c in self.f)
        cv2.imwrite(str(out / f"{self.name}.png"), self.atlas)
        (out / f"{self.name}.json").write_text(json.dumps(dict(name=self.name, label=self.label, movable=self.movable,
                                                              mass=self.mass, friction=self.friction, boxes=self.boxes), indent=1))
        V = np.array(self.v)
        print(f"saved {self.name}: {len(self.f)} faces, {len(self.boxes)} collision boxes, spans {np.round(V.min(0), 2)} to {np.round(V.max(0), 2)}")
