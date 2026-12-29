"""Flat walls and floor textured from the video, in place of the ragged scan shell. CPU only; looks only, collision stays.

  python paint_walls.py <scene_dir> <robot_dir>      (build_snapped_scene.py runs it itself when the scan has photos)

Each wall slab gets a picture: every point of it takes its colour from the sharpest, most head-on photos that can see it,
and what no photo saw is filled smoothly. Pieces of the scan that stand clear of the walls are kept as they are.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import trimesh

from build_snapped_scene import grade
from texture import Views

TEXEL = 0.005           # m
COARSE = 0.03           # m, grid for visibility and view choice
HEIGHT = 2.4
TOL = 0.07              # scan this much nearer than the surface: something is in front
KEEP_AREA, KEEP_REACH, WALL_MARGIN = 0.15, 0.18, 0.11       # which bits of scan furniture stay


def read_obj(path):
    v, vt, f = [], [], []
    for line in open(path):
        if line.startswith("v "):
            v.append(line.split()[1:4])
        elif line.startswith("vt "):
            vt.append(line.split()[1:3])
        elif line.startswith("f "):
            f.append([p.split("/")[0] for p in line.split()[1:4]])
    return np.array(v, float), np.array(vt, float), np.array(f, int) - 1


def walls_of(xml, floor_pts):
    """Inner face of every wall slab as a segment (left end, right end as seen from the room, inward normal)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(floor_pts)
    raw = []
    for m in re.finditer(r'<geom name="(wall_\d+)" type="box" pos="([^"]+)" size="([^"]+)" euler="([^"]+)"', xml):
        c = np.array(m[2].split(), float)[:2]
        hl, ht = np.array(m[3].split(), float)[:2]
        a = float(m[4].split()[2])
        t, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        side = [sum(tree.query(c + s * n * (ht + 0.06) + t * u * hl)[0] < 0.05 for u in np.linspace(-0.7, 0.7, 7)) for s in (1, -1)]
        if side[1] > side[0]:
            n = -n
        r = np.array([-n[1], n[0]])                          # viewer's right when facing the wall
        o = c + n * ht
        raw.append(dict(name=m[1], n=n, r=r, o=o, hl=hl, ends=[o - r * (hl - ht), o + r * (hl - ht)]))
    # join neighbours at the crossing of their inner faces, so there are no gaps or overlaps at corners
    for w in raw:
        for k in (0, 1):
            p = w["ends"][k]
            near = [(np.linalg.norm(q["ends"][1 - k] - p), q) for q in raw if q is not w]
            dist, q = min(near, key=lambda x: x[0])
            if dist > 0.35:
                continue
            A = np.column_stack([w["r"], -q["r"]])
            if abs(np.linalg.det(A)) > 0.2:
                x = w["o"] + w["r"] * np.linalg.solve(A, q["o"] - w["o"])[0]
            else:
                x = (p + q["ends"][1 - k]) / 2
            if np.linalg.norm(x - p) < 0.3:
                w.setdefault("joined", {})[k] = x
    for w in raw:
        for k, x in w.get("joined", {}).items():
            w["ends"][k] = x
    return raw


def fit_depth(w, pts, nrm):
    """Where the scanned wall really is behind the slab face: offset = a + b*along + c*z (m, positive into the room)."""
    left, right = w["ends"]
    L = np.linalg.norm(right - left); r = (right - left) / L
    s = (pts[:, :2] - left) @ r
    d = (pts[:, :2] - w["o"]) @ w["n"]
    m = (s > 0.03) & (s < L - 0.03) & (pts[:, 2] > 0.15) & (pts[:, 2] < 1.95) & (d > -0.4) & (d < 0.15) & (nrm[:, :2] @ w["n"] > 0.8)
    if m.sum() < 300:
        return np.zeros(3)
    hist, edges = np.histogram(d[m], bins=55, range=(-0.4, 0.15))
    hist = ndi.uniform_filter1d(hist.astype(float), 3)
    peaks = [i for i in range(len(hist)) if hist[i] >= 0.3 * hist.max() and hist[i] == hist[max(i - 3, 0):i + 4].max()]
    d0 = (edges[peaks[0]] + edges[peaks[0] + 1]) / 2          # the farthest strong layer: the wall, not what stands before it
    X = np.column_stack([np.ones(len(s)), s, pts[:, 2]])
    coef = np.array([d0, 0, 0])
    for thr in (0.06, 0.04, 0.03):
        inl = m & (np.abs(d - X @ coef) < thr)
        if inl.sum() < 200:
            break
        reg = np.diag([0, 3.0, 3.0]) * inl.sum() / 100
        coef = np.linalg.solve(X[inl].T @ X[inl] + reg, X[inl].T @ d[inl] + reg @ np.array([0, 0, 0]))
    return coef


class Surface:
    def __init__(self, name, corner, right, down, normal, texel=TEXEL):
        self.name, self.corner, self.right, self.down, self.normal = name, corner, right, down, normal
        self.w, self.h = (max(int(np.ceil(np.linalg.norm(e) / texel)), 8) for e in (right, down))
        self.cw, self.ch = (max(int(np.ceil(np.linalg.norm(e) / COARSE)), 3) for e in (right, down))

    def points(self, w, h):
        x, y = np.meshgrid((np.arange(w) + 0.5) / w, (np.arange(h) + 0.5) / h)
        return self.corner + x.reshape(-1, 1) * self.right + y.reshape(-1, 1) * self.down


class Painter:
    def __init__(self, robot_dir, extra_meshes):
        self.views = Views(robot_dir)
        o3d = self.views.o3d
        for v, f in extra_meshes:                             # the clean objects block the view too
            self.views.scene.add_triangles(o3d.core.Tensor(v.astype(np.float32)), o3d.core.Tensor(f.astype(np.uint32)))
        self.N = len(self.views.cams)
        self.low = {}

    def cast(self, origins, dirs):
        rays = np.concatenate([origins, dirs], 1).astype(np.float32)
        return self.views.scene.cast_rays(self.views.o3d.core.Tensor(rays))["t_hit"].numpy()

    def blurred(self, i):
        if i not in self.low:
            self.low[i] = cv2.GaussianBlur(self.views.image(i)[0], (0, 0), 9)
        return self.low[i]

    def on_scan(self, s, pts):
        """Texels where the scan has relief near the wall plane (doors, frames): use the scanned depth to look up photos."""
        if abs(s.normal[2]) > 0.5:
            return pts
        t = self.cast(pts + 0.12 * s.normal, np.tile(-s.normal, (len(pts), 1)))
        off = np.where(np.abs(t - 0.12) < 0.05, 0.12 - t, 0.0)
        off = ndi.median_filter(off.reshape(-1, int(round(len(pts) / s.h))) if len(pts) == s.w * s.h else off.reshape(s.ch, s.cw), 3)
        return pts + off.reshape(-1, 1) * s.normal

    def survey(self, s):
        """Coarse score of every photo for every point of the surface, and the colour it sees there."""
        pts = self.on_scan(s, s.points(s.cw, s.ch))
        score = np.zeros((self.N, len(pts)), np.float32); col = np.zeros((self.N, len(pts), 3), np.float32)
        for i in range(self.N):
            uv, ok = self.views.project(i, pts)
            d = self.views.C[i] - pts
            dist = np.linalg.norm(d, axis=1)
            cos = (d @ s.normal) / dist
            ok &= (cos > 0.2) & (dist < 4.5)
            if not ok.any():
                continue
            t = self.cast(np.tile(self.views.C[i], (ok.sum(), 1)), -d[ok] / dist[ok, None])
            ok[ok] = t > dist[ok] - TOL
            vis = ndi.minimum_filter(ok.reshape(s.ch, s.cw), 3).ravel()          # stay clear of occluder edges
            if not vis.any():
                continue
            c = self.views.cams[i]
            edge = np.clip(np.minimum(uv, np.array([c["w"], c["h"]]) - uv).min(1) / 150, 0.02, 1)
            sharp = min(self.views.image(i)[1], 150) ** 0.5
            score[i] = np.where(vis, edge * sharp * cos ** 2 / np.maximum(dist, 0.8) ** 2, 0)
            m = uv[vis].astype(int)
            col[i, vis] = self.blurred(i)[m[:, 1], m[:, 0]]
        s.score, s.col = score, col

    def exposure(self, surfaces):
        score = np.concatenate([s.score for s in surfaces], 1)
        col = np.concatenate([s.col for s in surfaces], 1)
        seen = score > 0
        logc = np.log(np.maximum(col, 4))
        gain = np.zeros((self.N, 3))
        for _ in range(15):
            w = score[..., None] * seen[..., None]
            mean = (w * (logc + gain[:, None])).sum(0) / np.maximum(w.sum(0), 1e-9)
            many = seen.sum(0) > 2
            for i in range(self.N):
                m = seen[i] & many
                if m.sum() > 30:
                    gain[i] = np.clip(np.median(mean[m] - logc[i, m], 0), -0.6, 0.6)
            gain -= np.median(gain[seen.any(1)], 0)
        self.gain = np.exp(gain).astype(np.float32)

    def paint(self, s):
        """(picture float BGR, mask of texels some photo saw)."""
        score = s.score.copy()
        col = s.col * self.gain[:, None]
        # views that disagree with what most others see there (something the scan missed) lose weight
        masked = np.ma.masked_array(col, np.repeat((score == 0)[..., None], 3, 2))
        med = np.ma.median(masked, axis=0).filled(0)
        score *= np.exp(-(np.linalg.norm(col - med, axis=2) / 35.0) ** 2) + 1e-4
        top = np.argsort(-score, axis=0)[:6]
        best = np.zeros_like(score)
        np.put_along_axis(best, top, np.take_along_axis(score, top, 0), 0)
        peak = np.maximum(best.max(0), 1e-9)
        rel = (best / peak).reshape(self.N, s.ch, s.cw)
        use = [i for i in range(self.N) if (rel[i] > 0.15).any()]

        pts = self.on_scan(s, s.points(s.w, s.h))
        low = np.zeros((s.h, s.w, 3), np.float32); high = low.copy()
        wl = np.zeros((s.h, s.w), np.float32); wh = wl.copy()
        for i in use:
            r = cv2.GaussianBlur(rel[i].astype(np.float32), (0, 0), 1.0) * (rel[i] > 0)
            r = cv2.resize(r, (s.w, s.h), interpolation=cv2.INTER_LINEAR)
            uv, ok = self.views.project(i, pts)
            r = np.where(ok.reshape(s.h, s.w) & ((self.views.C[i] - pts) @ s.normal > 0).reshape(s.h, s.w), r, 0)
            if r.max() <= 0.05:
                continue
            m = uv.reshape(s.h, s.w, 2).astype(np.float32)
            shot = cv2.remap(self.views.image(i)[0], m[..., 0], m[..., 1], cv2.INTER_LINEAR).astype(np.float32) * self.gain[i]
            soft = cv2.remap(self.blurred(i), m[..., 0], m[..., 1], cv2.INTER_LINEAR).astype(np.float32) * self.gain[i]
            a, b = r ** 2, r ** 12
            low += soft * a[..., None]; wl += a
            high += (shot - soft) * b[..., None]; wh += b
        have = wl > 0.01
        img = low / np.maximum(wl, 1e-9)[..., None] + high / np.maximum(wh, 1e-9)[..., None]
        have = ndi.binary_opening(have, iterations=2)
        return np.clip(img, 0, 255), have


def pull_push(img, have):
    """Smooth fill of everything not seen, from coarser and coarser averages of what was."""
    if have.all() or min(img.shape[:2]) < 2:
        out = img.copy()
        if not have.all():
            out[~have] = img[have].mean(0) if have.any() else 0
        return out
    w = have.astype(np.float32)
    size = (max(img.shape[1] // 2, 1), max(img.shape[0] // 2, 1))
    ws = cv2.resize(w, size, interpolation=cv2.INTER_AREA)
    s = cv2.resize(img * w[..., None], size, interpolation=cv2.INTER_AREA) / np.maximum(ws, 1e-6)[..., None]
    up = cv2.resize(pull_push(s.astype(np.float32), ws > 0.05), (img.shape[1], img.shape[0]))
    out = img.copy()
    out[~have] = up[~have]
    return out


def fill(img, have, base, grain=None, reach=0.25):
    if not have.any():
        out = np.empty_like(img); out[:] = base
    else:
        smooth = pull_push(img.astype(np.float32), have)
        smooth = cv2.GaussianBlur(smooth, (0, 0), 8)
        dist = cv2.distanceTransform((~have).astype(np.uint8), cv2.DIST_L2, 5) * TEXEL
        a = np.exp(-dist / reach)[..., None]
        out = smooth * a + base * (1 - a)
    if grain is not None and grain.size:
        reps = (img.shape[0] // grain.shape[0] + 1, img.shape[1] // grain.shape[1] + 1, 1)
        out = out + np.tile(grain, reps)[:img.shape[0], :img.shape[1]]
    alpha = np.clip(cv2.distanceTransform(have.astype(np.uint8), cv2.DIST_L2, 3) / 10, 0, 1)[..., None]
    return np.clip(img * alpha + out * (1 - alpha), 0, 255)


def carpet_grain(img, have, size=96):
    """Fine texture of the best seen floor patch, to put over the filled areas."""
    high = img - cv2.GaussianBlur(img, (0, 0), 6)
    share = cv2.boxFilter(have.astype(np.float32), -1, (size, size))
    var = cv2.boxFilter((high ** 2).sum(2), -1, (size, size))
    var = np.where(share > 0.999, var, np.inf)
    if not np.isfinite(var).any():
        return None
    y, x = np.unravel_index(np.argmin(var), var.shape)
    p = high[y - size // 2:y + size // 2, x - size // 2:x + size // 2]
    p = np.concatenate([p, p[:, ::-1]], 1)
    return np.concatenate([p, p[::-1]], 0)                    # mirrored so the tile has no edges


def furniture(out, walls):
    """The scan mesh bits that look like real things: clear of walls and floor, big enough, and reaching into the room."""
    v, vt, f = read_obj(out / "room.obj")
    cen = v[f].mean(1)
    depth = np.full(len(f), np.inf)                           # distance in front of the nearest wall
    for w in walls:
        left, right = w["ends"]; L = np.linalg.norm(right - left); r = (right - left) / L
        s = (cen[:, :2] - left) @ r
        base = w["coef"][0] + w["coef"][1] * np.clip(s, 0, L) + w["coef"][2] * cen[:, 2]
        d = (cen[:, :2] - w["o"]) @ w["n"]
        within = (s > -0.08) & (s < L + 0.08) & (d > -0.5) & (d < 0.6)
        corner = np.minimum(np.linalg.norm(cen[:, :2] - left, axis=1), np.linalg.norm(cen[:, :2] - right, axis=1))
        depth = np.minimum(depth, np.where(within, d - np.maximum(base, 0), corner))
    depth = np.minimum(depth, 9.0)                            # no wall alongside: far from walls
    cand = np.where((depth > WALL_MARGIN) & (cen[:, 2] > 0.05))[0]
    _, weld = np.unique(np.round(v, 3), axis=0, return_inverse=True)
    part = trimesh.Trimesh(v, f[cand], process=False)
    wf = weld.ravel()[f[cand]]
    adj = trimesh.graph.face_adjacency(wf)
    comps = trimesh.graph.connected_components(adj, nodes=np.arange(len(cand)), min_len=1)
    area = part.area_faces
    keep = []
    for c in comps:
        ids = cand[c]
        ext = np.ptp(cen[ids], axis=0)
        sliver = ext[2] > 1.5 and ext[:2].min() < 0.4           # a ragged door frame or wall corner, not a thing
        if area[c].sum() > KEEP_AREA and np.percentile(depth[ids], 90) > KEEP_REACH and ext.min() > 0.07 and not sliver:
            keep.append(ids)
            print(f"  keep scan piece at {np.round(cen[ids].mean(0), 2)} size {np.round(ext, 2)}")
    if not keep:
        return False
    keep = np.concatenate(keep)
    with open(out / "kept.obj", "w") as fh:
        fh.write("o kept\n")
        for k, face in enumerate(f[keep]):
            for i in face:
                fh.write("v %.4f %.4f %.4f\nvt %.6f %.6f\n" % (*v[i], *vt[i]))
            a = 3 * k + 1
            fh.write(f"f {a}/{a} {a+1}/{a+1} {a+2}/{a+2}\n")
    print(f"  kept {len(keep):,} of {len(f):,} scan faces")
    return True


def paint_scene(out, robot_dir):
    """Paints the scene in `out` (from build_snapped_scene.py) in place."""
    out, robot_dir = Path(out), Path(robot_dir)
    xml = (out / "scene.xml").read_text()
    if 'name="paint_floor"' in xml:
        return print("walls are already painted")
    floor_v, _, floor_f = read_obj(out / "floor.obj")
    walls = walls_of(xml, floor_v[floor_f].mean(1)[:, :2])

    extra = []
    for name, pos in re.findall(r'<body name="([^"]+)" pos="([^"]+)"', xml):
        v, _, f = read_obj(out / "objects" / f"{name}.obj")
        extra.append((v + np.array(pos.split(), float), f))
    paint = Painter(robot_dir, extra)
    scan = paint.views.o3d.io.read_triangle_mesh(str(robot_dir / "mesh_metric.ply"))
    scan.compute_triangle_normals()
    sv, sf = np.asarray(scan.vertices), np.asarray(scan.triangles)
    cen, nrm = sv[sf].mean(1), np.asarray(scan.triangle_normals)

    surfaces = []
    for w in walls:
        w["coef"] = fit_depth(w, cen, nrm)
        left, right = w["ends"]
        L = np.linalg.norm(right - left)
        c0, cs, cz = w["coef"]
        P = lambda end, s, z: np.r_[end + w["n"] * (c0 + cs * s + cz * z), z]     # on the fitted wall plane
        tl, tr, bl = P(left, 0, HEIGHT), P(right, L, HEIGHT), P(left, 0, 0)
        su = Surface(w["name"], tl, tr - tl, bl - tl, np.r_[w["n"], 0])
        surfaces.append(su)
        print(f"{w['name']}: {L:.2f} m, scanned wall at {c0:+.2f} m, slope {cs:+.3f}/m, lean {cz:+.3f}/m")
    lo, hi = floor_v[:, :2].min(0) - 0.05, floor_v[:, :2].max(0) + 0.05
    floor = Surface("floor", np.r_[lo[0], hi[1], 0.0], np.r_[hi[0] - lo[0], 0, 0], np.r_[0, lo[1] - hi[1], 0], np.r_[0, 0, 1.0])
    surfaces.append(floor)

    for s in surfaces:
        paint.survey(s)
    paint.exposure(surfaces)
    results = {}
    pts = np.concatenate([cen] + [v[f].mean(1) for v, f in extra])
    pts = pts[(pts[:, 2] > 0.06) & (pts[:, 2] < 1.0)]
    cover = np.zeros((floor.h, floor.w), np.uint8)
    ij = ((pts[:, :2] - [lo[0], hi[1]]) * [1, -1] / [hi[0] - lo[0], hi[1] - lo[1]] * [floor.w, floor.h]).astype(int)
    ij = ij[(ij >= 0).all(1) & (ij[:, 0] < floor.w) & (ij[:, 1] < floor.h)]
    cover[ij[:, 1], ij[:, 0]] = 1
    cover = cv2.morphologyEx(cover, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cover = cv2.dilate(cover, np.ones((11, 11), np.uint8)).astype(bool)
    for s in surfaces:
        results[s.name] = paint.paint(s)
        if s.name == "floor":
            results[s.name] = results[s.name][0], results[s.name][1] & ~cover
        print(f"  {s.name}: {results[s.name][1].mean():4.0%} from photos")
    wall_base = np.median(np.concatenate([img[have] for n, (img, have) in results.items() if n != "floor"]), 0)

    for s in surfaces:
        img, have = results[s.name]
        if s.name == "floor":
            base = np.median(img[have], 0)
            img = fill(img, have, base, carpet_grain(img.astype(np.float32), have), reach=0.4)
        else:
            img = fill(img, have, wall_base)
        pic = grade(cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB))
        cv2.imwrite(str(out / f"paint_{s.name}.png"), cv2.cvtColor(pic, cv2.COLOR_RGB2BGR))

    for w, s in zip(walls, surfaces):                         # the visible quad sits on the slab's inner face
        left, right = [e + w["n"] * 0.002 for e in w["ends"]]
        quad = [(left, HEIGHT, 0, 1), (left, 0, 0, 0), (right, 0, 1, 0), (right, HEIGHT, 1, 1)]
        (out / f"paint_{s.name}.obj").write_text(
            "o quad\n" + "".join(f"v {p[0]:.4f} {p[1]:.4f} {z:.4f}\nvt {u} {t}\n" for p, z, u, t in quad)
            + "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\n")
    lines = ["o floor"]
    for p in floor_v:
        u, t = (p[0] - lo[0]) / (hi[0] - lo[0]), (p[1] - lo[1]) / (hi[1] - lo[1])
        lines.append(f"v {p[0]:.4f} {p[1]:.4f} -0.0100\nvt {u:.5f} {t:.5f}")
    lines += [f"f {i+1}/{i+1} {j+1}/{j+1} {k+1}/{k+1}" for i, j, k in floor_f]
    (out / "paint_floor.obj").write_text("\n".join(lines) + "\n")

    has_kept = furniture(out, walls)

    assets, geoms = [], []
    for s in surfaces:
        n = s.name
        assets += [f'    <texture name="paint_{n}_tex" type="2d" file="paint_{n}.png"/>',
                   f'    <material name="paint_{n}_mat" texture="paint_{n}_tex" specular="0" shininess="0"/>',
                   f'    <mesh name="paint_{n}" file="paint_{n}.obj" inertia="shell"/>']
        geoms.append(f'    <geom name="paint_{n}" type="mesh" mesh="paint_{n}" material="paint_{n}_mat" contype="0" conaffinity="0" group="2"/>')
    if has_kept:
        assets.append('    <mesh name="kept" file="kept.obj" inertia="shell"/>')
        geoms.append('    <geom name="kept_visual" type="mesh" mesh="kept" material="room_mat" contype="0" conaffinity="0" group="2"/>')
    xml = re.sub(r'\n\s*<geom name="(?:floor_visual|furniture_visual)"[^>]*/>', "", xml)
    xml = re.sub(r'\n\s*<mesh name="(?:room|floor)"[^>]*/>', "", xml)
    xml = re.sub(r'\n\s*<(?:texture|material) name="floor_(?:tex|mat)"[^>]*/>', "", xml)
    xml = re.sub(r'(<geom name="wall_\d+"[^>]*?)group="2"', r'\1group="3"', xml)
    xml = xml.replace("  </asset>", "\n".join(assets) + "\n  </asset>")
    xml = xml.replace('    <geom name="wall_0"', "\n".join(geoms) + '\n    <geom name="wall_0"')
    (out / "scene.xml").write_text(xml)

    import mujoco
    model = mujoco.MjModel.from_xml_path(str(out / "scene.xml"))
    print(f"scene loads: {model.ngeom} geoms, {model.nbody} bodies")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    paint_scene(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
