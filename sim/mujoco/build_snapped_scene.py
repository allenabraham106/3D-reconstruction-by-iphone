"""MuJoCo scene of a scanned room or apartment, for walking robots.

    python build_snapped_scene.py <robot_dir> <out_dir> [--scale 1.0] [--faces 600000] [--height 2.4]

robot_dir = out/<scan>/robot from run.py: mesh_metric.ply, map_metric.ply, voxels.npz, occupancy_with_inferred.pgm/.yaml.
Write scenes to out/<scan>/mujoco/<name> (out/ is gitignored; a scene is 100+ MB).

  walls     : the walkable footprint (5 cm occupancy map) is simplified to straight edges, each edge is moved onto the
              dense layer of scan points next to it, and every edge becomes one 10 cm thick slab
  floor     : flat mesh over the footprint with a colour-graded top-down texture (dark blobs removed); the scan's own
              floor triangles are dropped so it shows
  visual    : the scan mesh inside the footprint, one flat colour per face; ceiling fragments (above --max-z), floating
              bits and small holes cleaned up
  collision : the voxel map (ignoring anything under --min-z, floor noise) smoothed into a watertight surface and split
              into convex pieces with CoACD (--hull-threshold, lower = tighter hulls), plus the wall slabs and a floor plane
              (hidden, group 3)
  objects   : with --objects (from segment_objects.py), every movable object is cut out of the room and becomes a free body
              with its own mesh, convex pieces and mass. They start asleep (MuJoCo's sleeping islands): each stays exactly
              where it was scanned until something touches it

--scale rescales everything: video-only scans get their metres from an assumed phone height, so measure one real dimension.
Needs: numpy scipy opencv trimesh fast-simplification scikit-image coacd.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from materials import friction_of, mass_of
from shapes import apply_shape
from library import apply_library
from texture import write_photo_obj
from scene_utils import clean_mesh, decimate, disk, read_map, write_textured_obj  # noqa: E402


def grade(rgb, gamma=1.25, sat=1.25):
    """Pull back washed-out phone colours: darken highlights a little and add saturation. rgb uint8 (N,3) or (H,W,3)."""
    x = rgb.reshape(-1, 1, 3).astype(np.uint8)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    hsv[..., 2] = 255 * (hsv[..., 2] / 255) ** gamma
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).reshape(rgb.shape)


def footprint(free, occ, res, close, reach):
    pad = int(round(max(close, reach) / res)) + 4
    rc, rr = int(round(close / res)), int(round(reach / res))
    base = ndi.binary_fill_holes(ndi.binary_closing(np.pad(free, pad), structure=disk(rc)))
    env = base | (np.pad(occ, pad) & ndi.binary_dilation(base, structure=disk(rr)))
    env = ndi.binary_fill_holes(ndi.binary_closing(env, structure=disk(rc)))
    lab, _ = ndi.label(env)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    env = np.isin(lab, np.where(sizes >= 0.2 * sizes.max())[0])
    return env[pad:-pad, pad:-pad]


def square_walls(P, short=0.25, off=25.0):
    """Most rooms have square corners, and a traced outline wobbles around them (windows and glass especially). If most of the
    outline already agrees on one direction, returns it rebuilt from walls along and across it, without jogs under `short` m."""
    E = np.roll(P, -1, axis=0) - P; L = np.linalg.norm(E, axis=1); ang = np.arctan2(E[:, 1], E[:, 0])
    theta = np.angle(np.sum(L ** 2 * np.exp(4j * ang))) / 4                  # long walls say the most about the direction
    miss = np.degrees(np.abs((ang - theta + np.pi / 4) % (np.pi / 2) - np.pi / 4))
    if L[miss < off].sum() < 0.7 * L.sum():
        return P                                                             # not a square-cornered room: leave it alone
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    Q = P @ R; E = np.roll(Q, -1, axis=0) - Q
    # one run per edge that follows the grid: [axis it runs along, offset across it, length, where it starts, where it ends].
    # Short slanted edges are only the trace going from one wall to the next, so they get no say in where either wall is.
    runs = []
    for k, e in enumerate(E):
        if miss[k] >= off and L[k] < 0.8:
            continue
        ax = int(abs(e[1]) > abs(e[0])); p0, p1 = Q[k], Q[(k + 1) % len(Q)]
        runs.append([ax, (p0[1 - ax] + p1[1 - ax]) / 2, max(abs(e[ax]), 1e-3), p0[ax], p1[ax]])

    def merge(runs):
        """Joins neighbouring runs of one wall. Parallel walls `short` or more apart are a real step (a closet front)."""
        k = 0
        while len(runs) > 1 and k < len(runs):
            a, b = runs[k], runs[(k + 1) % len(runs)]
            if a[0] == b[0] and abs(a[1] - b[1]) < short:
                a[1] = (a[1] * a[2] + b[1] * b[2]) / (a[2] + b[2]); a[2] += b[2]; a[4] = b[4]
                del runs[(k + 1) % len(runs)]
                k = 0
            else:
                k += 1
        return runs

    merge(runs)
    while len(runs) > 4:                                                     # stubs that are not holding a step
        k = min(range(len(runs)), key=lambda i: runs[i][2])
        if runs[k][2] >= short:
            break
        del runs[k]
        merge(runs)
    stepped = []
    for k, a in enumerate(runs):                                             # put a short cross wall at every step
        b = runs[(k + 1) % len(runs)]
        stepped.append(a)
        if a[0] == b[0]:
            at = (a[4] + b[3]) / 2
            stepped.append([1 - a[0], at, abs(a[1] - b[1]), a[1], b[1]])
    runs = stepped
    if len(runs) < 4:
        return P
    V = np.zeros((len(runs), 2))
    for k, b in enumerate(runs):
        a = runs[k - 1]
        V[k, 1 - a[0]] = a[1]; V[k, 1 - b[0]] = b[1]
    return V @ R.T


def snapped_polygons(env, org2, res, pts_xy, eps_m=0.15, win=(-0.45, 0.25)):
    """Straight-edged outline of the footprint, edges moved onto the scan's wall points. Returns (list of Nx2 polygons, report)."""
    img = np.pad(env, 1).T.astype(np.uint8)                              # rows iy, cols ix
    cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys, moved = [], []
    for c in cnts:
        if cv2.contourArea(c) < 1.0 / res / res:                         # ignore specks under 1 m^2
            continue
        ap = cv2.approxPolyDP(c, eps_m / res, True)[:, 0, :].astype(float) - 1.0
        P = org2 + (ap + 0.5) * res                                      # world metres
        # outward normals: test which side of each edge is outside the footprint
        N = len(P); E = np.roll(P, -1, axis=0) - P; L = np.linalg.norm(E, axis=1)
        P = square_walls(P[L > 1e-6]); E = np.roll(P, -1, axis=0) - P; L = np.linalg.norm(E, axis=1)
        keep = L > 1e-6; P = P[keep]; N = len(P); E = np.roll(P, -1, axis=0) - P; L = np.linalg.norm(E, axis=1)
        D = E / L[:, None]; nrm = np.column_stack([D[:, 1], -D[:, 0]])
        mid = P + E / 2
        def inside(q):
            ii = np.clip(((q - org2) / res).astype(int), 0, np.array(env.shape) - 1)
            return env[ii[:, 0], ii[:, 1]]
        flip = inside(mid + nrm * 0.12) & ~inside(mid - nrm * 0.12)
        nrm[flip] *= -1                                                  # now pointing out of the footprint
        shift = np.zeros(N)
        for k in range(N):
            rel = pts_xy - P[k]
            t = rel @ D[k]; s = rel @ nrm[k]
            sel = (t > 0.1) & (t < L[k] - 0.1) & (s > win[0]) & (s < win[1])
            if sel.sum() < 60:
                continue
            h, edges = np.histogram(s[sel], bins=np.arange(win[0], win[1] + 0.02, 0.02))
            hs = ndi.uniform_filter1d(h.astype(float), 3)
            good = np.where(hs >= 0.4 * hs.max())[0]
            shift[k] = 0.5 * (edges[good.max()] + edges[good.max() + 1])  # outermost dense layer
        # new vertices: intersect neighbouring shifted edges (fall back to averaging the shifts)
        Q = np.zeros_like(P)
        for k in range(N):
            a, b = k - 1, k                                              # edges meeting at vertex k
            pa, pb = P[a] + nrm[a] * shift[a], P[b] + nrm[b] * shift[b]
            M = np.array([D[a], -D[b]]).T
            if abs(np.linalg.det(M)) > 0.25:
                tt = np.linalg.solve(M, pb - pa)
                q = pa + D[a] * tt[0]
                Q[k] = q if np.linalg.norm(q - P[k]) < 0.8 else P[k] + 0.5 * (nrm[a] * shift[a] + nrm[b] * shift[b])
            else:
                Q[k] = P[k] + 0.5 * (nrm[a] * shift[a] + nrm[b] * shift[b])
        polys.append(Q); moved.append(shift)
    return polys, moved


def fill_small_holes(v, f, max_edges=30, max_diam=0.35):
    """Fan-fill boundary loops that are small (existing vertices only)."""
    de = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    key = lambda e: e[:, 0].astype(np.int64) * len(v) + e[:, 1]
    rev = de[:, ::-1]
    present = np.isin(key(de), key(rev))
    bd = de[~present]
    nxt = {}
    for a, b in bd:
        nxt.setdefault(int(a), []).append(int(b))
    seen, new = set(), []
    for a0 in list(nxt):
        if a0 in seen:
            continue
        loop, a, ok = [a0], a0, True
        while True:
            seen.add(a)
            nb = nxt.get(a, [])
            if len(nb) != 1:
                ok = False; break
            a = nb[0]
            if a == a0:
                break
            if a in seen or len(loop) > max_edges:
                ok = False; break
            loop.append(a)
        if ok and 3 <= len(loop) <= max_edges and np.ptp(v[loop], axis=0).max() < max_diam:
            for i in range(1, len(loop) - 1):
                new.append([loop[0], loop[i + 1], loop[i]])
    return (np.vstack([f, np.array(new)]) if new else f), len(new)


def convex_pieces(G, org, vs, threshold, min_vox=60, level=0.45):
    """Occupied voxels (bool grid, world corner org, cell vs) -> smooth watertight surface -> convex pieces [(verts, faces)].
    level: smoothing cutoff; 0.45 drops one-voxel-thin sheets, a lower one keeps them (and thickens them by about half a voxel)."""
    import coacd
    from skimage.measure import marching_cubes
    pad = 1 if level >= 0.45 else 3                                      # the smoothed surface must end inside the grid
    G = ndi.binary_closing(np.pad(G, pad), structure=np.ones((3, 3, 3)))
    lab, _ = ndi.label(ndi.gaussian_filter(G.astype(float), 1.0) > level)
    sz = np.bincount(lab.ravel()); sz[0] = 0
    pieces, groups = [], np.where(sz >= min_vox)[0]
    for c in groups:
        sub = np.pad(lab == c, 1) * 1.0
        vm, fm, _, _ = marching_cubes(ndi.gaussian_filter(sub, 0.7), 0.5)
        mesh = trimesh.Trimesh(vm, fm, process=True)
        if len(mesh.faces) > 20000:
            mesh = mesh.simplify_quadric_decimation(face_count=20000)
        mesh = trimesh.Trimesh(org + (mesh.vertices - pad - 1 + 0.5) * vs, mesh.faces, process=True)   # undo both pads
        mesh.fix_normals()
        pieces += coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)),
                                  threshold=threshold, max_convex_hull=64, preprocess_mode="auto", seed=0)
    return pieces, len(groups)


def trim(piece, others, gap=0.002, min_side=0.01):
    """Cut a convex piece back with one flat cut per convex solid it overlaps, along the direction of least overlap.
    Returns the piece, or None when next to nothing is left. Solids are (vertices, faces)."""
    from scipy.spatial import ConvexHull, QhullError
    q, g = np.asarray(piece[0], float), piece[1]
    for (o, og) in others:
        if (q.max(0) <= o.min(0)).any() or (o.max(0) <= q.min(0)).any():
            continue
        n = np.concatenate([np.cross(x[h[:, 1]] - x[h[:, 0]], x[h[:, 2]] - x[h[:, 0]]) for x, h in ((q, g), (o, og))])
        n = n[np.linalg.norm(n, axis=1) > 1e-10]
        n = np.concatenate([n, -n]) / np.linalg.norm(np.concatenate([n, n]), axis=1)[:, None]
        limit = (n @ o.T).min(axis=1)
        over = (n @ q.T).max(axis=1) - limit
        b = over.argmin()
        if over[b] <= 0:
            continue
        side = q @ n[b] - (limit[b] - gap)                               # keep the part with side <= 0
        i, j = np.where((side[:, None] < 0) & (side[None, :] > 0))
        t = side[i] / (side[i] - side[j])
        q = np.concatenate([q[side <= 0], q[i] + t[:, None] * (q[j] - q[i])])
        if len(q) < 4 or np.ptp(q, axis=0).min() < min_side:
            return None
        try:
            h = ConvexHull(q)
        except QhullError:
            return None
        remap = -np.ones(len(q), int); remap[h.vertices] = np.arange(len(h.vertices))
        t = h.simplices.copy()                                           # Qhull does not orient its triangles: make them face out
        inward = (np.cross(q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]) * h.equations[:, :3]).sum(1) < 0
        t[inward] = t[inward][:, ::-1]
        q, g = q[h.vertices], remap[t]
    return q, g


def load_objects(folder, v, f):
    """Movable objects from segment_objects.py: (info list, object index per face of the scan mesh or -1)."""
    d = np.load(folder / "objects.npz"); info = json.loads((folder / "objects.json").read_text())
    vs = float(d["voxel_size"])
    owner = {tuple(k): int(o) for k, o in zip(d["keys"], d["owner"])}
    movable = {x["id"]: i for i, x in enumerate(y for y in info if y["movable"])}
    keys, inv = np.unique(np.floor(v[f].mean(axis=1) / vs).astype(np.int64), axis=0, return_inverse=True)
    own = np.array([owner.get(tuple(k), -1) for k in keys])
    per_key = np.array([movable.get(o, -1) for o in own])
    objs = [x for x in info if x["movable"]]
    return objs, adopt_leftovers(objs, keys, own < 0, per_key, vs)[inv.ravel()]


def adopt_leftovers(objs, keys, unowned, per_key, vs, low=0.05):
    """Legs, undersides and other bits the detector missed: voxels no object claimed, inside the outline of a piece of furniture
    (seen from above) and below its top, go with that furniture."""
    per_key = per_key.copy()
    lo = keys[:, :2].min(0) - 8
    shape = keys[:, :2].max(0) - lo + 9
    for i, x in enumerate(objs):
        mine = keys[per_key == i]
        if not x.get("on_floor", True) or len(mine) == 0 or np.percentile(mine[:, 2], 1) * vs > 0.8:
            continue
        P = np.zeros(shape, bool); P[tuple((mine[:, :2] - lo).T)] = True
        P = ndi.binary_fill_holes(ndi.binary_closing(P, structure=disk(6)))
        z = (keys[:, 2] + 0.5) * vs
        per_key[unowned & (per_key < 0) & P[tuple((keys[:, :2] - lo).T)] & (z > low) & (keys[:, 2] <= np.percentile(mine[:, 2], 99))] = i
    return per_key


def support_loose(G, org, vs, loose):
    """A pillow hides the seat it lies on: fill the furniture grid up to just under each loose object, and clear
    the space it takes and everything above, so that it can be picked up."""
    k = np.unique(np.floor((loose - org) / vs).astype(int), axis=0)
    k = k[((k >= 0) & (k < G.shape)).all(axis=1)]
    if len(k) == 0:
        return G
    L = np.zeros(G.shape, bool); L[tuple(k.T)] = True
    area = ndi.binary_fill_holes(ndi.binary_closing(np.pad(G.any(axis=2), 8), structure=disk(8)))[8:-8, 8:-8]   # outline from above
    z = np.arange(G.shape[2])
    under = (L.any(axis=2) & area)[..., None] & (z < L.argmax(axis=2)[..., None] - 1)
    up = np.maximum.accumulate(ndi.binary_dilation(L, structure=np.ones((3, 3, 1))), axis=2)
    return (G | under) & ~up


def object_body(info, v, f, col, inside, loose=None, vs=0.03, threshold=0.05):
    """One object cut from the scan: its faces, and convex pieces that reach the floor if the object stands on it.
    loose: points of the pillows, lamps, ... that may lie on it."""
    comps = trimesh.graph.connected_components(trimesh.Trimesh(v, f, process=False).face_adjacency, nodes=np.arange(len(f)), min_len=1)
    f = f[np.concatenate([c for c in comps if len(c) >= max(20, 0.02 * len(f))] or [np.arange(len(f))])]
    p = v[f].mean(axis=1)
    p = p[inside(p[:, :2])]                                              # not into the wall slabs
    if len(p) == 0:
        return None
    on_floor, bottom, top = info.get("on_floor", True), *np.percentile(p[:, 2], [1, 99])
    if top < 0.12 or (on_floor and bottom > 0.8) or (not on_floor and top - bottom < 0.05):   # only a fragment
        return None
    standing = on_floor or bottom < 0.10                                 # the scan rarely sees the bottom 10-20 cm of furniture
    org = np.append(p[:, :2].min(0), 0.0 if standing else p[:, 2].min())
    k = np.floor((p - org) / vs).astype(int); k = k[k[:, 2] >= 0]
    G = np.zeros(k.max(0) + 1, bool); G[tuple(k.T)] = True
    if standing:
        low = np.where(G.any(axis=2), G.argmax(axis=2), 10 ** 6)
        down = low * vs < 0.35
        ij = np.argwhere(low < 10 ** 6)                                  # legs the camera missed: one at each corner with nothing under it
        corners = cv2.boxPoints(cv2.minAreaRect(ij.astype(np.float32)))
        reach = 0.25 * np.linalg.norm(corners[0] - corners[2])
        legs = [ij[np.argmin(((ij - c) ** 2).sum(1))] for c in corners]
        seen = np.argwhere(down)
        for i, j in legs:
            if len(seen) == 0 or np.linalg.norm(seen - (i, j), axis=1).min() > reach:
                down[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2] = True
        low = np.where(low < 10 ** 6, low, int(np.median(low[low < 10 ** 6])))
        top_z = np.where(G.any(axis=2), G.shape[2] - 1 - G[..., ::-1].argmax(axis=2), -1)
        P = np.pad(G.any(axis=2), 4)                                     # holes seen from above (glass, glare, never filmed): close them
        hole = (ndi.binary_fill_holes(ndi.binary_closing(P, structure=disk(4))) & ~P)[4:-4, 4:-4]
        near_ij = ndi.distance_transform_edt(top_z < 0, return_indices=True, return_distances=False)
        i, j = np.where(hole)
        G[i, j, ndi.median_filter(top_z[tuple(near_ij)], 5)[i, j]] = True
        G |= down[..., None] & (np.arange(G.shape[2]) <= low[..., None])                  # down to the floor
    if on_floor and loose is not None and len(loose):
        G = support_loose(G, org, vs, loose)
    pieces, _ = convex_pieces(G, org, vs, threshold, min_vox=20, level=0.25)
    if not pieces:
        return None
    if standing:                                                         # rest exactly on the floor
        dz = min(q[:, 2].min() for q, _ in pieces)
        pieces = [(np.column_stack([q[:, :2], q[:, 2] - dz + 0.001]), g) for q, g in pieces]
    used = np.unique(f); remap = -np.ones(len(v), int); remap[used] = np.arange(len(used))
    allv = np.concatenate([q for q, _ in pieces])
    c = np.append((allv[:, :2].min(0) + allv[:, :2].max(0)) / 2, allv[:, 2].min())
    return dict(info=info, v=v[used] - c, f=remap[f], col=col[used], center=c, pieces=[(q - c, g) for q, g in pieces])


def settle(xml_path, names, seconds=4.0):
    """Let the scene come to rest. Returns {body: (pos, quat, metres moved, tilt in degrees)}."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path)); d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    p0 = d.xpos[ids].copy()
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
        d.qvel[:] *= 0.98                                                # heavy damping: small overlaps ease apart, nothing flies
    return {n: (d.xpos[i].copy(), d.xquat[i].copy(), float(np.linalg.norm(d.xpos[i] - p)),
                float(np.degrees(np.arccos(np.clip(d.xmat[i][8], -1, 1))))) for n, i, p in zip(names, ids, p0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("robot_dir", type=Path); ap.add_argument("out_dir", type=Path)
    ap.add_argument("--faces", type=int, default=600000)
    ap.add_argument("--height", type=float, default=2.4)
    ap.add_argument("--close", type=float, default=0.30)
    ap.add_argument("--reach", type=float, default=0.30)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--min-z", type=float, default=0.15, help="ignore scan voxels below this height (floor noise, rugs, cables) in the collision")
    ap.add_argument("--max-z", type=float, default=2.0, help="drop scan geometry above this height in the scaled scene (ceiling beams, lights, fragments)")
    ap.add_argument("--hull-threshold", type=float, default=0.04, help="CoACD concavity threshold (lower = more, tighter hulls)")
    ap.add_argument("--no-paint", action="store_true", help="keep the raw scan on the walls and floor instead of textures from the video")
    ap.add_argument("--objects", type=Path, help="folder from segment_objects.py: make its movable objects separate bodies")
    a = ap.parse_args()
    out = a.out_dir; out.mkdir(parents=True, exist_ok=True); (out / "hulls").mkdir(exist_ok=True)
    s = a.scale

    free, occ, res, org2 = read_map(a.robot_dir)
    env = footprint(free, occ, res, a.close, a.reach)
    W, H = env.shape
    print(f"footprint: {env.sum() * res * res:.1f} m^2")

    # ---- scan mesh (needed first: its wall points snap the walls)
    m = trimesh.load(a.robot_dir / "mesh_metric.ply", process=False)
    v, f, col, _, _ = clean_mesh(m)
    objs, fobj = load_objects(a.objects, v, f) if a.objects else ([], np.full(len(f), -1))
    is_wall = (v[:, 2] > 0.3) & (v[:, 2] < 2.0)
    if objs:                                                                 # a couch hides the floor under it: it is inside the room,
        stands = np.isin(fobj, [i for i, x in enumerate(objs) if x.get("on_floor", True)])   # and its back is not a wall
        c = v[f[stands]].mean(axis=1)
        ij = ((c[(c[:, 2] > 0.05) & (c[:, 2] < 1.2), :2] - org2) / res).astype(int)
        ij = ij[((ij >= 0) & (ij < env.shape)).all(axis=1)]
        n_ = np.zeros(env.shape); np.add.at(n_, tuple(ij.T), 1)
        cells = np.pad(n_ >= 5, 12)
        env |= ndi.binary_dilation(ndi.binary_fill_holes(ndi.binary_closing(cells, structure=disk(6))), structure=disk(1))[12:-12, 12:-12]
        env = ndi.binary_fill_holes(ndi.binary_closing(np.pad(env, 8), structure=disk(4)))[8:-8, 8:-8]
        is_wall[np.unique(f[fobj >= 0])] = False
        print(f"footprint with the furniture: {env.sum() * res * res:.1f} m^2")
    wallpts = v[is_wall][:, :2]
    polys, moved = snapped_polygons(env, org2, res, wallpts)
    allsh = np.concatenate(moved)
    print(f"walls: {sum(len(p) for p in polys)} straight edges; {int((allsh != 0).sum())} snapped to the scan "
          f"(median shift {np.median(np.abs(allsh[allsh != 0])) * 100:.0f} cm, max {np.abs(allsh).max() * 100:.0f} cm)")
    # raster of the snapped polygon (5 cm cells): the true walkable/wall-inner area
    pm = np.zeros((H, W), np.uint8)
    for P in polys:
        cv2.fillPoly(pm, [np.round((P - org2) / res - 0.5).astype(np.int32)], 1)
    pmask = pm.T.astype(bool)

    # ---- floor texture, graded, dark blobs removed
    pc = trimesh.load(a.robot_dir / "map_metric.ply", process=False)
    pv = np.asarray(pc.vertices); pcol = np.asarray(pc.colors)[:, :3]
    fm = (pv[:, 2] > -0.05) & (pv[:, 2] < 0.06)
    xs, ys = np.where(pmask | env)
    x0, x1 = org2[0] + xs.min() * res, org2[0] + (xs.max() + 1) * res
    y0, y1 = org2[1] + ys.min() * res, org2[1] + (ys.max() + 1) * res
    px = 0.02
    TW, TH = int(np.ceil((x1 - x0) / px)), int(np.ceil((y1 - y0) / px))
    ix = np.clip(((pv[fm, 0] - x0) / px).astype(int), 0, TW - 1); iy = np.clip(((pv[fm, 1] - y0) / px).astype(int), 0, TH - 1)
    acc = np.zeros((TH, TW, 3)); cnt = np.zeros((TH, TW))
    np.add.at(acc, (iy, ix), pcol[fm].astype(float)); np.add.at(cnt, (iy, ix), 1)
    have = cnt > 0
    tex = np.zeros((TH, TW, 3), np.uint8); tex[have] = (acc[have] / cnt[have][:, None]).astype(np.uint8)
    tex[~have] = np.median(tex[have], axis=0).astype(np.uint8)
    tex = cv2.inpaint(tex, ((~have).astype(np.uint8) * 255), 6, cv2.INPAINT_TELEA)
    med = cv2.medianBlur(tex, 61)
    L = cv2.cvtColor(tex, cv2.COLOR_RGB2LAB)[..., 0].astype(int); Lm = cv2.cvtColor(med, cv2.COLOR_RGB2LAB)[..., 0].astype(int)
    dark = cv2.dilate(((Lm - L) > 25).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)   # shadows/leg bases on the floor
    tex[dark] = med[dark]
    tex = cv2.GaussianBlur(tex, (0, 0), 3)
    tex = grade(tex)
    print(f"floor texture {TW}x{TH}px, {100 * dark.mean():.1f}% dark blobs replaced")
    cv2.imwrite(str(out / "floor_tex.png"), tex[::-1, :, ::-1])

    # ---- floor mesh: 5 cm cells inside the snapped outline
    ci = np.argwhere(pmask)
    with open(out / "floor.obj", "w") as fh:
        fh.write("o floor\n")
        for (i, j) in ci:
            xa, ya = org2[0] + i * res, org2[1] + j * res
            for (dx, dy) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                fh.write(f"v {(xa + dx * res) * s:.4f} {(ya + dy * res) * s:.4f} -0.0100\n")
                fh.write(f"vt {min(max((xa + dx * res - x0) / (x1 - x0), 0), 1):.5f} {min(max((ya + dy * res - y0) / (y1 - y0), 0), 1):.5f}\n")
        for n_ in range(len(ci)):
            b = 4 * n_ + 1
            fh.write(f"f {b}/{b} {b+1}/{b+1} {b+2}/{b+2}\nf {b}/{b} {b+2}/{b+2} {b+3}/{b+3}\n")

    # ---- wall slabs: one 10 cm slab per straight edge, just outside the snapped line
    slabs = []
    for P in polys:
        E = np.roll(P, -1, axis=0) - P; Ln = np.linalg.norm(E, axis=1); D = E / Ln[:, None]
        area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
        outn = np.column_stack([D[:, 1], -D[:, 0]]) * (1 if area > 0 else -1)   # CCW polygon: right-hand normal points out
        for k in range(len(P)):
            c = P[k] + E[k] / 2 + outn[k] * 0.05
            slabs.append((c, Ln[k] / 2 + 0.05, np.arctan2(D[k, 1], D[k, 0])))
    print(f"wall slabs: {len(slabs)}, {a.height} m high")

    # ---- movable objects, cut out of the scan
    def inside(q):                                                           # 5 cm clear of the wall faces
        i = np.clip(((q - org2) / res).astype(int), 0, [W - 1, H - 1])
        return inner1[i[:, 0], i[:, 1]]
    inner1 = ndi.binary_erosion(pmask, structure=disk(1))
    loose = v[f[np.isin(fobj, [i for i, x in enumerate(objs) if not x.get("on_floor", True)])]].mean(axis=1)
    bodies = [object_body(x, v, f[fobj == i], col, inside, loose) if (fobj == i).sum() >= 50 else None for i, x in enumerate(objs)]
    for x, b in zip(objs, bodies):
        if b is None:
            print(f"  {x['name']}: too little left inside the walls, stays part of the room")
    cut = np.isin(fobj, [i for i, b in enumerate(bodies) if b is not None])
    objp = v[f[cut]].mean(axis=1)                                            # where the cut-out objects were
    bodies = [b for b in bodies if b is not None]
    f = f[~cut]

    # ---- scan mesh inside the outline: drop floor faces, tiny floating bits; fill small holes; grade colours
    near = ndi.binary_dilation(pmask, structure=disk(3))
    cen = v[f].mean(axis=1)
    nz = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); nz = nz[:, 2] / (np.linalg.norm(nz, axis=1) + 1e-12)
    gi = np.clip(((cen[:, 0] - org2[0]) / res).astype(int), 0, W - 1); gj = np.clip(((cen[:, 1] - org2[1]) / res).astype(int), 0, H - 1)
    keep = near[gi, gj] & (cen[:, 2] * s < a.max_z) & ~((cen[:, 2] < 0.10) & (np.abs(nz) > 0.7))
    f = f[keep]
    adj = trimesh.Trimesh(v, f, process=False).face_adjacency
    comps = trimesh.graph.connected_components(adj, nodes=np.arange(len(f)), min_len=1)
    big = np.zeros(len(f), bool)
    for c in comps:
        if len(c) >= 3000:
            big[c] = True
    nfl = int((~big).sum()); f = f[big]
    f, nfill = fill_small_holes(v, f)
    print(f"scan: removed {nfl:,} faces in floating bits, filled {nfill:,} faces of small holes, kept {len(f):,}")
    used = np.unique(f); remap = -np.ones(len(v), int); remap[used] = np.arange(len(used))
    v, f, col = v[used], remap[f], col[used]
    col = grade(np.clip(col[:, :3], 0, 255).astype(np.uint8)).astype(float)
    wall_col = np.median(col[(v[:, 2] > 0.8) & (v[:, 2] < 2.0)], axis=0) / 255.0
    v, f, col = decimate(v, f, col, a.faces)
    side = write_textured_obj(out / "room.obj", out / "room_tex.png", v, f, col)
    print(f"room.obj: {len(f):,} faces ({side}x{side} texture)")

    # ---- furniture collision: smoothed occupancy -> watertight surface -> convex pieces
    vx = np.load(a.robot_dir / "voxels.npz"); vs = float(vx["voxel_size"]); org = vx["origin"]; idx = vx["indices"]
    cv_ = org + (idx + 0.5) * vs
    gi = np.clip(((cv_[:, 0] - org2[0]) / res).astype(int), 0, W - 1); gj = np.clip(((cv_[:, 1] - org2[1]) / res).astype(int), 0, H - 1)
    inner = ndi.binary_erosion(pmask, structure=disk(2))                     # more than 10 cm from the wall faces
    ok = inner[gi, gj] & (cv_[:, 2] * s > a.min_z) & (cv_[:, 2] * s < a.max_z)
    if len(objp):
        from scipy.spatial import cKDTree
        ok &= cKDTree(objp).query(cv_, distance_upper_bound=0.08)[0] > 0.08  # the objects bring their own collision
    idx = idx[ok]
    cams = a.robot_dir / "cameras_metric.json"
    walk = np.array([c["C"][:2] for c in json.loads(cams.read_text())]) if cams.exists() else []
    if len(idx) and len(walk) > 1:                     # whoever filmed walked here, so it is free: keeps doorways open
        from scipy.spatial import cKDTree
        path = np.concatenate([np.linspace(p, q, 1 + int(np.linalg.norm(q - p) / 0.05)) for p, q in zip(walk[:-1], walk[1:])
                               if np.linalg.norm(q - p) < 1.0])                     # not across a jump in the camera track
        away = cKDTree(path).query((org + (idx + 0.5) * vs)[:, :2])[0] * s > 0.3     # Pioneer is 0.24 m from centre to side
        print(f"walked path: cleared {int((~away).sum()):,} furniture voxels within 0.3 m of it")
        idx = idx[away]
    pieces, ng = [], 0
    if len(idx):
        G = np.zeros(idx.max(0) + 1, bool); G[tuple(idx.T)] = True
        pieces, ng = convex_pieces(G, org, vs, a.hull_threshold)
    print(f"collision: {len(pieces)} convex pieces from {ng} furniture groups")
    if a.objects:                                                            # hand- or agent-made shapes replace scanned ones
        bodies = [apply_library(apply_shape(b, a.objects), a.objects) for b in bodies]
    if bodies:                                                               # nothing may start inside something else: walls stay,
        box = trimesh.creation.box                                           # then small objects, then big ones, the room gives way last
        solids = []
        for c, hl, th in slabs:
            w = box((2 * hl, 0.1, a.height), trimesh.transformations.rotation_matrix(th, [0, 0, 1])).apply_translation([*c, a.height / 2])
            solids.append((np.asarray(w.vertices), np.asarray(w.faces)))
        for b in sorted(bodies, key=lambda b: (b["info"].get("on_floor", True), sum(np.prod(np.ptp(q, axis=0)) for q, _ in b["pieces"]))):
            mine = [t for t in (trim((q + b["center"], g), solids) for q, g in b["pieces"]) if t]
            b["pieces"] = [(q - b["center"], g) for q, g in mine]
            solids += mine
        for b in bodies:
            if not b["pieces"]:
                print(f"  {b['info']['name']}: dropped, it was entirely inside something else")
        bodies = [b for b in bodies if b["pieces"]]
        pieces = [t for t in (trim(p, solids[len(slabs):]) for p in pieces) if t]
    for i, (pv_, pf_) in enumerate(pieces):
        h = trimesh.Trimesh(pv_, pf_)
        h.export(out / "hulls" / f"hull_{i}.obj")

    for b in bodies:
        n = b["info"]["name"]; (out / "objects").mkdir(exist_ok=True)
        ov, of, oc = decimate(b["v"], b["f"], grade(np.clip(b["col"], 0, 255).astype(np.uint8)).astype(float), 60000)
        if b.get("library") or not (a.objects and write_photo_obj(b, a.objects, a.robot_dir, out / "objects", grade)):   # photos on the shape's faces
            write_textured_obj(out / "objects" / f"{n}.obj", out / "objects" / f"{n}.png", ov, of, oc)
        for i, (q, g) in enumerate(b["pieces"]):
            trimesh.Trimesh(q, g).export(out / "objects" / f"{n}_hull_{i}.obj")
        b["pose"] = (b["center"] * s, np.array([1.0, 0, 0, 0]))

    # ---- scene.xml
    L = ['<mujoco model="scanned_floorplan_snapped">', '  <compiler angle="radian" meshdir="." texturedir="."/>', '  <option gravity="0 0 -9.81"/>',
         '  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.6 0.6 0.6" diffuse="0.6 0.6 0.6" specular="0 0 0"/></visual>',
         '  <asset>',
         '    <texture name="room_tex" type="2d" file="room_tex.png"/>', '    <material name="room_mat" texture="room_tex" specular="0" shininess="0"/>',
         '    <texture name="floor_tex" type="2d" file="floor_tex.png"/>', '    <material name="floor_mat" texture="floor_tex" specular="0" shininess="0"/>',
         f'    <mesh name="room" file="room.obj" scale="{s} {s} {s}" inertia="shell"/>', '    <mesh name="floor" file="floor.obj" inertia="shell"/>']
    for i in range(len(pieces)):
        L.append(f'    <mesh name="hull_{i}" file="hulls/hull_{i}.obj" scale="{s} {s} {s}" inertia="convex"/>')
    sc = f'scale="{s} {s} {s}"'
    for b in bodies:
        n = b["info"]["name"]
        L += [f'    <texture name="{n}_tex" type="2d" file="objects/{n}.png"/>', f'    <material name="{n}_mat" texture="{n}_tex" specular="0" shininess="0"/>',
              f'    <mesh name="{n}" file="objects/{n}.obj" {sc} inertia="shell"/>']
        L += [f'    <mesh name="{n}_hull_{i}" file="objects/{n}_hull_{i}.obj" {sc} inertia="convex"/>' for i in range(len(b["pieces"]))]
    L += ['  </asset>', '  <worldbody>', '    <light pos="0 0 6" dir="0 0 -1" diffuse="0.5 0.5 0.5"/>',
          '    <geom name="floor_collision" type="plane" size="40 40 0.1" group="3" rgba="0.5 0.5 0.5 0.0"/>',
          '    <geom name="floor_visual" type="mesh" mesh="floor" material="floor_mat" contype="0" conaffinity="0" group="2"/>',
          '    <geom name="furniture_visual" type="mesh" mesh="room" material="room_mat" contype="0" conaffinity="0" group="2"/>']
    rgba = " ".join(f"{c:.3f}" for c in np.append(wall_col, 1.0))
    for i, (c, hl, th) in enumerate(slabs):
        L.append(f'    <geom name="wall_{i}" type="box" pos="{c[0]*s:.3f} {c[1]*s:.3f} {a.height/2*s:.3f}" size="{hl*s:.3f} {0.05*s:.3f} {a.height/2*s:.3f}" '
                 f'euler="0 0 {th:.5f}" rgba="{rgba}" group="2"/>')
    for i in range(len(pieces)):
        L.append(f'    <geom name="furn_{i}" type="mesh" mesh="hull_{i}" group="3" rgba="0.8 0.3 0.2 0.0"/>')

    def body_xml(b, asleep):
        n = b["info"]["name"]; pos, quat = b["pose"]
        vol = np.array([max(trimesh.Trimesh(q, g).convex_hull.volume, 1e-7) for q, g in b["pieces"]])
        X = [f'    <body name="{n}" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}"{' sleep="init"' if asleep else ''}>',
             f'      <freejoint name="{n}_free"/>']
        X.append(f'      <geom name="{n}_visual" type="mesh" mesh="{n}" material="{n}_mat" contype="0" conaffinity="0" group="2" mass="0"/>')
        X += [f'      <geom name="{n}_col_{i}" type="mesh" mesh="{n}_hull_{i}" group="3" rgba="0.2 0.6 0.9 0.0" friction="{friction_of(b["info"])} 0.01 0.001" '
              f'mass="{mass_of(b["info"]) * w:.5f}"/>' for i, w in enumerate(vol / vol.sum())]
        return X + ['    </body>']

    def write(asleep=False):
        X = [ln for b in bodies for ln in body_xml(b, asleep)]
        head = [ln.replace('<option gravity="0 0 -9.81"/>', '<option gravity="0 0 -9.81"><flag sleep="enable"/></option>') for ln in L] if asleep else L
        (out / "scene.xml").write_text("\n".join(head + X + ['  </worldbody>', '</mujoco>']))

    write()
    if bodies:                                                               # come to rest once, start from there
        rest = settle(out / "scene.xml", [b["info"]["name"] for b in bodies])
        print(f"objects: {len(bodies)} free bodies (asleep until touched)")
        for b in bodies:
            n = b["info"]["name"]; pos, quat, moved, tilt = rest[n]
            ok = moved < 0.10 and tilt < 10                                  # else (a leaning pillow slides down): start as scanned
            if ok:
                b["pose"] = (pos, quat)
            print(f"  {n:<18} {mass_of(b['info']):5.1f} kg  friction {friction_of(b['info']):.1f}  {len(b['pieces']):2d} pieces  "
                  + (f"rests {moved * 100:.1f} cm from the scan" if ok else f"starts as scanned (would move {moved * 100:.0f} cm, tilt {tilt:.0f} deg)"))
        write(asleep=True)
    np.savez(out / "footprint.npz", env=pmask, origin=org2 * s, res=res * s)   # metres in the scaled scene
    print(f"wrote {out/'scene.xml'}")
    if not a.no_paint and a.scale == 1.0 and (a.robot_dir / "cameras_metric.json").exists() and (a.robot_dir.parent / "frames").is_dir():
        from paint_walls import paint_scene                                  # imports this module, so not at the top
        paint_scene(out, a.robot_dir)


if __name__ == "__main__":
    sys.exit(main())
