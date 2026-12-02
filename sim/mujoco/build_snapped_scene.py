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

--scale rescales everything: video-only scans get their metres from an assumed phone height, so measure one real dimension.
Needs: numpy scipy opencv trimesh fast-simplification scikit-image coacd.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.ndimage as ndi
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    wallpts = v[(v[:, 2] > 0.3) & (v[:, 2] < 2.0)][:, :2]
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

    # ---- furniture collision: smoothed occupancy -> watertight surface -> convex pieces
    import coacd
    from skimage.measure import marching_cubes
    vx = np.load(a.robot_dir / "voxels.npz"); vs = float(vx["voxel_size"]); org = vx["origin"]; idx = vx["indices"]
    cv_ = org + (idx + 0.5) * vs
    gi = np.clip(((cv_[:, 0] - org2[0]) / res).astype(int), 0, W - 1); gj = np.clip(((cv_[:, 1] - org2[1]) / res).astype(int), 0, H - 1)
    inner = ndi.binary_erosion(pmask, structure=disk(2))                     # more than 10 cm from the wall faces
    ok = inner[gi, gj] & (cv_[:, 2] * s > a.min_z) & (cv_[:, 2] * s < a.max_z)
    idx = idx[ok]
    G = np.zeros(idx.max(0) + 3, bool); G[idx[:, 0] + 1, idx[:, 1] + 1, idx[:, 2] + 1] = True
    G = ndi.binary_closing(G, structure=np.ones((3, 3, 3)))
    sm = ndi.gaussian_filter(G.astype(float), 1.0)
    lab3, n3 = ndi.label(sm > 0.45)
    sz = np.bincount(lab3.ravel()); sz[0] = 0
    pieces, nh = [], 0
    for c in np.where(sz >= 60)[0]:
        sub = np.pad(lab3 == c, 1) * 1.0
        vm, fm_, _, _ = marching_cubes(ndi.gaussian_filter(sub, 0.7), 0.5)
        mesh = trimesh.Trimesh(vm, fm_, process=True)
        if len(mesh.faces) > 20000:
            mesh = mesh.simplify_quadric_decimation(face_count=20000)
        wv = org + (mesh.vertices - 1 - 1 + 0.5) * vs                          # undo the two pads (one in G, one in sub)
        mesh = trimesh.Trimesh(wv, mesh.faces, process=True)
        mesh.fix_normals()
        parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices, float), np.asarray(mesh.faces, int)),
                                threshold=a.hull_threshold, max_convex_hull=64, preprocess_mode="auto", seed=0)
        for pv_, pf_ in parts:
            pieces.append((pv_, pf_)); nh += 1
    print(f"collision: {len(pieces)} convex pieces from {int((sz >= 60).sum())} furniture groups")
    for i, (pv_, pf_) in enumerate(pieces):
        h = trimesh.Trimesh(pv_, pf_)
        h.export(out / "hulls" / f"hull_{i}.obj")

    # ---- scene.xml
    L = ['<mujoco model="scanned_floorplan_snapped">', '  <compiler angle="radian" meshdir="." texturedir="."/>', '  <option gravity="0 0 -9.81"/>',
         '  <visual><global offwidth="1280" offheight="720"/><headlight ambient="0.6 0.6 0.6" diffuse="0.6 0.6 0.6" specular="0 0 0"/></visual>',
         '  <asset>',
         '    <texture name="room_tex" type="2d" file="room_tex.png"/>', '    <material name="room_mat" texture="room_tex" specular="0" shininess="0"/>',
         '    <texture name="floor_tex" type="2d" file="floor_tex.png"/>', '    <material name="floor_mat" texture="floor_tex" specular="0" shininess="0"/>',
         f'    <mesh name="room" file="room.obj" scale="{s} {s} {s}" inertia="shell"/>', '    <mesh name="floor" file="floor.obj" inertia="shell"/>']
    for i in range(len(pieces)):
        L.append(f'    <mesh name="hull_{i}" file="hulls/hull_{i}.obj" scale="{s} {s} {s}" inertia="convex"/>')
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
    L += ['  </worldbody>', '</mujoco>']
    (out / "scene.xml").write_text("\n".join(L))
    np.savez(out / "footprint.npz", env=pmask, origin=org2 * s, res=res * s)   # metres in the scaled scene
    print(f"wrote {out/'scene.xml'}")


if __name__ == "__main__":
    sys.exit(main())
