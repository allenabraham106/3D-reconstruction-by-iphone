"""Split a scan into objects (couch, pillow, lamp, ...) so build_snapped_scene.py can make each one its own MuJoCo body.

    python segment_objects.py <scan_dir> [--weights yoloe-26l-seg.pt] [--classes "couch:60,pillow:0.6,tv"]

scan_dir = out/<scan> with frames/ and robot/ (mesh_metric.ply, cameras_metric.json). Writes to <scan_dir>/objects/:

  detections.npz : 2D instance masks per keyframe (cached; --redetect to run the detector again)
  objects.npz    : surface voxels of every object, for build_snapped_scene.py --objects
  objects.json   : label, size, position, views, movable, mass
  objects.ply    : the scan mesh coloured by object, to look at

How: an open-vocabulary detector (YOLOE, text prompts) masks the objects in every keyframe, turned upright. Each mask is
projected onto the scan mesh by ray casting, which gives a patch of 3 cm surface voxels; patches that cover each other are the
same object seen from different places. A voxel belongs to an object if enough of the views that saw it say so.

Check objects.ply and correct objects.json by hand where needed (label, movable, mass) before building the scene.

Classes: "name:kg" can be moved, a bare "name" is labelled but stays part of the room (doors, TVs on the wall).
Needs: ultralytics (AGPL-3.0, only used by this script) and its CLIP, open3d, opencv, trimesh. No GPU needed (about 1 s a frame).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("couch:60,armchair:30,coffee table:20,side table:10,lamp:3,foosball table:40,treadmill:50,potted plant:8,pillow:0.6,"
           "floor cushion:1.5,chair:7,stool:4,exercise bike:35,office chair:12,desk:30,dining table:35,bed:60,toy:0.5,box:2,"
           "bookshelf:40,storage shelf:20,"
           "tv,tv stand:25,kitchen counter,wine rack,cabinet,rug,stairs,door,window,refrigerator,sink,washing machine,dryer")
ALIKE = [{"coffee table", "side table", "desk", "dining table", "tv stand"}, {"pillow", "floor cushion"},
         {"couch", "armchair"}, {"chair", "office chair", "stool"}, {"bookshelf", "storage shelf", "cabinet"}]   # names the detector mixes up
LOOSE = {"pillow", "lamp", "toy", "box", "potted plant"}          # may rest on other things; the rest stands on the floor
VOX = 0.03                       # surface voxel, metres
RAYS = (320, 240)                # rays per keyframe


# ------------------------------------------------------------------------------------------------------- 2D detection
def quarter_turns(R):
    """How many 90-degree clockwise turns make this camera's image upright (R = cam_from_world, OpenCV axes, world z up)."""
    ux, uy = R[0][2], R[1][2]                                  # world up in the image: x right, y down
    if abs(uy) >= abs(ux):
        return 0 if uy <= 0 else 2
    return 1 if ux < 0 else 3


def detect(scan, cams, names, weights, conf, imgsz):
    from ultralytics import YOLOE
    model = YOLOE(weights)
    model.set_classes(names)
    fid, cls, score, bits = [], [], [], []
    for i, c in enumerate(cams):
        img = cv2.imread(str(scan / "frames" / c["name"]))
        if img is None:
            raise FileNotFoundError(scan / "frames" / c["name"])
        k = quarter_turns(c["R"])
        r = model.predict(np.ascontiguousarray(np.rot90(img, -k)), conf=conf, imgsz=imgsz, retina_masks=False, verbose=False)[0]
        if r.masks is not None:
            for poly, b in zip(r.masks.xyn, r.boxes):
                if len(poly) < 3:
                    continue
                w, h = (RAYS[1], RAYS[0]) if k % 2 else RAYS
                m = np.zeros((h, w), np.uint8)
                cv2.fillPoly(m, [np.round(poly * [w, h]).astype(np.int32)], 1)
                m = np.rot90(m, k)                             # back to the sensor's orientation
                fid.append(i); cls.append(int(b.cls)); score.append(float(b.conf)); bits.append(np.packbits(m))
        if i % 50 == 0:
            print(f"  detecting {i}/{len(cams)}", flush=True)
    return dict(frame=np.array(fid), cls=np.array(cls), score=np.array(score), bits=np.array(bits), names=np.array(names))


# -------------------------------------------------------------------------------------------------------- 3D lifting
class Surface:
    """The scan mesh as 3 cm voxels: which voxel does each pixel of each keyframe see?"""

    def __init__(self, mesh_path):
        import open3d as o3d
        self.o3d = o3d
        self.mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        v, f = np.asarray(self.mesh.vertices), np.asarray(self.mesh.triangles)
        self.cen = v[f].mean(axis=1)
        self.keys, self.face_vox = np.unique(np.floor(self.cen / VOX).astype(np.int64), axis=0, return_inverse=True)
        self.face_vox = self.face_vox.ravel()
        self.scene = o3d.t.geometry.RaycastingScene()
        self.scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(self.mesh))
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        nz = np.abs(n[:, 2]) / (np.linalg.norm(n, axis=1) + 1e-12)
        floor = (self.cen[:, 2] < 0.06) & (nz > 0.7)           # the floor itself never belongs to an object
        self.is_floor = np.bincount(self.face_vox, floor, len(self.keys)) > 0.5 * np.bincount(self.face_vox, minlength=len(self.keys))

    def see(self, c, max_depth):
        W, H = RAYS
        x, y = np.meshgrid((np.arange(W) + 0.5) * c["w"] / W, (np.arange(H) + 0.5) * c["h"] / H)
        R = np.array(c["R"])
        d = np.stack([(x - c.get("cx", c["w"] / 2)) / c["fx"], (y - c.get("cy", c["h"] / 2)) / c["fy"], np.ones_like(x)], -1) @ R
        o = np.broadcast_to(np.array(c["C"]), d.shape)
        hit = self.scene.cast_rays(self.o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))
        t, tri = hit["t_hit"].numpy(), hit["primitive_ids"].numpy()
        vox = np.full((H, W), -1, np.int64)
        ok = np.isfinite(t) & (t < max_depth)                  # d has unit z, so t is the depth
        vox[ok] = self.face_vox[tri[ok]]
        return vox


def largest_patch(keys, ids, reach=2):
    """The biggest connected bunch of voxels: drops what a mask spills onto the wall behind."""
    from scipy import ndimage as ndi
    k = keys[ids]; k = (k - k.min(0)) // reach
    g = np.zeros(k.max(0) + 1, bool); g[tuple(k.T)] = True
    lab, n = ndi.label(g, np.ones((3, 3, 3)))
    if n < 2:
        return ids
    l = lab[tuple(k.T)]
    return ids[l == np.bincount(l).argmax()]


def lift(surf, cams, det, max_depth, min_vox=25):
    """Per detection: its voxels. Per voxel: how many keyframes saw it."""
    seen = np.zeros(len(surf.keys), np.int32)
    patches = []
    for i, c in enumerate(cams):
        vox = surf.see(c, max_depth)
        u, cnt = np.unique(vox[vox >= 0], return_counts=True)
        seen[u] += 1
        for j in np.where(det["frame"] == i)[0]:
            m = np.unpackbits(det["bits"][j])[: RAYS[0] * RAYS[1]].reshape(RAYS[1], RAYS[0])
            m = cv2.erode(m, np.ones((3, 3), np.uint8), borderValue=1).astype(bool)
            uj, cj = np.unique(vox[m & (vox >= 0)], return_counts=True)
            if len(uj) == 0:
                continue
            uj = uj[cj >= 0.5 * cnt[np.searchsorted(u, uj)]]   # most of the voxel's pixels are in the mask
            uj = uj[~surf.is_floor[uj]]
            if len(uj) < min_vox:
                continue
            uj = largest_patch(surf.keys, uj)
            if len(uj) >= min_vox:
                patches.append(dict(vox=uj, cls=int(det["cls"][j]), score=float(det["score"][j]), frame=i))
    return patches, seen


# ----------------------------------------------------------------------------------------------- patches -> objects
def merge(patches, n_vox, n_cls, keys=None, group=None, same=0.4, alike=0.25, cross=0.6):
    """Greedy: biggest patches first, each joins the object it overlaps most, else starts a new one.

    Overlap = shared voxels / the smaller of the two (views see different sides, so IoU is too strict). Patches with
    different labels only join when they cover each other both ways: a pillow lies inside a couch's mask but isn't the couch.
    group: per class, the group of names the detector mixes up (ALIKE); for those, less mutual cover is enough."""
    objs = []
    group = np.arange(n_cls) if group is None else np.asarray(group)

    def overlap(a_vox, a_cls, o):
        inter = int((o["votes"][a_vox] > 0).sum())
        size = int((o["votes"] > 0).sum())
        lo, hi = inter / min(len(a_vox), size), inter / max(len(a_vox), size)
        top = o["cls"].argmax()
        if top == a_cls and lo > same:
            return lo
        return hi if hi > (alike if group[top] == group[a_cls] else cross) else 0.0

    for p in sorted(patches, key=lambda p: -len(p["vox"]) * p["score"]):
        s = [overlap(p["vox"], p["cls"], o) for o in objs]
        if s and max(s) > 0:
            o = objs[int(np.argmax(s))]
        else:
            o = dict(votes=np.zeros(n_vox, np.float32), cls=np.zeros(n_cls), frames=set()); objs.append(o)
        o["votes"][p["vox"]] += 1; o["cls"][p["cls"]] += p["score"]; o["frames"].add(p["frame"])
    changed = True
    while changed:                                             # objects that grew into each other
        changed = False
        objs.sort(key=lambda o: -(o["votes"] > 0).sum())
        for i in range(len(objs)):
            for j in range(len(objs) - 1, i, -1):
                core = np.where(objs[j]["votes"] >= max(1, 0.3 * objs[j]["votes"].max()))[0]
                if overlap(core, objs[j]["cls"].argmax(), objs[i]) > 0:
                    objs[i]["votes"] += objs[j]["votes"]; objs[i]["cls"] += objs[j]["cls"]; objs[i]["frames"] |= objs[j]["frames"]
                    del objs[j]; changed = True
                elif keys is not None and group[objs[i]["cls"].argmax()] == group[objs[j]["cls"].argmax()] \
                        and not objs[i]["frames"] & objs[j]["frames"] and touching(keys, objs[i], objs[j]):
                    objs[i]["votes"] += objs[j]["votes"]; objs[i]["cls"] += objs[j]["cls"]; objs[i]["frames"] |= objs[j]["frames"]
                    del objs[j]; changed = True                # side by side and never both in one photo: one object, two sides
    return objs


def touching(keys, a, b, frac=0.3):
    """At least this share of the smaller one's voxels lies within 9 cm of the other."""
    from scipy.spatial import cKDTree
    ka, kb = (keys[o["votes"] >= max(1, 0.3 * o["votes"].max())] for o in (a, b))
    if len(ka) < len(kb):
        ka, kb = kb, ka
    if (ka.min(0) > kb.max(0) + 3).any() or (kb.min(0) > ka.max(0) + 3).any():
        return False
    return (cKDTree(ka).query(kb, distance_upper_bound=3.01)[0] < 3.01).mean() >= frac


def assign(surf, objs, seen, min_ratio, min_views, min_vox=40):
    """Give every voxel to at most one object. Nested ones (pillow on couch): the smaller object
    wins where at least as many views say so (a couch's back cushion sometimes looks like a pillow, but mostly like couch)."""
    objs = [o for o in objs if len(o["frames"]) >= min_views]
    owner = np.full(len(surf.keys), -1, np.int32)
    objs.sort(key=lambda o: -(o["votes"] > 0).sum())           # big first, small ones overwrite
    for i, o in enumerate(objs):
        ratio = o["votes"] / np.maximum(seen, 1)
        take = (ratio >= min_ratio) & (o["votes"] >= min(2, min_views)) & ~surf.is_floor
        prev = owner >= 0
        if prev.any():
            others = np.stack([q["votes"] for q in objs[:i]]) if i else None
            best = np.zeros(len(owner)); best[prev] = others[owner[prev], np.where(prev)[0]]
            take &= ~prev | (o["votes"] >= best)
        owner[take] = i
    out = []
    for i, o in enumerate(objs):
        ids = np.where(owner == i)[0]
        if len(ids) >= min_vox:
            ids = largest_patch(surf.keys, ids)
        if len(ids) >= min_vox:
            out.append(dict(ids=ids, cls=o["cls"], frames=sorted(o["frames"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_dir", type=Path)
    ap.add_argument("--classes", default=CLASSES, help='comma separated; "name:kg" is movable, "name" stays in the room')
    ap.add_argument("--weights", default="yoloe-26l-seg.pt"); ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=960); ap.add_argument("--redetect", action="store_true")
    ap.add_argument("--max-depth", type=float, default=4.5, help="ignore what is further away than this (metres)")
    ap.add_argument("--min-ratio", type=float, default=0.35, help="share of the views of a voxel that must call it the object")
    ap.add_argument("--min-views", type=int, default=4, help="keyframes an object must be seen in")
    a = ap.parse_args()
    spec = [c.strip().split(":") for c in a.classes.split(",") if c.strip()]
    names = [c[0] for c in spec]; mass = {c[0]: float(c[1]) if len(c) > 1 else None for c in spec}
    out = a.scan_dir / "objects"; out.mkdir(exist_ok=True)
    cams = json.loads((a.scan_dir / "robot" / "cameras_metric.json").read_text())

    cache = out / "detections.npz"
    det = dict(np.load(cache)) if cache.exists() and not a.redetect else None
    if det is None or list(det["names"]) != names:
        det = detect(a.scan_dir, cams, names, a.weights, a.conf, a.imgsz)
        np.savez_compressed(cache, **det)
    print(f"{len(det['cls'])} detections in {len(np.unique(det['frame']))}/{len(cams)} keyframes")

    surf = Surface(a.scan_dir / "robot" / "mesh_metric.ply")
    group = [next((len(names) + g for g, al in enumerate(ALIKE) if n in al), i) for i, n in enumerate(names)]
    patches, seen = lift(surf, cams, det, a.max_depth)
    objs = assign(surf, merge(patches, len(surf.keys), len(names), surf.keys, group), seen, a.min_ratio, a.min_views)

    owner = np.full(len(surf.keys), -1, np.int32)
    info, count = [], {}
    for i, o in enumerate(objs):
        label = names[int(o["cls"].argmax())]
        count[label] = count.get(label, 0) + 1
        owner[o["ids"]] = i
        p = (surf.keys[o["ids"]] + 0.5) * VOX
        lo, hi = p.min(0), p.max(0)
        info.append(dict(id=i, name=f"{label.replace(' ', '_')}_{count[label]}", label=label, movable=mass[label] is not None, mass=mass[label], on_floor=label not in LOOSE,
                         confidence=round(float(o["cls"].max() / o["cls"].sum()), 2), views=len(o["frames"]), voxels=len(o["ids"]),
                         center=[round(float(x), 3) for x in (lo + hi) / 2], size=[round(float(x), 3) for x in hi - lo]))
        print(f"  {info[-1]['name']:<18} {'movable' if info[-1]['movable'] else 'fixed  '} {len(o['frames']):3d} views  "
              f"size {' x '.join(f'{x:.2f}' for x in hi - lo)} m  at ({info[-1]['center'][0]:+.2f}, {info[-1]['center'][1]:+.2f})  z {lo[2]:.2f}-{hi[2]:.2f}")
    np.savez_compressed(out / "objects.npz", keys=surf.keys[owner >= 0], owner=owner[owner >= 0], voxel_size=VOX)
    (out / "objects.json").write_text(json.dumps(info, indent=1))

    # coloured mesh to look at
    rng = np.random.default_rng(3)
    pal = cv2.cvtColor(np.stack([np.linspace(0, 179, max(len(objs), 1), endpoint=False), rng.uniform(150, 255, max(len(objs), 1)),
                                 rng.uniform(170, 255, max(len(objs), 1))], -1).astype(np.uint8)[None], cv2.COLOR_HSV2RGB)[0] / 255.0
    fo = owner[surf.face_vox]
    f = np.asarray(surf.mesh.triangles); col = np.asarray(surf.mesh.vertex_colors).copy() * 0.55 + 0.25
    for i in range(len(objs)):
        vi = np.unique(f[fo == i]); col[vi] = 0.3 * col[vi] + 0.7 * pal[i]
    surf.mesh.vertex_colors = surf.o3d.utility.Vector3dVector(col)
    surf.o3d.io.write_triangle_mesh(str(out / "objects.ply"), surf.mesh)
    print(f"{len(objs)} objects ({sum(x['movable'] for x in info)} movable) -> {out}")


if __name__ == "__main__":
    main()
