#!/usr/bin/env python3
"""Reference memory for relocalization that survives lighting and scene changes.

After MERLoc (Baumgartner et al., arXiv 2611.34932): keep the scan's keyframes as references,
each with learned features (ALIKED, matched with LightGlue) whose 3D positions come from the
map itself, and pick the references to match against by *pose* (near the robot's last estimate
or odometry) instead of by how similar the images look. On the apartment walks that took
localization of a dim evening walk in a daytime map from 27 % (SIFT against the whole map,
localize.py) to 88 % (tools/reloc_lighting_test.py).

Build once per map (any run.py / hybrid / ViPE / ARKit output folder with a robot/ map):

    python -m robot_link.memory out/living-room          # -> out/living-room/robot/memory.npz

Each keyframe's features get their 3D points by casting rays into robot/mesh_metric.ply from
the keyframe's pose, so the points are in the robot map frame (metres, Z up, floor at Z = 0)
whichever pipeline made the map. Needs torch + kornia (features) and open3d (ray casting) on
the machine that builds the memory; the robot only needs torch + kornia to use it.
"""
from __future__ import annotations

import os

# macOS: PyTorch and pycolmap / OpenCV each bundle libomp, and loading both aborts with
# "OMP: Error #15". Allowing the duplicate is the standard workaround; must be set before
# any of them is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .reloc_map import load_keyframes

ROOT = Path(__file__).resolve().parents[1]
MEMORY = "memory.npz"


class Features:
    """Learned keypoints + LightGlue matching (kornia). 'aliked' (default) or 'xfeat'
    (lighter and faster; what Pioneer's own SLAM uses)."""

    def __init__(self, kind: str = "aliked", max_keypoints: int = 2048):
        import torch
        import kornia.feature as KF
        self.torch, self.kind = torch, kind
        if kind == "aliked":
            self.det = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=max_keypoints).eval()
        elif kind == "xfeat":
            self.det = KF.XFeat.from_pretrained(top_k=max_keypoints).eval()
        else:
            raise ValueError(f"unknown features {kind!r}")
        self.matcher = KF.LightGlue(kind).eval()

    def extract(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        with torch.inference_mode():
            if self.kind == "aliked":
                f = self.det(t)[0]
                kp, desc = f.keypoints, f.descriptors
            else:
                f = self.det.detectAndCompute(t)[0]
                kp, desc = f["keypoints"], f["descriptors"]
        return kp.numpy().astype(np.float32), desc.numpy().astype(np.float32)

    def match(self, ka, da, size_a, kb, db, size_b) -> tuple[np.ndarray, np.ndarray]:
        """Indices (ia, ib) of matched keypoints. size_* = (width, height)."""
        torch = self.torch
        if len(ka) < 8 or len(kb) < 8:
            return np.zeros(0, int), np.zeros(0, int)
        with torch.inference_mode():
            out = self.matcher({
                "image0": {"keypoints": torch.from_numpy(ka)[None], "descriptors": torch.from_numpy(da)[None],
                           "image_size": torch.tensor([size_a])},
                "image1": {"keypoints": torch.from_numpy(kb)[None], "descriptors": torch.from_numpy(db)[None],
                           "image_size": torch.tensor([size_b])}})
        m = out["matches"][0].numpy()
        return m[:, 0].astype(int), m[:, 1].astype(int)


def vlad(desc: np.ndarray, vocab: np.ndarray) -> np.ndarray:
    """VLAD global descriptor (intra-normalised, then L2): the appearance search used for the
    first fix, when there is no pose prior yet."""
    if len(desc) == 0:
        return np.zeros(vocab.size, np.float32)
    d2 = ((desc[:, None, :] - vocab[None]) ** 2).sum(-1)
    a = d2.argmin(1)
    v = np.zeros_like(vocab)
    for k in range(len(vocab)):
        sel = desc[a == k]
        if len(sel):
            v[k] = (sel - vocab[k]).sum(0)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    v = v / np.maximum(n, 1e-9)
    v = v.ravel()
    return (v / max(np.linalg.norm(v), 1e-9)).astype(np.float32)


def raycast_points(scene, kp: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray,
                   max_depth: float) -> np.ndarray:
    """3D map points (N, 3) seen at keypoints kp from the camera (R, t: cam_from_map); NaN
    where the ray misses the mesh or hits beyond max_depth."""
    import open3d as o3d
    C = -R.T @ t
    rays_cam = np.linalg.inv(K) @ np.c_[kp, np.ones(len(kp))].T
    d = (R.T @ rays_cam).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays = np.c_[np.repeat(C[None], len(d), 0), d].astype(np.float32)
    hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    z = hit * (d @ (R.T @ np.array([0, 0, 1.0])))  # depth along the optical axis
    X = C + d * hit[:, None]
    X[~np.isfinite(hit) | (z <= 0.05) | (z > max_depth)] = np.nan
    return X.astype(np.float32)


def build(out_dir: Path, features: str = "aliked", width: int = 960, max_keypoints: int = 2048,
          vocab_size: int = 32, max_depth: float = 8.0, verbose: bool = True) -> Path:
    import open3d as o3d
    sys.path.insert(0, str(ROOT / "recon"))
    from tsdf import read_mesh_ply

    t0 = time.time()
    out_dir = Path(out_dir)
    mesh_path = out_dir / "robot" / "mesh_metric.ply"
    if not mesh_path.exists():
        raise SystemExit(f"{mesh_path} is missing: the memory takes 3D points from the map's mesh")
    V, F, _ = read_mesh_ply(mesh_path)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    frames = load_keyframes(out_dir)
    feat = Features(features, max_keypoints)
    names, Rs, ts, Ks, sizes, offs, kps, descs, pts = [], [], [], [], [], [0], [], [], []
    for f in frames:
        img = cv2.imread(str(f.path))
        if img is None:
            continue
        s = width / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        K = f.K.copy()
        K[:2] *= s
        kp, desc = feat.extract(img)
        X = raycast_points(scene, kp, K, f.R, f.t, max_depth)
        names.append(f.name)
        Rs.append(f.R)
        ts.append(f.t)
        Ks.append(K)
        sizes.append((img.shape[1], img.shape[0]))
        kps.append(kp)
        descs.append(desc)
        pts.append(X)
        offs.append(offs[-1] + len(kp))
    if not names:
        raise SystemExit("no keyframe images could be read")
    D = np.concatenate(descs)
    rng = np.random.default_rng(0)
    sample = D[rng.choice(len(D), min(len(D), 60_000), replace=False)]
    _, _, vocab = cv2.kmeans(sample, vocab_size, None,
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3), 2,
                             cv2.KMEANS_PP_CENTERS)
    g = np.stack([vlad(d, vocab) for d in descs])
    P = np.concatenate(pts)
    path = out_dir / "robot" / MEMORY
    np.savez_compressed(
        path, features=features, width=width, names=np.array(names), R=np.array(Rs), t=np.array(ts),
        K=np.array(Ks), size=np.array(sizes), offsets=np.array(offs), keypoints=np.concatenate(kps),
        descriptors=D.astype(np.float16), points=P, vocab=vocab.astype(np.float32),
        global_desc=g.astype(np.float16))
    if verbose:
        ok = np.isfinite(P[:, 0]).mean() * 100
        print(f"[memory] {len(names)} keyframes, {len(P):,} {features} keypoints ({ok:.0f}% with a 3D "
              f"point on the mesh), {path.stat().st_size/1e6:.0f} MB, {time.time()-t0:.0f}s -> {path}")
    return path


class MemoryLocalizer:
    """Localize a camera image against a reference memory (build() above). Same interface as
    localize.Localizer, plus an optional pose prior:

        loc = MemoryLocalizer(Path("out/living-room"))
        pose = loc.localize(image, K)                      # first fix: appearance search
        pose = loc.localize(image, K, prior=pose)          # then: references near the prior

    prior: a Pose / dict with x, y, z, yaw_deg, pitch_deg in the map frame (the last fix, or the
    last fix moved by odometry). With a prior, the K references within `radius` m that face the
    prior's way are matched; without one, or if that fails, the `n_candidates` references with
    the most similar VLAD descriptor are each matched and the best-matching K kept.

    A fix from the prior that lands more than `gate_m` metres or `gate_deg` degrees from it is
    not trusted: look-alike places (identical doors, posters, tiles) can give a confident wrong
    pose when the prior points at the copy. It is re-solved by appearance instead. (MERLoc itself
    has no such gate; a robot acting on a wrong pose is worse than one that asks again.)"""

    def __init__(self, out_dir: Path, min_inliers: int = 25, k: int = 4, radius: float = 1.5,
                 n_candidates: int = 12, gate_m: float = 1.0, gate_deg: float = 45.0):
        from .localize import Localizer
        self.out_dir = Path(out_dir)
        m = np.load(self.out_dir / "robot" / MEMORY, allow_pickle=False)
        self.kind = str(m["features"])
        self.width = int(m["width"])
        self.names = list(m["names"])
        self.R, self.t, self.K, self.size = m["R"], m["t"], m["K"], m["size"]
        self.C = np.einsum("nji,nj->ni", self.R, -self.t)          # -R^T t
        self.fwd = self.R[:, 2, :]                                  # camera +Z in the map frame
        off = m["offsets"]
        kp, desc, pts = m["keypoints"], m["descriptors"].astype(np.float32), m["points"]
        self.refs = [(kp[a:b], desc[a:b], pts[a:b]) for a, b in zip(off[:-1], off[1:])]
        self.vocab = m["vocab"]
        self.global_desc = m["global_desc"].astype(np.float32)
        self.min_inliers, self.k, self.radius, self.n_candidates = min_inliers, k, radius, n_candidates
        self.gate_m, self.gate_deg = gate_m, gate_deg
        self.features = Features(self.kind, max_keypoints=int(max(len(r[0]) for r in self.refs)))
        self.grid = Localizer._load_grid(self)

    @staticmethod
    def _prior_C_fwd(prior) -> tuple[np.ndarray, np.ndarray] | None:
        if prior is None:
            return None
        p = prior if isinstance(prior, dict) else prior.to_dict()
        if not p.get("ok", True):
            return None
        yaw, pitch = np.radians(p.get("yaw_deg", 0.0)), np.radians(p.get("pitch_deg", 0.0))
        fwd = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), np.sin(pitch)])
        return np.array([p["x"], p["y"], p.get("z", 1.4)]), fwd

    def _pose_retrieve(self, C, fwd) -> np.ndarray:
        d = np.linalg.norm(self.C - C, axis=1)
        cand = np.where(d < self.radius)[0]
        if len(cand) < self.k:
            cand = np.argsort(d)[: 3 * self.k]
        best = cand[np.argsort(-(self.fwd[cand] @ fwd))[: 3 * self.k]]   # facing the prior's way
        return best[np.argsort(d[best])[: self.k]]                        # then the nearest

    def _match_refs(self, kq, dq, size_q, ridx) -> list[tuple[int, np.ndarray, np.ndarray]]:
        out = []
        for ri in ridx:
            kr, dr, Xr = self.refs[ri]
            iq, ir = self.features.match(kq, dq, size_q, kr, dr, tuple(self.size[ri]))
            ok = np.isfinite(Xr[ir, 0]) if len(ir) else np.zeros(0, bool)
            out.append((int(ri), iq[ok], ir[ok]))
        return out

    def _solve(self, kq, matches, K) -> tuple | None:
        obj = np.concatenate([self.refs[ri][2][ir] for ri, _, ir in matches]) if matches else np.zeros((0, 3))
        img = np.concatenate([kq[iq] for _, iq, _ in matches]) if matches else np.zeros((0, 2))
        if len(obj) < self.min_inliers:
            return None
        thr = max(3.0, 0.004 * 2 * K[0, 2])
        try:
            ok, rv, tv, inl = cv2.solvePnPRansac(obj.astype(np.float64), img.astype(np.float64), K, None,
                                                iterationsCount=3000, reprojectionError=thr,
                                                confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:  # degenerate matches (all on one point)
            return None
        if not ok or inl is None or len(inl) < self.min_inliers:
            return None
        inl = inl.ravel()
        rv, tv = cv2.solvePnPRefineLM(obj[inl].astype(np.float64), img[inl].astype(np.float64), K, None, rv, tv)
        proj, _ = cv2.projectPoints(obj[inl], rv, tv, K, None)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - img[inl], axis=1).mean())
        return cv2.Rodrigues(rv)[0], tv.ravel(), len(obj), len(inl), err

    def localize(self, image: np.ndarray, K: np.ndarray, prior=None):
        from .localize import Pose
        s = self.width / image.shape[1]
        img = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        Kq = np.array(K, np.float64).copy()
        Kq[:2] *= s
        kq, dq = self.features.extract(img)
        size_q = (img.shape[1], img.shape[0])
        if len(kq) < self.min_inliers:
            return Pose(False, f"only {len(kq)} features in the image: point the camera at a textured area")
        res, mode, note = None, "", ""
        pc = self._prior_C_fwd(prior)
        if pc is not None:
            matches = self._match_refs(kq, dq, size_q, self._pose_retrieve(*pc))
            res, mode = self._solve(kq, matches, Kq), "pose prior"
            if res is not None:  # gate: a fix far from the prior is likely a look-alike place
                Cr = -res[0].T @ res[1]
                fr = res[0].T @ np.array([0.0, 0.0, 1.0])
                h = lambda v: v[:2] / max(np.linalg.norm(v[:2]), 1e-9)  # noqa: E731
                dang = math.degrees(math.acos(float(np.clip(h(fr) @ h(pc[1]), -1, 1))))
                if np.linalg.norm(Cr[:2] - pc[0][:2]) > self.gate_m or dang > self.gate_deg:
                    res, note = None, "; prior's fix rejected (too far from the prior)"
        if res is None:  # first fix, or the prior was wrong: appearance search, verified by matching
            g = vlad(dq, self.vocab)
            cand = np.argsort(-(self.global_desc @ g))[: self.n_candidates]
            matches = sorted(self._match_refs(kq, dq, size_q, cand), key=lambda m: -len(m[1]))[: self.k]
            res, mode = self._solve(kq, matches, Kq), "appearance" + note
        if res is None:
            n = sum(len(m[1]) for m in matches)
            return Pose(False, f"no consistent pose ({n} matches with the map): is this the room that was "
                               "scanned?", matches=n)
        R, t, n_match, n_inl, err = res
        C = -R.T @ t
        fwd = R.T @ np.array([0.0, 0.0, 1.0])
        pose = Pose(True, f"ok ({mode})", float(C[0]), float(C[1]), float(C[2]),
                    math.degrees(math.atan2(fwd[1], fwd[0])), math.degrees(math.asin(max(-1.0, min(1.0, fwd[2])))),
                    n_match, n_inl, err, R.tolist(), t.tolist())
        if self.grid:
            g = self.grid
            pose.grid_px = [round(float((C[0] - g["origin"][0]) / g["resolution"]), 1),
                            round(float(g["height"] - 1 - (C[1] - g["origin"][1]) / g["resolution"]), 1)]
        return pose


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--features", choices=["aliked", "xfeat"], default="aliked")
    ap.add_argument("--width", type=int, default=960, help="keyframes resized to this width")
    ap.add_argument("--max-keypoints", type=int, default=2048)
    a = ap.parse_args()
    build(a.out_dir, a.features, a.width, a.max_keypoints)


if __name__ == "__main__":
    main()
