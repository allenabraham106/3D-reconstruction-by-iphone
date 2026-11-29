#!/usr/bin/env python3
"""Does a robot still localize when the lighting changed since the scan? And what helps?

Map: one walk (default IMG_6077, daytime), its SfM keyframe poses, and ViPE depth (scaled per
frame to the SfM points, as gpu/hybrid.py does) to lift every keypoint to 3D.
Queries: frames of another walk of the same place (default IMG_6070, dim evening light).
Ground truth: the three-walk merge (recon/merge_scans.py) has both walks in one frame.

Four localizers, after MERLoc (arXiv 2611.34932): which references to match against, and with
which features.
  global-sift   SIFT against every reference at once (what robot_link/localize.py does today)
  pose-sift     MERLoc pose retrieval: references near a pose prior, best view alignment
                first, the K nearest of those; then SIFT against those only
  app-aliked    appearance retrieval (K most similar thumbnails) + ALIKED / LightGlue
  pose-aliked   MERLoc's classical backend: pose retrieval + ALIKED / LightGlue
The prior is the true pose plus noise (--prior-noise m, --prior-yaw deg), standing in for the
robot's previous estimate or odometry. Success: within --tol-m and 10 degrees.

    python tools/reloc_lighting_test.py --every 4 \
        --map-run out/IMG_6077 --map-vipe out_vipe/default/vipe --map-name IMG_6077 --map-tag C \
        --query-run out/IMG_6070 --query-sfm sfm --query-tag A \
        --merge out/apartment/dense/cameras.json        # recon/merge_scans.py of all the walks

--map-tag / --query-tag are the walks' prefixes in the merge (A, B, C in --scan order).
Needs kornia (pip install kornia); ALIKED / LightGlue weights download on first use.
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "recon"))
sys.path.insert(0, str(ROOT / "gpu"))


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def pose_of(im):
    T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    return T.rotation.matrix(), np.asarray(T.translation)


def K_of(cam, w, h):
    f, cx, cy = cam.params[0], cam.params[1], cam.params[2]
    return np.array([[f * w / cam.width, 0, cx * w / cam.width],
                     [0, f * h / cam.height, cy * h / cam.height], [0, 0, 1.0]])


def rot_err(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra @ Rb.T) - 1) / 2, -1, 1))))


class Aliked:
    """ALIKED keypoints + LightGlue matching (kornia), MERLoc's classical backend."""
    def __init__(self, n=2048):
        import torch
        import kornia.feature as KF
        self.torch = torch
        self.det = KF.ALIKED.from_pretrained("aliked-n16", max_num_keypoints=n).eval()
        self.lg = KF.LightGlue("aliked").eval()

    def extract(self, img):
        torch = self.torch
        t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float() / 255
        with torch.inference_mode():
            f = self.det(t)
        return f[0].keypoints.numpy(), f[0].descriptors.numpy(), img.shape[:2]

    def match(self, a, b):
        torch = self.torch
        (ka, da, (ha, wa)), (kb, db, (hb, wb)) = a, b
        if len(ka) < 8 or len(kb) < 8:
            return np.zeros(0, int), np.zeros(0, int)
        with torch.inference_mode():
            out = self.lg({"image0": {"keypoints": torch.from_numpy(ka)[None], "descriptors": torch.from_numpy(da)[None],
                                      "image_size": torch.tensor([[wa, ha]])},
                           "image1": {"keypoints": torch.from_numpy(kb)[None], "descriptors": torch.from_numpy(db)[None],
                                      "image_size": torch.tensor([[wb, hb]])}})
        m = out["matches"][0].numpy()
        return m[:, 0].astype(int), m[:, 1].astype(int)


class Sift:
    def __init__(self, n=4000, ratio=0.85):
        self.sift, self.ratio = cv2.SIFT_create(n), ratio
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def extract(self, img):
        k, d = self.sift.detectAndCompute(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
        return (np.array([p.pt for p in k], np.float32).reshape(-1, 2),
                d if d is not None else np.zeros((0, 128), np.float32), img.shape[:2])

    def _ratio(self, knn):
        mm = [m for m in knn if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        return np.array([m[0].queryIdx for m in mm], int), np.array([m[0].trainIdx for m in mm], int)

    def match(self, a, b):
        if len(a[1]) < 2 or len(b[1]) < 2:
            return np.zeros(0, int), np.zeros(0, int)
        return self._ratio(self.bf.knnMatch(a[1], b[1], k=2))


def pnp(obj, img, K, min_inl=15):
    if len(obj) < min_inl:
        return None
    thr = max(3.0, 0.004 * 2 * K[0, 2])
    try:
        ok, rv, tv, inl = cv2.solvePnPRansac(obj.astype(np.float64), img.astype(np.float64), K, None,
                                            iterationsCount=3000, reprojectionError=thr, confidence=0.999,
                                            flags=cv2.SOLVEPNP_SQPNP)
    except cv2.error:  # degenerate matches (e.g. all on one point): no pose
        return None
    if not ok or inl is None or len(inl) < min_inl:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(obj[inl].astype(np.float64), img[inl].astype(np.float64), K, None, rv, tv)
    return cv2.Rodrigues(rv)[0], tv.ravel(), len(inl)


def load(a, log):
    import pycolmap
    import hybrid as H
    from vipe_to_pipeline import read_exr_depth
    rng = np.random.default_rng(0)

    # ---- map: keyframes with SfM poses + ViPE depth (SfM units)
    rec = pycolmap.Reconstruction(str(a.map_run / "sfm" / "sparse_best"))
    ims = {im.name: im for im in rec.images.values()}
    names = sorted(ims)
    imgs = {n: cv2.imread(str(a.map_run / "frames" / n)) for n in names}
    fps_f = a.map_vipe.parent / a.map_name / "vipe_fps.txt"
    vfr = H.read_vipe_frames(a.map_vipe, a.map_name)
    pairs = H.pair_frames(names, [imgs[n] for n in names], None, [H.thumb(f) for f in vfr],
                          float(fps_f.read_text()) if fps_f.exists() else None)
    del vfr
    zf = zipfile.ZipFile(a.map_vipe / "depth" / f"{a.map_name}.zip")
    zmap = {int(Path(n).stem): n for n in zf.namelist()}
    refs, scales = [], []
    for n in names:
        if n not in pairs or pairs[n] not in zmap:
            continue
        img = imgs[n]
        D = read_exr_depth(zf.read(zmap[pairs[n]])).astype(np.float32)
        if D.shape != img.shape[:2]:
            D = cv2.resize(D, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        s, _, spread, _ = H.frame_correction(ims[n], rec, D, tilt=False)
        if s is None or spread > 0.15:
            continue
        scales.append(s)
        R, t = pose_of(ims[n])
        sc = a.width / img.shape[1]
        small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        refs.append(dict(name=n, R=R, t=t, C=-R.T @ t, fwd=R.T @ np.array([0, 0, 1.0]),
                         D=cv2.resize(D * s, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST),
                         K=K_of(rec.cameras[ims[n].camera_id], small.shape[1], small.shape[0]),
                         img=small, thumb=H.thumb(small)))
    m_per_unit = 1.0 / float(np.median(scales))  # ViPE's metric scale, as in gpu/hybrid.py
    log(f"[map] {len(refs)} reference keyframes with depth from {a.map_name}; 1 unit = {m_per_unit:.3f} m")

    # ---- ground truth for the queries in the map's SfM frame, via the merge
    J = {c["name"]: c for c in json.loads(a.merge.read_text())}
    allC = {n: -pose_of(ims[n])[0].T @ pose_of(ims[n])[1] for n in names}
    common = [n for n in names if f"{a.map_tag}_{n}" in J]
    src = np.array([J[f"{a.map_tag}_{n}"]["C"] for n in common])
    dst = np.array([allC[n] for n in common])
    s, Rs, ts = umeyama(src, dst)
    res = np.linalg.norm(s * src @ Rs.T + ts - dst, axis=1) * m_per_unit
    log(f"[gt] merge -> map frame via {len(common)} shared frames, residual median {np.median(res)*100:.1f} cm")
    qrec = pycolmap.Reconstruction(str(a.query_run / a.query_sfm / "sparse_best"))
    qims = {im.name: im for im in qrec.images.values()}
    queries = []
    for n in sorted(qims)[:: a.every]:
        key = f"{a.query_tag}_{n}"
        if key not in J:
            continue
        R = np.array(J[key]["R"]) @ Rs.T                      # cam_from_map
        C = s * Rs @ np.array(J[key]["C"]) + ts
        img = cv2.imread(str(a.query_run / "frames" / n))
        sc = a.width / img.shape[1]
        small = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        yaw = np.radians(rng.normal(0, a.prior_yaw))
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
        # the prior: true pose + noise (units). Heading noise about the map's "up", which is
        # roughly the mean camera -y axis
        up = -np.mean([r["R"][1] for r in refs], axis=0)
        up /= np.linalg.norm(up)
        ang = yaw
        Kx = np.array([[0, -up[2], up[1]], [up[2], 0, -up[0]], [-up[1], up[0], 0]])
        Rup = np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx
        noise = rng.normal(0, a.prior_noise / m_per_unit, 3)
        noise -= (noise @ up) * up * 0.8                      # mostly horizontal
        queries.append(dict(name=n, R=R, C=C, img=small,
                            K=K_of(qrec.cameras[qims[n].camera_id], small.shape[1], small.shape[0]),
                            thumb=H.thumb(small), prior_C=C + noise,
                            prior_fwd=Rup @ (R.T @ np.array([0, 0, 1.0]))))
    log(f"[gt] {len(queries)} query frames from {a.query_run.name}")
    return refs, queries, m_per_unit


def run(refs, queries, a, m_per_unit, log):
    methods = a.methods.split(",")
    feats = {}
    if any(m.endswith("sift") for m in methods):
        feats["sift"] = Sift()
    if any(m.endswith("aliked") for m in methods):
        feats["aliked"] = Aliked()
    enc = {}
    for kind, F in feats.items():
        t0 = time.time()
        enc[kind] = [F.extract(r["img"]) for r in refs]
        log(f"[map] encoded {len(refs)} references with {kind} in {time.time()-t0:.0f}s")
    flann = None
    if "global-sift" in methods:  # one descriptor bank over every reference, like robot_link
        bank = np.concatenate([e[1] for e in enc["sift"]]).astype(np.float32)
        owner = np.concatenate([np.full(len(e[1]), i) for i, e in enumerate(enc["sift"])])
        kpi = np.concatenate([np.arange(len(e[1])) for e in enc["sift"]])
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))
        flann.add([bank])
        flann.train()
    Cs = np.array([r["C"] for r in refs])
    fw = np.array([r["fwd"] for r in refs])
    radius_u = a.radius / m_per_unit

    def lift(ri, kp):
        r = refs[ri]
        u = np.clip(kp[:, 0].round().astype(int), 0, r["D"].shape[1] - 1)
        v = np.clip(kp[:, 1].round().astype(int), 0, r["D"].shape[0] - 1)
        z = r["D"][v, u]
        ok = (z > 0.05) & np.isfinite(z)
        xc = (np.linalg.inv(r["K"]) @ np.c_[kp, np.ones(len(kp))].T) * z
        return (xc.T - r["t"]) @ r["R"], ok

    def pose_retrieve(q):
        d = np.linalg.norm(Cs - q["prior_C"], axis=1)
        cand = np.where(d < radius_u)[0]
        if len(cand) < a.k:
            cand = np.argsort(d)[: 3 * a.k]
        best = cand[np.argsort(-(fw[cand] @ q["prior_fwd"]))[: 3 * a.k]]  # best-aligned first
        return best[np.argsort(d[best])[: a.k]]                           # then the K nearest

    def app_retrieve(q):
        return np.argsort([-float((q["thumb"] * r["thumb"]).sum()) for r in refs])[: a.k]

    results = {m: [] for m in methods}
    for qi, q in enumerate(queries):
        fq = {k: F.extract(q["img"]) for k, F in feats.items()}
        for m in methods:
            t0 = time.time()
            kind = "sift" if m.endswith("sift") else "aliked"
            obj, img = [], []
            if m == "global-sift":
                knn = flann.knnMatch(fq["sift"][1].astype(np.float32), k=2)
                qa, bb = feats["sift"]._ratio(knn)
                for a_, b_ in zip(qa, bb):
                    X, ok = lift(owner[b_], enc["sift"][owner[b_]][0][kpi[b_]:kpi[b_] + 1])
                    if ok[0]:
                        obj.append(X[0])
                        img.append(fq["sift"][0][a_])
            else:
                ridx = pose_retrieve(q) if m.startswith("pose") else app_retrieve(q)
                for ri in ridx:
                    i0, i1 = feats[kind].match(fq[kind], enc[kind][ri])
                    if len(i0) == 0:
                        continue
                    X, ok = lift(ri, enc[kind][ri][0][i1])
                    obj += list(X[ok])
                    img += list(fq[kind][0][i0][ok])
            r = pnp(np.array(obj).reshape(-1, 3), np.array(img).reshape(-1, 2), q["K"])
            dt = time.time() - t0
            if r is None:
                results[m].append(dict(ok=False, hit=False, t=dt))
                continue
            R, t, n_inl = r
            e_m = float(np.linalg.norm(-R.T @ t - q["C"])) * m_per_unit
            e_r = rot_err(R, q["R"])
            results[m].append(dict(ok=True, e_m=e_m, e_r=e_r, inl=n_inl, t=dt,
                                   hit=bool(e_m < a.tol_m and e_r < 10)))
        if qi % 5 == 4 or qi == len(queries) - 1:
            log(f"[q] {qi+1}/{len(queries)} hits " + " ".join(
                f"{m}={sum(x['hit'] for x in results[m])}" for m in methods))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map-run", type=Path, required=True)
    ap.add_argument("--map-vipe", type=Path, required=True)
    ap.add_argument("--map-name", default="IMG_6077")
    ap.add_argument("--map-tag", default="C", help="the map walk's prefix in the merge's cameras.json")
    ap.add_argument("--query-run", type=Path, required=True)
    ap.add_argument("--query-sfm", default="sfm_fix")
    ap.add_argument("--query-tag", default="A")
    ap.add_argument("--merge", type=Path, required=True)
    ap.add_argument("--every", type=int, default=6, help="use every k-th query frame")
    ap.add_argument("--k", type=int, default=4, help="references per query (MERLoc: 4-8)")
    ap.add_argument("--radius", type=float, default=1.5, help="pose retrieval radius (m)")
    ap.add_argument("--prior-noise", type=float, default=0.3, help="prior position noise (m)")
    ap.add_argument("--prior-yaw", type=float, default=10.0, help="prior heading noise (deg)")
    ap.add_argument("--tol-m", type=float, default=0.25)
    ap.add_argument("--width", type=int, default=960, help="images resized to this width")
    ap.add_argument("--methods", default="global-sift,pose-sift,app-aliked,pose-aliked")
    ap.add_argument("--out", type=Path, help="write per-query results as JSON")
    a = ap.parse_args()
    log = lambda m: print(m, flush=True)  # noqa: E731
    refs, queries, mpu = load(a, log)
    res = run(refs, queries, a, mpu, log)
    log(f"\n{'method':12s} {'localized':>10s} {'within ' + str(int(a.tol_m*100)) + ' cm/10 deg':>18s} "
        f"{'median err (hits)':>18s} {'time/query':>11s}")
    for m, rs in res.items():
        hits = [r for r in rs if r["hit"]]
        log(f"{m:12s} {sum(r['ok'] for r in rs):>6d}/{len(rs):<3d} {len(hits):>10d} ({100*len(hits)/max(len(rs),1):.0f}%)"
            f" {(np.median([r['e_m'] for r in hits])*100 if hits else float('nan')):>12.1f} cm"
            f" {np.mean([r['t'] for r in rs]):>9.2f} s")
    if a.out:
        a.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "results": res}, indent=1))


if __name__ == "__main__":
    main()
