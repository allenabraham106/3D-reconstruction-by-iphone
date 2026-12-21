#!/usr/bin/env python3
"""Replay another walk of the same place through robot_link's localizers, the way a robot would.

The map is one walk (its robot/ folder, with reloc_map.npz for SIFT and memory.npz for the
learned-feature memory). The queries are the frames of another walk, in order. The truth comes
from solving both walks together (recon/merge_scans.py --cameras-only).

  sift          robot_link/localize.py: SIFT against the whole map, every frame on its own
  memory-first  robot_link/memory.py with no prior: the first fix, every frame on its own
  memory-track  robot_link/memory.py with the previous fix as the prior (if it is from the last
                --max-gap queries), as robot_link/server.py does for a moving robot

    python recon/merge_scans.py out/joint --scan out/IMG_6077 --cross 0-274 \\
        --scan out/IMG_6070 --cross 0-231 --cross-step 4 --cameras-only
    python -m robot_link.reloc_map out/IMG_6077 && python -m robot_link.memory out/IMG_6077
    python tools/reloc_track_test.py out/IMG_6077 out/IMG_6070 out/joint/dense/cameras.json \\
        --map-tag A --query-tag B --every 2
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "recon"))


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


def ground_truth(map_run: Path, joint_cams: Path, map_tag: str, query_tag: str):
    """Query cameras (name -> (R cam_from_map, C)) in the map walk's robot frame."""
    J = {c["name"]: c for c in json.loads(joint_cams.read_text())}
    own = {c["name"]: c for c in json.loads((map_run / "dense" / "cameras.json").read_text())}
    common = [n for n in own if f"{map_tag}_{n}" in J]
    src = np.array([J[f"{map_tag}_{n}"]["C"] for n in common])
    dst = np.array([own[n]["C"] for n in common])
    s, Rs, ts = umeyama(src, dst)                             # joint -> map walk's SfM frame
    T = json.loads((map_run / "robot" / "map_transform.json").read_text())
    Rm, z0, sc, xy0 = np.array(T["R"]), T["z0"], T["scale"], np.array(T["xy0"])

    def to_robot(X):                                          # robot_map.to_map
        Y = Rm @ X
        Y[2] -= z0
        Y = Y * sc
        Y[:2] -= xy0
        return Y
    out = {}
    for name, c in J.items():
        if not name.startswith(query_tag + "_"):
            continue
        C_sfm = s * Rs @ np.array(c["C"]) + ts
        R_sfm = np.array(c["R"]) @ Rs.T                       # cam_from_(map walk's SfM frame)
        out[name[len(query_tag) + 1:]] = (R_sfm @ Rm.T, to_robot(C_sfm))
    res = np.linalg.norm(s * src @ Rs.T + ts - dst, axis=1) * sc
    return out, float(np.median(res))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_run", type=Path, help="run.py output of the map walk (robot/ with the maps)")
    ap.add_argument("query_run", type=Path, help="run.py output of the query walk (frames/, dense/cameras.json)")
    ap.add_argument("joint_cameras", type=Path, help="merge_scans.py --cameras-only output, dense/cameras.json")
    ap.add_argument("--map-tag", default="A")
    ap.add_argument("--query-tag", default="B")
    ap.add_argument("--every", type=int, default=2, help="every k-th query keyframe (in walking order)")
    ap.add_argument("--max-gap", type=int, default=3, help="memory-track: prior from at most this many queries ago")
    ap.add_argument("--tol-m", type=float, default=0.25)
    ap.add_argument("--tol-deg", type=float, default=10.0)
    ap.add_argument("--methods", default="sift,memory-first,memory-track")
    ap.add_argument("--out", type=Path, help="per-frame results as JSON")
    a = ap.parse_args()

    from robot_link.localize import Localizer
    from robot_link.memory import MemoryLocalizer
    gt, res_m = ground_truth(a.map_run, a.joint_cameras, a.map_tag, a.query_tag)
    print(f"[gt] {len(gt)} query frames in the map frame; joint-vs-own camera residual {res_m*100:.1f} cm")
    qcams = {c["name"]: c for c in json.loads((a.query_run / "dense" / "cameras.json").read_text())}
    names = [n for n in sorted(qcams) if n in gt][:: a.every]
    methods = a.methods.split(",")
    locs = {}
    if "sift" in methods:
        locs["sift"] = Localizer(a.map_run)
    if any(m.startswith("memory") for m in methods):
        mem = MemoryLocalizer(a.map_run)
        locs.update({m: mem for m in methods if m.startswith("memory")})
    results = {m: [] for m in methods}
    last = {"pose": None, "i": -99}
    for i, n in enumerate(names):
        img = cv2.imread(str(a.query_run / "frames" / n))
        c = qcams[n]
        sx = img.shape[1] / c["w"]
        K = np.array([[c["fx"] * sx, 0, c["w"] / 2 * sx], [0, c["fy"] * sx, c["h"] / 2 * sx], [0, 0, 1.0]])
        Rg, Cg = gt[n]
        for m in methods:
            t0 = time.time()
            if m == "memory-track":
                prior = last["pose"] if i - last["i"] <= a.max_gap else None
                p = locs[m].localize(img, K, prior=prior)
            else:
                p = locs[m].localize(img, K)
            dt = time.time() - t0
            r = {"frame": n, "ok": p.ok, "reason": p.reason, "t": round(dt, 2)}
            if p.ok:
                e = float(np.linalg.norm(np.array([p.x, p.y, p.z]) - Cg))
                Rp = np.array(p.R)
                ang = float(np.degrees(np.arccos(np.clip((np.trace(Rp @ Rg.T) - 1) / 2, -1, 1))))
                r.update(err_m=round(e, 3), err_deg=round(ang, 2), hit=e < a.tol_m and ang < a.tol_deg)
                if m == "memory-track":  # the robot can't tell right from wrong: any fix seeds the next
                    last.update(pose=p, i=i)
            else:
                r["hit"] = False
            results[m].append(r)
        if i % 10 == 9 or i == len(names) - 1:
            print(f"[q] {i+1}/{len(names)} hits " + " ".join(f"{m}={sum(x['hit'] for x in results[m])}"
                                                           for m in methods), flush=True)
    print(f"\n{'method':14s} {'answered':>9s} {'right (' + str(int(a.tol_m*100)) + ' cm/' + str(int(a.tol_deg)) + ' deg)':>20s}"
          f" {'wrong':>6s} {'median err':>11s} {'time':>7s}")
    for m, rs in results.items():
        hits = [r for r in rs if r["hit"]]
        wrong = [r for r in rs if r["ok"] and not r["hit"]]
        print(f"{m:14s} {sum(r['ok'] for r in rs):>4d}/{len(rs):<4d} {len(hits):>10d} ({100*len(hits)/max(len(rs),1):.0f}%)"
              f" {len(wrong):>9d} {(np.median([r['err_m'] for r in hits])*100 if hits else float('nan')):>8.1f} cm"
              f" {np.mean([r['t'] for r in rs]):>5.2f} s")
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
