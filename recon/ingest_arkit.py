"""Ingest a folder recorded by the iOS ScanCapture app (ios/).

Two paths:
  * LiDAR iPhones (Pro models): fuse ARKit LiDAR depth with ARKit metric poses directly.
    No SfM needed; output is metric and gravity-aligned. Seconds on a laptop.
  * Non-LiDAR iPhones: run SfM + dense stereo on the RGB frames, then Sim(3)-align the
    SfM trajectory to the ARKit trajectory, which makes the result metric and gravity-aligned.

Both write <out>/dense.ply + <out>/cameras.json in the same format as mvs.py
(COLMAP convention: cam_from_world, camera x right / y down / z forward).
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np

from mvs import remove_outliers, voxel_downsample, write_ply

# ARKit camera (x right, y up, z back)  ->  CV camera (x right, y down, z forward)
FLIP = np.diag([1.0, -1.0, -1.0])


def _parse_nerfstudio_frame(i, f, top):
    """One frame in nerfstudio / PhoneScan style (c2w row-major, OpenGL == ARKit camera axes)."""
    g = lambda k, d=None: f.get(k, top.get(k, d))
    w, h = int(g("w")), int(g("h"))
    K = np.array([[g("fl_x"), 0, g("cx", w / 2)], [0, g("fl_y", g("fl_x")), g("cy", h / 2)], [0, 0, 1.0]])
    T = np.array(f["transform_matrix"], dtype=np.float64)
    Rwc = T[:3, :3] @ FLIP
    C = T[:3, 3]
    R = Rwc.T
    e = {"index": i, "rgb": f["file_path"], "width": w, "height": h,
         "K": K, "R": R, "t": -R @ C, "C": C}
    if f.get("depth_file_path"):
        e["depth"] = f["depth_file_path"]
    conf = f.get("confidence_file_path") or f.get("confidence_path")
    if conf:
        e["confidence"] = conf
    return e


def _parse_scancapture_frame(f):
    """One frame in ScanCapture style (column-major ARKit matrices)."""
    T = np.array(f["world_from_camera"], dtype=np.float64).reshape(4, 4).T
    K = np.array(f["intrinsics"], dtype=np.float64).reshape(3, 3).T
    Rwc = T[:3, :3] @ FLIP  # world_from_cvcam rotation
    C = T[:3, 3]
    R = Rwc.T  # cam_from_world
    return {**f, "R": R, "t": -R @ C, "C": C, "K": K}


def read_depth(cap: Path, f):
    """Depth in metres + confidence (or None) for either capture format."""
    path = cap / f["depth"]
    if path.suffix == ".bin":
        D = np.fromfile(path, dtype=np.float32).reshape(f["depth_height"], f["depth_width"])
    else:  # 16-bit PNG in millimetres
        D = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    conf = None
    if "confidence" in f:
        cp = cap / f["confidence"]
        conf = (np.fromfile(cp, dtype=np.uint8).reshape(D.shape) if cp.suffix == ".bin"
                else cv2.imread(str(cp), cv2.IMREAD_UNCHANGED))
        if conf is not None and conf.ndim == 3:
            conf = conf[..., 0]
        if conf is not None and conf.shape != D.shape:
            conf = cv2.resize(conf, (D.shape[1], D.shape[0]), interpolation=cv2.INTER_NEAREST)
    return D, conf


def load_capture(cap: Path):
    """Read ScanCapture (frames.jsonl) or PhoneScan / nerfstudio (transforms.json) captures.

    transforms.json wins when present. A crash-interrupted PhoneScan capture may only have
    frames.jsonl, so each jsonl line is parsed by whichever schema its keys match.
    """
    if (cap / "transforms.json").exists():
        j = json.loads((cap / "transforms.json").read_text())
        return [_parse_nerfstudio_frame(i, f, j) for i, f in enumerate(j["frames"])]
    out = []
    for i, line in enumerate(l for l in (cap / "frames.jsonl").read_text().splitlines() if l.strip()):
        try:
            f = json.loads(line)
        except json.JSONDecodeError:  # last line cut off by a crash
            continue
        out.append(_parse_nerfstudio_frame(i, f, {}) if "transform_matrix" in f
                   else _parse_scancapture_frame(f))
    return out


def fuse_lidar(cap: Path, frames, out: Path, voxel=0.01, min_conf=2, max_depth=5.0):
    allP, allC = [], []
    for f in frames:
        if "depth" not in f:
            continue
        D, conf = read_depth(cap, f)
        dh, dw = D.shape
        ok = np.isfinite(D) & (D > 0.1) & (D < max_depth)
        if conf is not None:
            ok &= conf >= min_conf
        img = cv2.imread(str(cap / f["rgb"]))
        h, w = img.shape[:2]
        sx, sy = dw / w, dh / h
        K = f["K"].copy()
        K[0] *= sx
        K[1] *= sy
        small = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)
        ys, xs = np.nonzero(ok)
        z = D[ys, xs]
        pix = np.stack([xs + 0.5, ys + 0.5, np.ones_like(xs, dtype=float)], 1)
        Xc = (pix @ np.linalg.inv(K).T) * z[:, None]
        Xw = (Xc - f["t"]) @ f["R"]
        allP.append(Xw)
        allC.append(small[ys, xs, ::-1])
    if not allP:
        return False
    P = np.concatenate(allP)
    C = np.concatenate(allC)
    P, C, cnt = voxel_downsample(P, C, voxel)
    keep = cnt >= 2
    P, C = remove_outliers(P[keep], C[keep])
    write_ply(out / "dense.ply", P, C)
    print(f"[arkit] LiDAR fusion: {len(P):,} points (voxel {voxel*100:.0f} cm)")
    return True


def umeyama(src, dst):
    """Similarity (s, R, t) minimising ||dst - (s R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(S) @ E) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def sfm_aligned(cap: Path, frames, out: Path, max_frames: int = 300, max_side: int = 1280):
    """No LiDAR: SfM (seeded with the ARKit positions) + dense stereo + TSDF mesh, then one
    Sim(3) onto the ARKit trajectory, which makes everything metric and gravity-aligned.

    The app keeps a frame every 5 cm / 5 deg, so a few minutes of walking is ~800 full-size
    frames: as with video, up to `max_frames` evenly spaced keyframes are used, resized to
    `max_side` px, written to <scan>/frames/ (where robot_link looks for keyframes).
    Returns the frames used, with their intrinsics scaled to the resized images."""
    from mvs import run_mvs
    from robot_map import read_ply
    from sfm import run_sfm
    from tsdf import read_mesh_ply, write_mesh_ply
    if len(frames) > max_frames:
        keep = np.unique(np.linspace(0, len(frames) - 1, max_frames).round().astype(int))
        frames = [frames[i] for i in keep]
    img_dir = out.parent / "frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    used = []
    for f in frames:
        img = cv2.imread(str(cap / f["rgb"]))
        if img is None:
            continue
        sc = min(1.0, max_side / max(img.shape[:2]))
        if sc < 1.0:
            img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(img_dir / Path(f["rgb"]).name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        K = f["K"].copy()
        K[:2] *= img.shape[1] / f["width"]
        used.append({**f, "K": K, "width": img.shape[1], "height": img.shape[0]})
    print(f"[arkit] {len(used)} keyframes at {used[0]['width']}x{used[0]['height']} -> {img_dir}")
    priors = {Path(f["rgb"]).name: f["C"].tolist() for f in used}
    run_sfm(img_dir, out / "sfm", position_priors=priors, continuous_video=True)
    P, C, views = run_mvs(out / "sfm" / "sparse_best", img_dir, out / "mvs")
    by_name = {Path(f["rgb"]).name: f for f in used}
    src = np.array([v.C for v in views if v.name in by_name])
    dst = np.array([by_name[v.name]["C"] for v in views if v.name in by_name])
    s, R, t = umeyama(src, dst)
    err = np.linalg.norm((s * src @ R.T + t) - dst, axis=1)
    print(f"[arkit] Sim3 SfM->ARKit: scale={s:.4f}, trajectory RMSE={np.sqrt((err**2).mean())*100:.1f} cm")
    P, C = read_ply(out / "mvs" / "dense.ply")
    write_ply(out / "dense.ply", s * P @ R.T + t, C)
    mesh = out / "mvs" / "mesh.ply"
    if mesh.exists():  # the TSDF surface, moved into the same metric ARKit frame
        V, F, Cm = read_mesh_ply(mesh)
        write_mesh_ply(out / "mesh.ply", (s * V @ R.T + t).astype(np.float32), F, Cm)
    return used


def ingest(cap: Path, out: Path, force_sfm=False):
    out.mkdir(parents=True, exist_ok=True)
    frames = load_capture(cap)
    has_depth = any("depth" in f for f in frames)
    print(f"[arkit] {len(frames)} frames, LiDAR depth: {has_depth}")
    if has_depth and not force_sfm:
        fuse_lidar(cap, frames, out)
    else:
        frames = sfm_aligned(cap, frames, out)
    cams = [{"name": Path(f["rgb"]).name, "R": f["R"].tolist(), "t": f["t"].tolist(),
             "C": f["C"].tolist(), "fx": float(f["K"][0, 0]), "fy": float(f["K"][1, 1]),
             "w": f["width"], "h": f["height"]} for f in frames]
    (out / "cameras.json").write_text(json.dumps(cams))
    return out / "dense.ply", out / "cameras.json"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--force-sfm", action="store_true")
    a = ap.parse_args()
    ingest(a.capture, a.out, a.force_sfm)
