#!/usr/bin/env python3
"""Photo view from start to end: a reconstructed scan in, `robot/splat.splat` out.

    python -m robot_link.photo out/basement

1. prepare: cameras refined against the scan's own feature matches, photos undistorted (full size from
   the capture folder when it's still there) -> <map>/splat/{images, sparse/0}
2. train:   Brush (https://github.com/ArthurBrussee/brush) on those photos -> <map>/splat/trained.ply
3. finish:  robot_link.splat puts it in the map frame, small enough for a phone

The robot link does the same by itself after each scan it receives. Training needs a GPU: any Apple
silicon Mac is fine. Brush is looked for in $BRUSH, on the PATH, in /Applications and in ~/Downloads.
Each step is kept, so running it again carries on where it stopped (--redo starts over).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
Progress = Callable[[str, float], None]        # stage ("prepare", "train", "finish"), 0-1
MAX_SIDE = 1600


def _say(stage: str, done: float) -> None:
    print(f"\r[photo] {stage} {done * 100:3.0f}%", end="\n" if done >= 1 else "", flush=True)


# ----------------------------------------------------------------------------- prepare

def _full_size(out_dir: Path, name: str, capture: Path | None) -> Path:
    """The photo as captured if we can find it, else the resized keyframe."""
    if capture:
        for p in (capture / "images" / name, capture / name):
            if p.exists():
                return p
    return out_dir / "frames" / name


def _capture_of(out_dir: Path) -> Path | None:
    src = out_dir / "source.txt"
    p = Path(src.read_text().strip()) if src.exists() else None
    return p if p and p.is_dir() else None


def _refined(out_dir: Path, work: Path, progress: Progress):
    """The map's cameras, refined together with points triangulated from the matches SfM already made."""
    sfm = next((d for d in (out_dir / "dense" / "sfm", out_dir / "sfm") if (d / "database.db").exists()), None)
    if sfm is None:
        return None
    import pycolmap
    cams = {c["name"]: c for c in json.loads((out_dir / "dense" / "cameras.json").read_text())}
    db_path = work / "database.db"
    shutil.copy(sfm / "database.db", db_path)           # pycolmap may write to it
    db = pycolmap.Database.open(db_path) if hasattr(pycolmap.Database, "open") else pycolmap.Database(db_path)
    images = [i for i in db.read_all_images() if i.name in cams]
    db.close()
    cam = next(iter(pycolmap.Reconstruction(sfm / "sparse_best").cameras.values()))
    if cam.model.name != "SIMPLE_RADIAL" or len({i.camera_id for i in images}) != 1:
        raise RuntimeError("expected one SIMPLE_RADIAL camera, as recon/sfm.py makes")
    from .splat import rot_to_quat
    start = work / "start"
    start.mkdir(exist_ok=True)
    (start / "cameras.txt").write_text(f"{images[0].camera_id} SIMPLE_RADIAL {cam.width} {cam.height} "
                                       + " ".join(map(str, cam.params)) + "\n")
    (start / "images.txt").write_text("".join(
        f"{i.image_id} " + " ".join(map(str, [*rot_to_quat(np.array(cams[i.name]["R"])), *cams[i.name]["t"]]))
        + f" {i.camera_id} {i.name}\n\n" for i in images))
    (start / "points3D.txt").write_text("")
    rec = pycolmap.Reconstruction(start)
    opt = pycolmap.IncrementalPipelineOptions()
    rounds = [(24, 6), (8, 3), (4, 2), (4, 2)]          # reprojection (px) and angle (deg) limits, tightening
    tri = work / "triangulated"
    tri.mkdir(exist_ok=True)
    for k, (px, deg) in enumerate(rounds):
        opt.triangulation.create_max_angle_error = opt.triangulation.continue_max_angle_error = deg
        opt.triangulation.merge_max_reproj_error = opt.triangulation.complete_max_reproj_error = px
        opt.mapper.filter_max_reproj_error = px
        rec = pycolmap.triangulate_points(rec, db_path, out_dir / "frames", tri, clear_points=True,
                                          options=opt, refine_intrinsics=False)
        ba = pycolmap.BundleAdjustmentOptions()
        ba.refine_focal_length = ba.refine_extra_params = k > 0
        ba.refine_principal_point = False
        ba.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY
        pycolmap.bundle_adjustment(rec, ba)
        rec.update_point_3d_errors()
        progress("prepare", 0.7 * (k + 1) / len(rounds))
    print(f"\n[photo] {rec.num_points3D():,} points, reprojection error {rec.compute_mean_reprojection_error():.2f} px")
    return rec


def prepare(out_dir: Path, capture: Path | None = None, progress: Progress = _say) -> Path:
    """Writes the training set. Returns its folder."""
    data = out_dir / "splat"
    if (data / "sparse" / "0" / "points3D.bin").exists():
        return data
    capture = capture or _capture_of(out_dir)
    work = out_dir / "splat_work"
    shutil.rmtree(work, ignore_errors=True)
    shutil.rmtree(data, ignore_errors=True)
    work.mkdir(parents=True)
    (data / "images").mkdir(parents=True)
    rec = _refined(out_dir, work, progress)
    if rec is not None:
        cam = next(iter(rec.cameras.values()))
        f, cx, cy, k1 = cam.params
        w, h = cam.width, cam.height
        views = []
        for im in sorted(rec.images.values(), key=lambda i: i.name):
            if sum(p.has_point3D() for p in im.points2D) >= 30:     # too few points: its place is a guess
                T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
                views.append((im.name, T.rotation.matrix(), np.array(T.translation), f, f, cx, cy, w, h))
        pts = [p for p in rec.points3D.values() if p.error < 2 and p.track.length() >= 3]
        xyz, rgb = np.array([p.xyz for p in pts]), np.array([p.color for p in pts], np.uint8)
    else:                                                           # LiDAR capture: ARKit's cameras, fused points
        from .server import _read_ply_xyzrgb
        k1 = 0.0
        views = [(c["name"], np.array(c["R"]), np.array(c["t"]), c["fx"], c["fy"], c["w"] / 2, c["h"] / 2, c["w"], c["h"])
                 for c in json.loads((out_dir / "dense" / "cameras.json").read_text())]
        views = [views[i] for i in np.unique(np.linspace(0, len(views) - 1, 300).astype(int))]
        xyz, rgb = _read_ply_xyzrgb(out_dir / "dense" / "dense.ply")
        pick = np.random.default_rng(0).permutation(len(xyz))[:200_000]
        xyz, rgb = xyz[pick], rgb[pick]
    if len(views) < 20 or len(xyz) < 1000:
        raise RuntimeError(f"not enough to train on: {len(views)} photos, {len(xyz)} points")

    def undistort(v):
        name, R, t, fx, fy, cx, cy, w, h = v
        img = cv2.imread(str(_full_size(out_dir, name, capture)), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if img is None or abs(img.shape[1] / img.shape[0] - w / h) > 0.01:
            img = cv2.imread(str(out_dir / "frames" / name), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        s = img.shape[1] / w                                        # COLMAP counts from the pixel's corner, OpenCV its centre
        K = np.array([[fx * s, 0, cx * s - 0.5], [0, fy * s, cy * s - 0.5], [0, 0, 1.0]])
        o = min(1.0, MAX_SIDE / max(img.shape[:2]))
        W, H = round(img.shape[1] * o), round(img.shape[0] * o)
        Kn = np.array([[fx * s * o * 1.01, 0, W / 2 - 0.5], [0, fy * s * o * 1.01, H / 2 - 0.5], [0, 0, 1.0]])   # 1%: no black edge
        maps = cv2.initUndistortRectifyMap(K, np.array([k1, 0, 0, 0, 0.0]), None, Kn, (W, H), cv2.CV_16SC2)
        cv2.imwrite(str(data / "images" / name), cv2.remap(img, *maps, cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return name, R, t, (W, H, Kn[0, 0], Kn[1, 1])

    done = []
    with ThreadPoolExecutor(min(8, os.cpu_count() or 4)) as pool:
        for r in pool.map(undistort, views):
            done.append(r)
            progress("prepare", 0.7 + 0.29 * len(done) / len(views))
    sys.path.insert(0, str(ROOT / "gpu"))
    from to_colmap import write_model
    ids: dict[tuple, int] = {}
    for *_, c in done:
        ids.setdefault(c, len(ids) + 1)
    write_model(data, {i: ("PINHOLE", W, H, [fx, fy, W / 2, H / 2]) for (W, H, fx, fy), i in ids.items()},
                [(n, ids[c], R, t) for n, R, t, c in done], (xyz, rgb))
    for t in ("cameras", "images", "points3D"):                     # trainers read the .bin files
        (data / "sparse" / "0" / f"{t}.txt").unlink()
    shutil.rmtree(work)
    progress("prepare", 1.0)
    print(f"[photo] {len(done)} photos, {len(xyz):,} points -> {data}")
    return data


# ----------------------------------------------------------------------------- train

def find_brush() -> str | None:
    """The Brush program, or None."""
    if os.environ.get("BRUSH"):
        return shutil.which(os.environ["BRUSH"])
    for n in ("brush_app", "brush"):
        if shutil.which(n):
            return shutil.which(n)
    home = Path.home()
    spots = [f"{d}/{p}" for d in ("/Applications", home / "Applications", home / "Downloads", home / "Desktop", ROOT / "tools")
             for p in ("brush_app", "brush*/brush_app", "Brush*.app/Contents/MacOS/*")]
    return next((p for s in spots for p in sorted(glob.glob(str(s)), reverse=True) if Path(p).is_file() and os.access(p, os.X_OK)), None)


def train(data: Path, steps: int = 30_000, progress: Progress = _say, on_start: Callable | None = None) -> Path:
    """Runs Brush without its window; its progress bar only draws on a terminal, so it gets one."""
    import pty
    ply = data / "trained.ply"
    if ply.exists():
        return ply
    progress("train", 0.0)
    brush = find_brush()
    if not brush:
        raise RuntimeError("Brush isn't installed. Download it from github.com/ArthurBrussee/brush/releases and "
                           "leave it in Downloads, or set BRUSH to its path")
    raw = data / "export"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir()
    leader, follower = pty.openpty()
    proc = subprocess.Popen([brush, str(data), "--total-steps", str(steps), "--export-every", str(steps),
                             "--export-path", str(raw), "--export-name", "trained.ply"],
                            stdout=follower, stderr=follower, stdin=subprocess.DEVNULL, env={**os.environ, "TERM": "xterm-256color"})
    os.close(follower)
    if on_start:
        on_start(proc)
    last, text = deque(maxlen=12), ""
    try:
        while True:
            try:
                chunk = os.read(leader, 4096)
            except OSError:                                         # Linux reports the end as an error
                break
            if not chunk:
                break
            text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text + chunk.decode("utf-8", "replace"))
            *lines, text = re.split(r"[\r\n]+", text)
            last.extend(s for s in lines if s.strip())
            for at, _ in re.findall(rf"(\d+)/({steps})\b", " ".join([*lines, text])):
                progress("train", min(int(at) / steps, 0.99))
            text = text[-2000:]
    finally:
        os.close(leader)
        code = proc.wait()
    made = raw / "trained.ply"
    if code or not made.exists():
        raise RuntimeError(f"Brush stopped ({code}): " + " | ".join(last)[-600:])
    made.replace(ply)
    shutil.rmtree(raw)
    progress("train", 1.0)
    return ply


# ----------------------------------------------------------------------------- all of it

def make(out_dir: Path, capture: Path | None = None, steps: int = 30_000, progress: Progress = _say,
         on_start: Callable | None = None) -> Path:
    from .splat import build
    data = prepare(out_dir, capture, progress)
    ply = train(data, steps, progress, on_start)
    progress("finish", 0.0)
    dst = build(out_dir, ply, data / "sparse" / "0" / "images.bin")
    progress("finish", 1.0)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="the map's folder, e.g. out/basement")
    ap.add_argument("--capture", type=Path, help="the capture folder, for full-size photos (default: where the map came from)")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--prepare-only", action="store_true", help="stop before training")
    ap.add_argument("--redo", action="store_true", help="throw away the earlier training set and result")
    a = ap.parse_args()
    if a.redo:
        shutil.rmtree(a.out_dir / "splat", ignore_errors=True)
    if a.prepare_only:
        prepare(a.out_dir, a.capture)
    else:
        make(a.out_dir, a.capture, a.steps)


if __name__ == "__main__":
    main()
