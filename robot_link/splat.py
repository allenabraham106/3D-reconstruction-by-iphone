#!/usr/bin/env python3
"""Photo view for the app: put a trained Gaussian splat into a map.

    python -m robot_link.splat out/basement --splat export_30000.ply --images basement_splat/sparse/0/images.bin

`--splat` is a 3DGS .ply (Brush, gsplat, Inria ...) or the .npz made by shrinking one; `--images` is the
COLMAP images.bin the splat was trained with. The training cameras are matched by file name with
the map's own (`robot/cameras_metric.json`), which gives the turn, shift and SCALE from the splat
to the robot map frame: splat training doesn't need metric poses, so the scale is often off.

Writes `robot/splat.splat`, 32 bytes per splat (float x y z, float sx sy sz, uchar r g b a, uchar
qw qx qy qz), in the map frame, in an order that is quick to draw. To keep it small enough for a phone:
  - the view-dependent colour is baked in, as seen from where the cameras actually were;
  - only the `--max` splats that cover the most pixels in the training views are kept.
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

SH0, SH1 = 0.28209479, 0.48860251
PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
             "short": "<i2", "ushort": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4"}


def read_splat(path: Path) -> dict:
    """xyz, opacity (0-1), scale (metres of the splat's frame), rot (w x y z), dc, sh1 (N, rgb, 3)."""
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        g = {k: z[k].astype(np.float32) for k in ("xyz", "opacity", "scale", "rot", "dc")}
        sh1 = z["sh1"].astype(np.float32) / 127 if "sh1" in z else np.zeros((len(g["xyz"]), 9), np.float32)
    else:
        with open(path, "rb") as f:
            head = []
            while not head or head[-1] != "end_header":
                line = f.readline()
                if not line:
                    raise ValueError(f"{path} is not a PLY file")
                head.append(line.decode("ascii", "replace").strip())
            start = f.tell()
        elements = [h.split() for h in head if h.startswith("element")]
        if "format binary_little_endian 1.0" not in head or elements[0][1] != "vertex":
            raise ValueError(f"{path}: expected a binary Gaussian splat PLY")
        end = next((i for i, h in enumerate(head) if h.startswith("element") and h.split()[1] != "vertex"), len(head))
        props = [(h.split()[2], PLY_TYPES[h.split()[1]]) for h in head[:end] if h.startswith("property")]
        v = np.memmap(path, np.dtype(props), "r", start, (int(elements[0][2]),))
        cols = lambda ks: np.stack([np.asarray(v[k], np.float32) for k in ks], 1)
        g = {"xyz": cols("xyz"), "opacity": np.asarray(v["opacity"], np.float32), "dc": cols([f"f_dc_{i}" for i in range(3)]),
             "scale": cols([f"scale_{i}" for i in range(3)]), "rot": cols([f"rot_{i}" for i in range(4)])}
        per = sum(k.startswith("f_rest_") for k in v.dtype.names) // 3   # stored red first, then green, then blue
        sh1 = cols([f"f_rest_{c * per + i}" for c in range(3) for i in range(3)]) if per >= 3 else np.zeros((len(v), 9), np.float32)
    g["opacity"] = 1 / (1 + np.exp(-g["opacity"]))
    g["scale"] = np.exp(g["scale"])
    g["rot"] = g["rot"] / (np.linalg.norm(g["rot"], axis=1, keepdims=True) + 1e-9)
    g["sh1"] = sh1.reshape(-1, 3, 3)
    ok = np.isfinite(g["xyz"]).all(1) & np.isfinite(g["scale"]).all(1) & np.isfinite(g["opacity"])
    return {k: a[ok] for k, a in g.items()}


def read_colmap_images(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """COLMAP images.bin -> {file name: (R, t)}, world to camera."""
    b, out, o = path.read_bytes(), {}, 8
    for _ in range(struct.unpack_from("<Q", b)[0]):
        _, w, x, y, z, *t, _ = struct.unpack_from("<I7dI", b, o)
        o += 64
        end = b.index(b"\0", o)
        name = b[o:end].decode()
        o = end + 9 + 24 * struct.unpack_from("<Q", b, end + 1)[0]
        out[name] = (quat_to_rot(np.array([[w, x, y, z]]))[0], np.array(t))
    return out


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def rot_to_quat(R: np.ndarray) -> np.ndarray:
    K = np.array([[R[0, 0] + R[1, 1] + R[2, 2], R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]],
                  [0, R[0, 0] - R[1, 1] - R[2, 2], R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]],
                  [0, 0, R[1, 1] - R[0, 0] - R[2, 2], R[1, 2] + R[2, 1]], [0, 0, 0, R[2, 2] - R[0, 0] - R[1, 1]]])
    return np.linalg.eigh(K, UPLO="U")[1][:, -1]


def align(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Similarity (s, R, t) with dst ≈ s R src + t, refitted without the worst fifth, and each point's error."""
    use = np.ones(len(src), bool)
    for _ in range(3):
        a, b = src[use] - src[use].mean(0), dst[use] - dst[use].mean(0)
        U, S, Vt = np.linalg.svd(b.T @ a)
        d = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
        R = U @ np.diag(d) @ Vt
        s = float((S * d).sum() / (a ** 2).sum())
        t = dst[use].mean(0) - s * R @ src[use].mean(0)
        err = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        use = err <= np.quantile(err, 0.8)
    return s, R, t, err


def morton(xyz: np.ndarray) -> np.ndarray:
    lo, hi = np.quantile(xyz, [0.01, 0.99], axis=0)
    q = (np.clip((xyz - lo) / np.maximum(hi - lo, 1e-6), 0, 1) * 1023).astype(np.uint64)
    code = np.zeros(len(xyz), np.uint64)
    for bit in range(10):
        for axis in range(3):
            code |= ((q[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return code


def build(out_dir: Path, splat: Path, images: Path, max_splats: int = 1_000_000) -> Path:
    cams = {c["name"]: c for c in json.loads((out_dir / "robot" / "cameras_metric.json").read_text())}
    poses = {n: p for n, p in read_colmap_images(images).items() if n in cams}
    if len(poses) < 10:
        raise SystemExit(f"only {len(poses)} training images are also in this map: is this splat from the same scan?")
    names = sorted(poses)
    C = np.array([-poses[n][0].T @ poses[n][1] for n in names])
    s, R, t, err = align(C, np.array([cams[n]["C"] for n in names]))
    print(f"[splat] {len(names)} shared cameras: scale {s:.3f}, median camera error {np.median(err) * 100:.1f} cm")
    if np.median(err) > 0.25:
        raise SystemExit("[splat] the training cameras don't fit this map: is this splat from the same scan?")

    g = read_splat(splat)
    n = len(g["xyz"])
    area = np.sort(g["scale"], 1)
    area = area[:, 1] * area[:, 2]
    look, weight, cover = np.zeros((n, 3), np.float32), np.zeros(n, np.float32), np.zeros(n, np.float32)
    for name in names[::max(1, len(names) // 60)]:       # who sees each splat, from where, and how big
        Rc, tc = (a.astype(np.float32) for a in poses[name])
        c = cams[name]
        p = g["xyz"] @ Rc.T + tc
        z = np.maximum(p[:, 2], 1e-3)
        seen = (p[:, 2] > 0.1) & (np.abs(p[:, 0] / z) < 0.55 * c["w"] / c["fx"]) & (np.abs(p[:, 1] / z) < 0.55 * c["h"] / c["fy"])
        d = g["xyz"] + (Rc.T @ tc)
        dist = np.linalg.norm(d, axis=1) + 1e-6
        look += (seen / dist ** 2)[:, None] * d
        weight += seen / dist
        cover = np.maximum(cover, seen * g["opacity"] * np.minimum(area / z ** 2, 4e-3))
    look /= np.maximum(weight, 1e-6)[:, None]
    shine = SH1 * (-look[:, 1:2] * g["sh1"][:, :, 0] + look[:, 2:3] * g["sh1"][:, :, 1] - look[:, 0:1] * g["sh1"][:, :, 2])
    rgb = 0.5 + SH0 * g["dc"] + shine

    keep = np.argsort(-cover, kind="stable")[:max_splats]
    keep = keep[cover[keep] > 0]
    xyz = (s * g["xyz"][keep].astype(np.float64) @ R.T + t).astype(np.float32)
    order = np.argsort(morton(xyz), kind="stable")
    keep, xyz = keep[order], xyz[order]
    w0, x0, y0, z0 = rot_to_quat(R)
    w1, x1, y1, z1 = g["rot"][keep].T
    rot = np.stack([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                    w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1], 1)

    out = np.empty(len(keep), [("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
    out["xyz"], out["scale"] = xyz, g["scale"][keep] * s
    out["rgba"] = np.round(np.clip(np.c_[rgb[keep], g["opacity"][keep]], 0, 1) * 255)
    out["rot"] = np.clip(np.round(rot * 128 + 128), 0, 255)
    dst = out_dir / "robot" / "splat.splat"
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(out.tobytes())
    tmp.replace(dst)
    print(f"[splat] {n:,} splats, kept {len(keep):,}: {dst} ({dst.stat().st_size / 1e6:.0f} MB)")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path, help="the map's folder (contains robot/cameras_metric.json)")
    ap.add_argument("--splat", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True, help="COLMAP images.bin the splat was trained with")
    ap.add_argument("--max", type=int, default=1_000_000, help="splats to keep (32 MB per million)")
    a = ap.parse_args()
    build(a.out_dir, a.splat, a.images, a.max)


if __name__ == "__main__":
    main()
