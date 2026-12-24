#!/usr/bin/env python3
"""A made-up room with a splat, served by robot_link, for looking at the app's photo view in the iOS simulator.

    python tests/photo_view_room.py 8770
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from recon.tsdf import write_mesh_ply  # noqa: E402
from robot_link import server  # noqa: E402
from robot_link.reloc_map import build  # noqa: E402
from robot_link.splat import morton, rot_to_quat  # noqa: E402
from synthetic_room import BOXES, ROOM  # noqa: E402
from test_robot_link import SCENE_TO_MAP, make_map_dir  # noqa: E402


def face(o, a, b, step):
    """Points on the rectangle o + [0, 1] a + [0, 1] b, and triangles over them."""
    n, m = (max(2, int(np.linalg.norm(e) / step) + 1) for e in (a, b))
    s, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m), indexing="ij")
    P = o + s.reshape(-1, 1) * a + t.reshape(-1, 1) * b
    k = np.arange(n * m).reshape(n, m)
    T = np.concatenate([np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:]], -1).reshape(-1, 3),
                        np.stack([k[:-1, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 3)])
    return P, T


def surfaces(step):
    for lo, hi in [ROOM[:2]] + [b[:2] for b in BOXES]:
        lo, hi = np.array(lo, float), np.array(hi, float)
        for axis in range(3):
            a, b = np.eye(3)[(axis + 1) % 3] * (hi - lo), np.eye(3)[(axis + 2) % 3] * (hi - lo)
            for o in (lo, lo + np.eye(3)[axis] * (hi - lo)):
                yield (*face(o, a, b, step), axis)


def main():
    root = Path(tempfile.mkdtemp())
    out = make_map_dir(root)
    build(out, verbose=False)
    Vs, Ts, n = [], [], 0
    for P, T, _ in surfaces(0.05):
        Vs.append(P @ SCENE_TO_MAP.T)
        Ts.append(T + n)
        n += len(P)
    V = np.concatenate(Vs)
    write_mesh_ply(out / "robot" / "mesh_metric.ply", V, np.concatenate(Ts), np.full((len(V), 3), 128, np.uint8))
    recs, cloud = [], []
    centre = (np.array(ROOM[0]) + np.array(ROOM[1])) / 2
    for i, (P, _, axis) in enumerate(surfaces(0.02)):
        thin = np.full(3, 0.013)
        thin[axis] = 0.002
        checker = (np.floor(P / 0.25).sum(1) % 2)[:, None]
        col = np.array([[0.80, 0.70, 0.55], [0.55, 0.62, 0.70], [0.70, 0.45, 0.40], [0.45, 0.62, 0.45]])[(i // 6) % 4] * (0.75 + 0.25 * checker)
        r = np.empty(len(P), [("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
        r["xyz"], r["scale"] = P @ SCENE_TO_MAP.T, thin
        r["rgba"] = np.c_[col * 255, np.full(len(P), 250)]
        r["rot"] = np.clip(np.round(rot_to_quat(SCENE_TO_MAP) * 128 + 128), 0, 255)
        recs.append(r)
        cloud.append((r["xyz"][::9], r["rgba"][::9, :3]))
    g = np.concatenate(recs)
    g = g[np.argsort(morton(g["xyz"]))]
    (out / "robot" / "splat.splat").write_bytes(g.tobytes())
    P, C = (np.concatenate(a) for a in zip(*cloud))
    arr = np.empty(len(P), [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr["x"], arr["y"], arr["z"] = P.T
    arr["red"], arr["green"], arr["blue"] = C.T
    (out / "robot" / "map_metric.ply").write_bytes(
        (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
         "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode() + arr.tobytes())
    link = server.RobotLink(root, "Pioneer", server.Camera(), None, root / "captures")
    # between the sofa and the low table: from behind, the table has to hide its shins
    link.last["robot"] = dict(ok=True, reason="test", x=-0.5, y=0.95, z=1.2, yaw_deg=90.0, inliers=99, matches=120)
    link._begin("basement")                          # a scan on its way, for the Mac app's window
    link._step("train", 0.42, "making the photo view")
    link.window = {"state": "open", "map": "basement", "go": {"state": "walking", "name": "the treadmill"}}      # and its Go to box
    print(f"{len(g):,} splats; room {ROOM}; boxes {[b[:2] for b in BOXES]}", flush=True)
    if len(sys.argv) > 1:
        server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), server.make_handler(link)).serve_forever()


if __name__ == "__main__":
    main()
