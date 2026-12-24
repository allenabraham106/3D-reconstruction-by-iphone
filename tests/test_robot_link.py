#!/usr/bin/env python3
"""Tests for robot_link: build a relocalization map from a synthetic room, localize new views.

The room (tests/synthetic_room.py) is rendered with known camera poses, written in exactly the
layout run.py leaves behind (frames/ + robot/cameras_metric.json + robot/occupancy.*). New
viewpoints that were never keyframes are then localized and compared with the truth.

    python tests/test_robot_link.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from synthetic_room import look_at, render  # noqa: E402
from robot_link import server  # noqa: E402
from robot_link.localize import Localizer  # noqa: E402
from robot_link.reloc_map import build  # noqa: E402

W, H, F = 640, 480, 485.0
SCENE_TO_MAP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # scene y-up -> map z-up


def gl_to_map(c2w_gl):
    """Scene camera (OpenGL c2w, y-up) -> (R, t, C) cam_from_world in the z-up map frame, OpenCV axes."""
    c2w = c2w_gl @ np.diag([1, -1, -1, 1])
    Rw = SCENE_TO_MAP @ c2w[:3, :3]
    C = SCENE_TO_MAP @ c2w[:3, 3]
    R = Rw.T
    return R, -R @ C, C


def bgr(rgb):
    return cv2.cvtColor((np.clip(rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def make_map_dir(root: Path, n=28) -> Path:
    out = root / "living-room"
    (out / "frames").mkdir(parents=True)
    (out / "robot").mkdir()
    cams = []
    for i in range(n):
        a = 2 * np.pi * i / n
        eye = np.array([0.15 + 0.9 * np.cos(a), 1.35, 0.1 + 0.8 * np.sin(a)])
        look = a + np.pi * 0.55
        c2w = look_at(eye, eye + np.array([np.cos(look), [-0.35, 0.05, 0.4][i % 3], np.sin(look)]))
        rgb, *_ = render(c2w, W, H, F, F, W / 2, H / 2)
        name = f"frame_{i:05d}.jpg"
        cv2.imwrite(str(out / "frames" / name), bgr(rgb), [cv2.IMWRITE_JPEG_QUALITY, 92])
        R, t, C = gl_to_map(c2w)
        cams.append(dict(name=name, R=R.tolist(), t=t.tolist(), C=C.tolist(), fx=F, fy=F, w=W, h=H))
    (out / "robot" / "cameras_metric.json").write_text(json.dumps(cams))
    # a small nav2 grid covering the room, 5 cm cells, origin at the room's corner
    grid = np.full((84, 94), 254, np.uint8)
    grid[[0, -1], :] = 0
    grid[:, [0, -1]] = 0
    cv2.imwrite(str(out / "robot" / "occupancy.pgm"), grid)
    (out / "robot" / "occupancy.yaml").write_text(
        "image: occupancy.pgm\nmode: trinary\nresolution: 0.05\norigin: [-2.35, -2.10, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n")
    return out


# Viewpoints that are NOT keyframes: different spots, heights, headings, and a different camera.
QUERIES = [([0.4, 1.1, 0.6], [-1.5, 0.7, -1.6]),
           ([-0.5, 1.6, -0.2], [1.8, 0.9, -0.8]),
           ([0.9, 1.0, 0.9], [-2.0, 1.2, 1.5])]
QW, QH, QF = 800, 600, 640.0
QK = np.array([[QF, 0, QW / 2], [0, QF, QH / 2], [0, 0, 1.0]])


def query(i):
    c2w = look_at(*QUERIES[i])
    rgb, *_ = render(c2w, QW, QH, QF, QF, QW / 2, QH / 2)
    R, t, C = gl_to_map(c2w)
    fwd = R.T @ np.array([0, 0, 1.0])
    return bgr(rgb), C, math.degrees(math.atan2(fwd[1], fwd[0]))


class RobotLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.out = make_map_dir(cls.root)
        cls.info = build(cls.out, verbose=False)
        cls.loc = Localizer(cls.out)
        cls.queries = [query(i) for i in range(len(QUERIES))]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_map_has_landmarks_in_the_room(self):
        self.assertGreater(self.info["landmarks"], 1500)
        P = np.load(self.out / "robot" / "reloc_map.npz")["points"]
        inside = (np.abs(P[:, 0]) < 2.4) & (np.abs(P[:, 1]) < 2.2) & (P[:, 2] > -0.1) & (P[:, 2] < 2.7)
        self.assertGreater(inside.mean(), 0.97)

    def test_localizes_new_viewpoints_to_centimetres(self):
        for i, (img, C, yaw) in enumerate(self.queries):
            p = self.loc.localize(img, QK)
            self.assertTrue(p.ok, f"query {i}: {p.reason}")
            err = np.linalg.norm(np.array([p.x, p.y, p.z]) - C)
            self.assertLess(err, 0.05, f"query {i}: {err * 100:.1f} cm off")
            dyaw = (p.yaw_deg - yaw + 180) % 360 - 180
            self.assertLess(abs(dyaw), 2.0, f"query {i}: heading {dyaw:.1f} deg off")
            self.assertGreaterEqual(p.inliers, 25)
            # grid pixel lines up with the nav2 origin/resolution
            col = (p.x + 2.35) / 0.05
            self.assertAlmostEqual(p.grid_px[0], col, delta=0.2)

    def test_memory_localizer_with_and_without_prior(self):
        """robot_link/memory.py: learned features, 3D points by ray casting into the map's mesh,
        references picked by appearance (first fix) or by a pose prior (later fixes)."""
        try:
            import kornia  # noqa: F401
            import open3d  # noqa: F401
            import torch  # noqa: F401
        except ImportError as e:
            self.skipTest(f"needs torch, kornia and open3d ({e})")
        sys.path.insert(0, str(HERE.parent / "recon"))
        from synthetic_room import BOXES, ROOM
        from tsdf import write_mesh_ply
        from robot_link.memory import MemoryLocalizer, build

        def box(lo, hi, inward=False):  # 12 triangles of an axis-aligned box, scene frame
            lo, hi = np.array(lo, float), np.array(hi, float)
            V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
            return V, (F[:, ::-1] if inward else F)
        Vs, Fs, n = [], [], 0
        for lo, hi, inward in [(ROOM[0], ROOM[1], True)] + [(b[0], b[1], False) for b in BOXES]:
            V, F = box(lo, hi, inward)
            Vs.append(V @ SCENE_TO_MAP.T)
            Fs.append(F + n)
            n += len(V)
        V = np.concatenate(Vs).astype(np.float32)
        write_mesh_ply(self.out / "robot" / "mesh_metric.ply", V, np.concatenate(Fs),
                       np.full((len(V), 3), 128, np.uint8))
        build(self.out, verbose=False)
        mem = MemoryLocalizer(self.out)
        modes = []
        for i, (img, C, yaw) in enumerate(self.queries):
            first = mem.localize(img, QK)                       # no prior: appearance search
            self.assertTrue(first.ok, f"query {i}, no prior: {first.reason}")
            self.assertLess(np.linalg.norm(np.array([first.x, first.y, first.z]) - C), 0.05)
            prior = {"x": C[0] + 0.3, "y": C[1] - 0.2, "z": C[2], "yaw_deg": yaw + 10, "pitch_deg": 0.0}
            p = mem.localize(img, QK, prior=prior)              # with a rough prior
            self.assertTrue(p.ok, f"query {i}, with prior: {p.reason}")
            modes.append(p.reason)
            # this room reuses one procedural texture on several surfaces: for query 0 the prior
            # steers the search to a look-alike copy and the gate must catch the wrong fix
            err = np.linalg.norm(np.array([p.x, p.y, p.z]) - C)
            self.assertLess(err, 0.05, f"query {i}: {err * 100:.1f} cm off")
            dyaw = (p.yaw_deg - yaw + 180) % 360 - 180
            self.assertLess(abs(dyaw), 2.0, f"query {i}: heading {dyaw:.1f} deg off")
        self.assertTrue(any(m.startswith("ok (pose prior)") for m in modes), modes)
        self.assertTrue(any("rejected" in m for m in modes), modes)
        noise = (np.random.default_rng(0).random((QH, QW, 3)) * 255).astype(np.uint8)
        self.assertFalse(mem.localize(noise, QK).ok)

    def test_rejects_images_from_somewhere_else(self):
        rng = np.random.default_rng(0)
        noise = (rng.random((QH, QW, 3)) * 255).astype(np.uint8)
        blank = np.full((QH, QW, 3), 128, np.uint8)
        for img in (noise, blank):
            p = self.loc.localize(img, QK)
            self.assertFalse(p.ok)
            self.assertTrue(p.reason)

    def test_topdown_map_matches_grid_extent(self):
        # a flat floor + one box, written the way robot_map.py writes map_metric.ply
        rng = np.random.default_rng(1)
        floor = np.c_[rng.uniform(-2.3, 2.3, 40000), rng.uniform(-2.0, 2.0, 40000), np.zeros(40000)]
        box = np.c_[rng.uniform(0.0, 0.5, 4000), rng.uniform(0.0, 0.5, 4000), np.full(4000, 0.45)]
        P = np.vstack([floor, box]).astype("<f4")
        C = np.vstack([np.full((40000, 3), 200), np.full((4000, 3), 60)]).astype("u1")
        arr = np.empty(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        arr["x"], arr["y"], arr["z"] = P.T
        arr["red"], arr["green"], arr["blue"] = C.T
        ply = self.out / "robot" / "map_metric.ply"
        hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\n"
               "property float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        ply.write_bytes(hdr.encode() + arr.tobytes())
        try:
            link = server.RobotLink(self.root, "Pioneer", server.Camera(), None, self.root / "captures")
            cloud = link.cloud_ply()
            self.assertTrue(cloud.startswith(b"ply\n"))
            Pc, _ = server._read_ply_xyzrgb(self.out / "robot" / "cloud_app.ply")
            self.assertEqual(len(Pc), len(P))           # under the cap, nothing dropped
            self.assertLess(Pc[:, 2].max(), 1.4)
            path = link.scan_path()["points"]
            self.assertEqual(len(path), 28)
            img = cv2.imdecode(np.frombuffer(link.topdown_png(), np.uint8), cv2.IMREAD_GRAYSCALE)
            g = link.localizer.grid
            self.assertEqual(img.shape, (round(g["height"] * 5), round(g["width"] * 5)))  # 1 cm pixels
            # the box (x 0..0.5, y 0..0.5) is darker than the floor, at the right place
            col = lambda x: int((x - g["origin"][0]) / 0.01)
            row = lambda y: img.shape[0] - 1 - int((y - g["origin"][1]) / 0.01)
            self.assertLess(img[row(0.25), col(0.25)] + 40, img[row(-1.0), col(-1.0)])
        finally:
            ply.unlink()
            (self.out / "robot" / "topdown.png").unlink(missing_ok=True)
            (self.out / "robot" / "cloud_app.ply").unlink(missing_ok=True)

    def test_bring_your_own_humanoid(self):
        """Another team's URDF (REP-103 names, faces +x, box meshes) converts, is served, and walks."""
        import trimesh
        sys.path.insert(0, str(HERE.parent / "tools"))
        from urdf_to_app_model import convert
        d = self.root / "acme_bot"
        (d / "meshes").mkdir(parents=True)
        trimesh.creation.box((0.3, 0.2, 0.5)).export(d / "meshes" / "torso.stl")
        trimesh.creation.box((0.08, 0.08, 0.4)).export(d / "meshes" / "leg.stl")
        def link(n, mesh, z=0.0):
            return (f'<link name="{n}"><visual><origin xyz="0 0 {z}"/><geometry><mesh filename="meshes/{mesh}.stl"/>'
                    f'</geometry><material name="m"><color rgba="0.8 0.2 0.2 1"/></material></visual></link>')
        def joint(n, parent, child, xyz, lo, hi):
            return (f'<joint name="{n}" type="revolute"><parent link="{parent}"/><child link="{child}"/>'
                    f'<origin xyz="{xyz}"/><axis xyz="0 1 0"/><limit lower="{lo}" upper="{hi}" effort="1" velocity="1"/></joint>')
        parts = [link("base_link", "torso", 1.05)]
        for side, y in (("left", 0.1), ("right", -0.1)):
            parts += [link(f"{side}_thigh", "leg", -0.2), link(f"{side}_shin", "leg", -0.2), link(f"{side}_foot", "leg", -0.02),
                      joint(f"{side}_hip_pitch_joint", "base_link", f"{side}_thigh", f"0 {y} 0.8", -1.5, 0.5),
                      joint(f"{side}_knee_joint", f"{side}_thigh", f"{side}_shin", "0 0 -0.4", 0.0, 2.3),
                      joint(f"{side}_ankle_pitch_joint", f"{side}_shin", f"{side}_foot", "0 0 -0.4", -0.6, 0.6)]
        urdf = d / "acme_bot.urdf"
        urdf.write_text('<robot name="acme_bot">' + "".join(parts) + "</robot>")

        info = convert(urdf, d / "acme.robot", verbose=False)
        self.assertEqual(info["name"], "acme_bot")
        self.assertEqual(info["gait"]["hip_pitch"], {"left": "left_hip_pitch_joint", "right": "right_hip_pitch_joint"})
        self.assertEqual(info["gait"]["knee"]["right"], "right_knee_joint")
        self.assertEqual(info["gait"]["ankle_pitch"]["left"], "left_ankle_pitch_joint")

        cached = server.prepare_robot_model(urdf, self.root / "_robots", name="Acme Walker")
        self.assertEqual(server.prepare_robot_model(urdf, self.root / "_robots", name="Acme Walker"), cached)  # cached
        link_ = server.RobotLink(self.root, "Acme Walker", server.Camera(), None, self.root / "captures", cached)
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(link_))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{httpd.server_port}"
            st = json.loads(urllib.request.urlopen(base + "/status").read())
            self.assertEqual(st["robot"]["name"], "Acme Walker")
            self.assertEqual(st["robot"]["joints"], 6)
            model = urllib.request.urlopen(base + "/robot/model").read()
            self.assertEqual(model, cached.read_bytes())
            self.assertEqual(model[:4], b"PRBT")
        finally:
            httpd.shutdown()
            httpd.server_close()
        # without a model the server says so, and the app falls back to its Pioneer
        bare = server.RobotLink(self.root, "Pioneer", server.Camera(), None, self.root / "captures")
        self.assertIsNone(bare.status()["robot"])

    def test_choosing_a_humanoid(self):
        """Pioneer Studio's robot panel: add a URDF, turn it, go back to Pioneer; the choice survives a restart."""
        import urllib.parse
        import zipfile
        from robot_link.robots import read_manifest
        root = Path(tempfile.mkdtemp())

        def part(n, shape, z=0.0):
            return (f'<link name="{n}"><visual><origin xyz="0 0 {z}"/><geometry>{shape}</geometry><material name="paint"/></visual></link>')

        def joint(n, a, b, xyz, lo, hi):
            return (f'<joint name="{n}" type="revolute"><parent link="{a}"/><child link="{b}"/><origin xyz="{xyz}"/><axis xyz="1 0 0"/>'
                    f'<limit lower="{lo}" upper="{hi}" effort="1" velocity="1"/></joint>')
        # no mesh files, a colour used by name, and facing -y: its left leg is at +x
        text = '<robot name="Box Bot"><material name="paint"><color rgba="0.1 0.6 0.3 1"/></material>' + part("base", '<box size="0.4 0.2 0.5"/>', 1.1)
        for side, x in (("left", 0.1), ("right", -0.1)):
            text += part(f"{side}_thigh", '<cylinder radius="0.05" length="0.4"/>', -0.2) + part(f"{side}_shin", '<sphere radius="0.06"/>', -0.34)
            text += joint(f"{side}_hip_pitch", "base", f"{side}_thigh", f"{x} 0 0.8", -1.5, 0.5) + joint(f"{side}_knee", f"{side}_thigh", f"{side}_shin", "0 0 -0.4", 0, 2)
        with zipfile.ZipFile(root / "box.zip", "w") as z:
            z.writestr("box_bot/robot.urdf", text + "</robot>")
        (root / "arm.urdf.xacro").write_text("<robot/>")
        (root / "lost.urdf").write_text('<robot name="lost"><link name="a"><visual><geometry><mesh filename="package://x/gone.stl"/></geometry></visual></link></robot>')
        (root / "page.urdf").write_text("<html></html>")
        link = server.RobotLink(root / "maps", "Pioneer", server.Camera(), None, root / "captures")
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(link))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_port}"

        def post(what, headers={"X-Pioneer-Studio": "1"}, **q):
            try:
                r = urllib.request.urlopen(urllib.request.Request(f"{base}/robots/{what}?{urllib.parse.urlencode(q)}", method="POST", headers=headers))
                return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        get = lambda p: urllib.request.urlopen(f"{base}/{p}").read()
        try:
            self.assertEqual(post("add", {}, path=root / "box.zip")[0], 403)      # a web page can't do this
            code, r = post("add", path=root / "box.zip")
            self.assertEqual((code, r["id"]), (200, "Box_Bot"), r)
            s = json.loads(get("scans"))
            self.assertEqual([(b["id"], b["builtin"]) for b in s["robots"]], [("pioneer", True), ("Box_Bot", False)])
            self.assertEqual((s["robot"], s["robots"][1]["name"], s["robots"][1]["joints"], s["robots"][1]["walks"]), ("Box_Bot", "Box Bot", 4, True))
            self.assertAlmostEqual(s["robots"][1]["height"], 1.35, delta=0.02)
            st = json.loads(get("status"))
            self.assertEqual((st["name"], st["robot"]["name"]), ("Box Bot", "Box Bot"))          # what the phone sees
            self.assertEqual(get("robot/model"), get("robots/model?id=Box_Bot"))
            self.assertEqual(get("robots/model?id=pioneer")[:4], b"PRBT")
            m, _ = read_manifest(root / "maps" / "_robots" / "Box_Bot.robot")
            self.assertEqual(m["forward"], [0, -1])
            self.assertEqual(m["links"][0]["parts"][0]["color"], [0.1, 0.6, 0.3, 1.0])
            self.assertEqual(post("turn", id="Box_Bot")[0], 200)
            self.assertEqual(read_manifest(root / "maps" / "_robots" / "Box_Bot.robot")[0]["forward"], [-1, 0])
            self.assertNotEqual(json.loads(get("status"))["robot"]["id"], st["robot"]["id"])       # so the phone fetches it again
            for path, why in ((root / "lost.urdf", "gone.stl"), (root / "page.urdf", "isn't a URDF"), (root / "box.txt", "isn't there")):
                code, r = post("add", path=path)
                self.assertEqual(code, 400)
                self.assertIn(why, r["reason"])
            for bad in ("../active", "nobody"):
                self.assertEqual(post("use", id=bad)[0], 400)
            self.assertEqual(server.RobotLink(root / "maps", "Pioneer", server.Camera(), None, root / "c").robots.active(), "Box_Bot")
            post("use", id="pioneer")
            self.assertIsNone(json.loads(get("status"))["robot"])
            self.assertEqual(post("remove", id="pioneer")[0], 400)
            self.assertEqual(post("remove", id="Box_Bot")[0], 200)
            self.assertEqual(len(json.loads(get("scans"))["robots"]), 1)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_live_camera_stream(self):
        img, _, _ = self.queries[0]
        path = self.root / "live_cam.jpg"
        cv2.imwrite(str(path), img)
        link = server.RobotLink(self.root, "Pioneer", server.FileCamera(str(path), QK), None, self.root / "captures")
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(link))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_port}"
        try:
            snap = urllib.request.urlopen(base + "/camera/snapshot.jpg").read()
            self.assertEqual(snap[:2], b"\xff\xd8")
            self.assertEqual(cv2.imdecode(np.frombuffer(snap, np.uint8), cv2.IMREAD_COLOR).shape[1], 800)  # <= 960 kept

            resp = urllib.request.urlopen(base + "/camera/stream", timeout=10)
            self.assertIn("multipart/x-mixed-replace", resp.headers["Content-Type"])
            buf, frames, t0 = b"", 0, time.time()
            while frames < 3 and time.time() - t0 < 8:
                buf += resp.read1(65536)
                while (i := buf.find(b"\xff\xd8")) >= 0 and (j := buf.find(b"\xff\xd9", i)) >= 0:
                    frame = cv2.imdecode(np.frombuffer(buf[i:j + 2], np.uint8), cv2.IMREAD_COLOR)
                    self.assertIsNotNone(frame)
                    frames += 1
                    buf = buf[j + 2:]
            self.assertGreaterEqual(frames, 3)
            self.assertEqual(json.loads(urllib.request.urlopen(base + "/status").read())["live"]["viewers"], 1)
            resp.close()
            t0 = time.time()
            while link.frames.viewers and time.time() - t0 < 5:   # the grab thread stops when nobody watches
                time.sleep(0.1)
            self.assertEqual(link.frames.viewers, 0)
        finally:
            httpd.shutdown()
            httpd.server_close()
        # no camera configured: a clear 503, and the app knows not to offer the feed
        bare = server.RobotLink(self.root, "Pioneer", server.Camera(), None, self.root / "captures")
        self.assertFalse(bare.status()["live"]["available"])

    def test_base_pose_from_camera_mount(self):
        # A camera 1.45 m up, looking straight along the robot's +x, puts the base at z=0 with the same heading.
        T = server.base_from_camera_matrix("0.08 0 1.45 0 0 0")
        R_cam = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)  # cam_from_world for "looking along +X"
        world_from_cam = np.eye(4)
        world_from_cam[:3, :3] = R_cam.T
        world_from_cam[:3, 3] = [1.0, 2.0, 1.45]
        world_from_base = world_from_cam @ np.linalg.inv(T)
        np.testing.assert_allclose(world_from_base[:3, 3], [0.92, 2.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(world_from_base[:3, 0], [1, 0, 0], atol=1e-9)  # base x points along +X
        np.testing.assert_allclose(world_from_base[:3, 2], [0, 0, 1], atol=1e-9)  # base z is up

    def test_photo_view_splat(self):
        """A splat trained in a turned, shifted, wrongly scaled frame lands in the map, colours and all."""
        import struct
        from robot_link import splat
        cams = json.loads((self.out / "robot" / "cameras_metric.json").read_text())
        rng = np.random.default_rng(0)
        q = np.array([0.8, 0.2, -0.5, 0.27]); q /= np.linalg.norm(q)
        A, s, t = splat.quat_to_rot(q[None])[0], 0.7, np.array([1.0, -2.0, 0.5])   # map -> splat frame
        blob = struct.pack("<Q", len(cams))
        for i, c in enumerate(cams):
            Rm, C = np.array(c["R"]), np.array(c["C"])
            Rs = Rm @ A.T
            ts = -Rs @ (s * A @ C + t)
            blob += struct.pack("<I7dI", i, *splat.rot_to_quat(Rs), *ts, 1) + c["name"].encode() + b"\0"
            blob += struct.pack("<Q", 2) + bytes(48)                                 # two 2D points to skip
        images = self.root / "images.bin"
        images.write_bytes(blob)
        R0, C0 = np.array(cams[0]["R"]), np.array(cams[0]["C"])
        X = C0 + (rng.uniform([-.3, -.3, 1], [.3, .3, 2], (500, 3))) @ R0            # in front of camera 0
        qm = rng.normal(size=(500, 4)); qm /= np.linalg.norm(qm, axis=1, keepdims=True)
        size = rng.uniform(0.01, 0.05, (500, 3))
        rot = np.array([splat.rot_to_quat(A @ m) for m in splat.quat_to_rot(qm)])
        rgb = rng.uniform(0.1, 0.9, (500, 3))
        cols = {**{k: (s * X @ A.T + t)[:, i] for i, k in enumerate("xyz")},
                **{f"f_dc_{i}": (rgb[:, i] - 0.5) / splat.SH0 for i in range(3)}, "opacity": np.full(500, 2.0),
                **{f"scale_{i}": np.log(size[:, i] * s) for i in range(3)}, **{f"rot_{i}": rot[:, i] for i in range(4)}}
        ply = self.root / "export.ply"
        ply.write_bytes(("ply\nformat binary_little_endian 1.0\nelement vertex 500\n" + "".join(
            f"property float {k}\n" for k in cols) + "end_header\n").encode() + np.stack(list(cols.values()), 1).astype("<f4").tobytes())
        try:
            dst = splat.build(self.out, ply, images, max_splats=400)
            g = np.frombuffer(dst.read_bytes(), [("xyz", "<f4", 3), ("scale", "<f4", 3), ("rgba", "u1", 4), ("rot", "u1", 4)])
            self.assertEqual(len(g), 400)
            d = np.linalg.norm(g["xyz"][:, None] - X[None], axis=2)
            j = d.argmin(1)
            self.assertLess(d.min(1).max(), 1e-3)
            self.assertLess(np.abs(g["scale"] - size[j]).max(), 1e-3)
            self.assertLess(np.abs(g["rgba"][:, :3] / 255 - rgb[j]).max(), 0.005)
            qg = g["rot"].astype(float) - 128
            qg /= np.linalg.norm(qg, axis=1, keepdims=True)
            self.assertGreater(np.abs((qg * qm[j]).sum(1)).min(), 0.999)

            link = server.RobotLink(self.root, "Pioneer", server.Camera(), None, self.root / "captures")
            info = link.status()["splat"]
            self.assertEqual(info["bytes"], 400 * 32)
            look = np.array(link.scan_path()["looks"][0])
            self.assertAlmostEqual(float(np.linalg.norm(look)), 1, places=3)
            self.assertGreater(((X - C0) @ look).min(), 0.9)                         # looks at the points
            # the scan's surfaces for hiding the robot: a 1 m wall stays, the floor doesn't
            from recon.tsdf import write_mesh_ply
            u, v = np.meshgrid(np.linspace(0, 1, 51), np.linspace(0, 1, 51))
            grid = np.stack([u.ravel(), v.ravel()], 1)
            k = np.arange(51 * 51).reshape(51, 51)
            quad = np.concatenate([np.stack([k[:-1, :-1], k[:-1, 1:], k[1:, 1:]], -1).reshape(-1, 3),
                                   np.stack([k[:-1, :-1], k[1:, 1:], k[1:, :-1]], -1).reshape(-1, 3)])
            wall, floor = np.c_[np.full(len(grid), 2.0), grid], np.c_[grid, np.zeros(len(grid))]
            mesh = self.out / "robot" / "mesh_metric.ply"
            old = mesh.read_bytes() if mesh.exists() else None
            write_mesh_ply(mesh, np.r_[wall, floor], np.r_[quad, quad + len(grid)], np.zeros((2 * len(grid), 3), np.uint8))
            try:
                b = link.occluder()
                nv, nt = np.frombuffer(b, "<u4", 2)
                self.assertEqual(len(b), 8 + 12 * nv + 12 * nt)
                V = np.frombuffer(b, "<f4", 3 * nv, 8).reshape(-1, 3)
                T = np.frombuffer(b, "<u4", 3 * nt, 8 + 12 * nv).reshape(-1, 3)
                self.assertLess(T.max(), nv)
                self.assertLess(np.abs(V[:, 0] - 2).max(), 1e-5)
                area = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum() / 2
                self.assertGreater(area, 0.85)
                self.assertLess(nt, len(quad) / 2)
            finally:
                mesh.unlink()
                (self.out / "robot" / "occluder_app.bin").unlink(missing_ok=True)
                if old is not None:
                    mesh.write_bytes(old)

            httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(link))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{httpd.server_port}/map/splat"
                with urllib.request.urlopen(url) as r:
                    self.assertEqual(r.read(), dst.read_bytes())
                dst.unlink()
                self.assertIsNone(link.status()["splat"])
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(url)
                self.assertEqual(ctx.exception.code, 404)
            finally:
                httpd.shutdown()
                httpd.server_close()
        finally:
            (self.out / "robot" / "splat.splat").unlink(missing_ok=True)

    def test_scan_to_photo_view(self):
        """A zipped scan goes in, a map with a photo view comes out: run.py and Brush are stand-ins here."""
        import os
        import shutil
        import stat
        import zipfile
        from unittest import mock
        root = Path(tempfile.mkdtemp())
        # stand-in for run.py: the ready-made room, plus the files the photo step reads
        (root / "run.py").write_text(f"""
import json, shutil, sys
from pathlib import Path
import numpy as np
print("[arkit] 28 frames"); print("[mvs] stereo 14/28 coverage=0.9 1s")
out = Path(sys.argv[sys.argv.index("--out") + 1]) / Path(sys.argv[1]).name
shutil.copytree({str(self.out)!r}, out)
(out / "robot" / "reloc_map.npz").unlink(missing_ok=True); (out / "robot" / "splat.splat").unlink(missing_ok=True)
(out / "dense").mkdir()
shutil.copy(out / "robot" / "cameras_metric.json", out / "dense" / "cameras.json")
sys.path.insert(0, {str(HERE.parent / "recon")!r})
from tsdf import write_mesh_ply
rng = np.random.default_rng(0)
write_mesh_ply(out / "dense" / "dense.ply", rng.uniform(-2, 2, (3000, 3)), np.zeros((0, 3), int), rng.integers(0, 255, (3000, 3)))
if (Path(sys.argv[1]) / "bad").exists(): raise ValueError("no photos in this scan")
""")
        brush = root / "brush_app"                     # draws a bar only on a terminal, like the real one
        brush.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path
import numpy as np
a = sys.argv; data = Path(a[1]); out = Path(a[a.index("--export-path") + 1]) / a[a.index("--export-name") + 1]
assert sys.stderr.isatty() and (data / "sparse/0/cameras.bin").exists() and len(list((data / "images").glob("*.jpg"))) == 28
if (data.parent / "robot" / "break").exists(): sys.exit("out of memory")
for i in (0, 15000, 30000): print(f"\\r\\x1b[2K[1s] ##   {{i}}/30000   Steps", end="", file=sys.stderr, flush=True)
names = ["x","y","z","opacity","scale_0","scale_1","scale_2","rot_0","rot_1","rot_2","rot_3","f_dc_0","f_dc_1","f_dc_2"]
v = np.zeros((500, 14), "<f4"); v[:, :3] = np.random.default_rng(1).uniform(-1.5, 1.5, (500, 3)); v[:, 2] += 1; v[:, 3] = 3; v[:, 4:7] = -4; v[:, 7] = 1
out.write_bytes(("ply\\nformat binary_little_endian 1.0\\nelement vertex 500\\n" + "".join(f"property float {{n}}\\n" for n in names) + "end_header\\n").encode() + v.tobytes())
""")
        brush.chmod(brush.stat().st_mode | stat.S_IXUSR)
        zp = root / "scan.zip"
        with zipfile.ZipFile(zp, "w") as z:
            z.writestr("frames.jsonl", "")
        link = server.RobotLink(root / "maps", "Pioneer", server.Camera(), None, root / "captures")
        seen = []
        step = link._step
        link._step = lambda s, d=0.0, state=None: (step(s, d, state), seen.append((s, d)))

        def wait():
            t = time.time()
            while link.job["state"] not in ("done", "failed"):
                self.assertLess(time.time() - t, 90, link.job)
                time.sleep(0.1)
        env = mock.patch.dict(os.environ, BRUSH=str(brush))
        no_memory = mock.patch.dict(sys.modules, {"robot_link.memory": None})     # slow, and tested on its own
        with mock.patch.object(server, "ROOT", root), env, no_memory:
            link.ingest_upload("den", zp)
            wait()
            self.assertEqual((link.job["state"], link.job.get("error")), ("done", None))
            self.assertEqual([s["state"] for s in link.job["steps"]], ["done"] * 6)
            self.assertTrue(any(s == "map" and abs(d - 0.675) < 0.01 for s, d in seen), seen)
            self.assertIn(("train", 0.5), seen)
            self.assertEqual(link.splat_info()["bytes"] % 32, 0)
            self.assertGreater(link.splat_info()["bytes"], 32 * 100)
            self.assertEqual([(s["name"], s["photo"], s["can_make_photo"]) for s in link.scans()], [("den", True, True)])
            # a scan that can't be reconstructed says why
            with zipfile.ZipFile(root / "bad.zip", "w") as z:
                z.writestr("bad", "")
            link.job = {"state": "idle"}
            link.ingest_upload("hall", root / "bad.zip")
            wait()
            self.assertEqual(link.job["state"], "failed")
            self.assertIn("no photos in this scan", link.job["error"])
            shutil.rmtree(root / "maps" / "hall")
            # training breaks: the map stays usable, the reason is reported, and it can be tried again
            den = root / "maps" / "den"
            shutil.rmtree(den / "splat")
            (den / "robot" / "splat.splat").unlink()
            (den / "robot" / "break").touch()
            link.job = {"state": "idle"}
            link.add_photo_view("den")
            wait()
            self.assertIn("out of memory", link.job["error"])
            self.assertEqual((link.job["state"], link.job["map"]), ("done", "den"))
            self.assertEqual([s["state"] for s in link.job["steps"]], ["skipped"] * 3 + ["done", "failed", "waiting"])
            (den / "robot" / "break").unlink()
            link.job = {"state": "idle"}
            link.add_photo_view("den")
            wait()
            self.assertIsNone(link.job.get("error"))
            self.assertIsNotNone(link.splat_info())
        shutil.rmtree(root)

    def test_physics_room(self):
        """The Physics button: makes the MuJoCo room once, opens it, and says why when something fails."""
        import shutil
        import urllib.error
        import urllib.parse
        import urllib.request
        from unittest import mock
        from http.server import ThreadingHTTPServer
        from robot_link import physics
        root = Path(tempfile.mkdtemp())
        shutil.copytree(self.out, root / "maps" / "den")
        den = root / "maps" / "den"
        sim = root / "sim"; sim.mkdir()
        (sim / "segment_objects.py").write_text("""
import sys
from pathlib import Path
d = Path(sys.argv[1])
if (d / "dark").exists(): raise ValueError("the photos are too dark")
for i in (0, 50): print(f"  detecting {i}/100")
(d / "objects").mkdir(); (d / "objects" / "objects.json").write_text("[]")
""")
        (sim / "build_snapped_scene.py").write_text("""
import sys
from pathlib import Path
print("room.obj: 3 faces"); print("[x] [CoACD] [info] noise")
o = Path(sys.argv[2]); o.mkdir(parents=True); (o / "scene.xml").touch(); (o / "footprint.npz").touch()
""")
        (sim / "play.py").write_text('import sys, time; print("ready", flush=True); time.sleep(1); sys.exit("no screen")')
        (sim / "find_place.py").write_text('''
import json, sys
print("looking 0.50", flush=True)
for line in sys.stdin:
    if "crash" in line: sys.exit("out of memory")
    print("some library talking")
    print(json.dumps({"found": "giraffe" not in line, "phrase": line.strip(), "at": [1, 2, 0.5]}), flush=True)
''')
        link = server.RobotLink(root / "maps", "Pioneer", server.Camera(), None, root / "captures")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(link))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()

        def press(name="den"):
            url = f"http://127.0.0.1:{httpd.server_address[1]}/physics?map={name}"
            return json.loads(urllib.request.urlopen(urllib.request.Request(url, method="POST", headers={"X-Pioneer-Studio": "1"})).read())

        def until(test):
            t = time.time()
            while not test():
                self.assertLess(time.time() - t, 30, (link.job, link.window))
                time.sleep(0.05)
        try:
            with mock.patch.object(physics, "SIM", sim), mock.patch.object(physics, "CACHE", root), \
                    mock.patch.object(physics, "missing", lambda: []), \
                    mock.patch.object(physics, "viewer_command", lambda d, robot: [sys.executable, str(sim / "play.py"), str(d)]):
                (den / "dark").touch()
                self.assertTrue(press()["ok"])
                until(lambda: link.job.get("error"))
                self.assertIn("too dark", link.job["error"])
                self.assertEqual([s["state"] for s in link.job["steps"]], ["skipped", "failed", "waiting"])
                (den / "dark").unlink()
                until(lambda: not link.work.locked())
                press()
                until(lambda: link.window["state"] == "open")
                self.assertEqual([s["state"] for s in link.job["steps"]], ["skipped", "done", "done"])
                self.assertGreaterEqual(link.job["finished"], link.job["started"])
                self.assertTrue(link.scans()[0]["physics"])
                until(lambda: link.window["state"] == "closed")
                self.assertIn("no screen", link.window["error"])
                started = link.job["started"]
                press()                                        # the room is there now: straight to the window
                until(lambda: link.window["state"] == "open")
                self.assertEqual(link.job["started"], started)
                until(lambda: link.window["state"] == "closed")
                with self.assertRaises(urllib.error.HTTPError):
                    press("attic")

                def go(to, **headers):
                    url = f"http://127.0.0.1:{httpd.server_address[1]}/goto?to={urllib.parse.quote(to)}"
                    try:
                        return urllib.request.urlopen(urllib.request.Request(url, method="POST", headers=headers)).status
                    except urllib.error.HTTPError as e:
                        return e.code
                studio = {"X-Pioneer-Studio": "1"}
                self.assertEqual(go("the sink"), 403)
                self.assertEqual(go("the sink", **studio), 409, "no room open")
                (sim / "play.py").write_text('''
import json, sys
print("ready", flush=True)
for line in sys.stdin:
    o = json.loads(line)
    if o["name"] == "the door": break
    print("go " + json.dumps({"state": "there", "name": o["name"] + str(o["go"])}), flush=True)
''')
                press()
                until(lambda: link.window["state"] == "open")
                self.assertEqual(go("  ", **studio), 400)

                def went(to, state):
                    until(lambda: not link.going.locked())
                    self.assertEqual(go(to, **studio), 200)
                    until(lambda: link.window.get("go", {}).get("state") == state and to in link.window["go"]["name"])
                    return link.window["go"]
                self.assertEqual(went("the sink", "there")["name"], "the sink[1, 2, 0.5]")
                finder = link.places.process
                went("a giraffe", "not found")
                went("the red couch", "there")
                self.assertIs(link.places.process, finder, "stays ready between phrases")
                self.assertIn("out of memory", went("crash", "failed")["error"])
                went("the lamp", "there")                      # and comes back after a crash
                finder = link.places.process
                until(lambda: not link.going.locked())
                go("the door", **studio)
                until(lambda: link.window["state"] == "closed")
                self.assertIsNotNone(finder.poll(), "the finder closes with the window")
                self.assertNotIn("error", link.window)
                self.assertEqual(link.children, [])
        finally:
            httpd.shutdown()
            httpd.server_close()
            shutil.rmtree(root)

    def test_http_server(self):
        img, C, _ = self.queries[0]
        robot_img = self.root / "robot_cam.jpg"
        cv2.imwrite(str(robot_img), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cam = server.FileCamera(str(robot_img), QK)
        link = server.RobotLink(self.root, "Pioneer", cam, None, self.root / "captures")
        httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(link))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_port}"

        def call(path, data=None, headers=None):
            req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET",
                                         headers=headers or {})
            with urllib.request.urlopen(req) as r:
                return r.read(), r.headers.get("Content-Type")
        try:
            st = json.loads(call("/status")[0])
            self.assertEqual(st["map"], "living-room")
            self.assertEqual(st["grid"]["width"], 94)
            png, ctype = call("/map/occupancy.png")
            self.assertEqual(ctype, "image/png")
            self.assertEqual(png[:4], b"\x89PNG")
            mono, _ = call("/map/occupancy.png?style=mono")
            self.assertEqual(mono[:4], b"\x89PNG")
            self.assertNotEqual(mono, png)
            top, ctype = call("/map/topdown.png")   # no point cloud in this fixture: falls back to the mono grid
            self.assertEqual((ctype, top), ("image/png", mono))

            r = json.loads(call("/localize?source=robot", b"")[0])
            self.assertTrue(r["ok"], r["reason"])
            self.assertLess(np.linalg.norm(np.array([r["x"], r["y"], r["z"]]) - C), 0.05)

            img2, C2, _ = self.queries[1]
            jpg = cv2.imencode(".jpg", img2, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            hdr = {"Content-Type": "image/jpeg", "X-Fx": str(QF), "X-Fy": str(QF), "X-Cx": str(QW / 2), "X-Cy": str(QH / 2)}
            r = json.loads(call("/localize?source=phone", jpg, hdr)[0])
            self.assertTrue(r["ok"], r["reason"])
            self.assertLess(np.linalg.norm(np.array([r["x"], r["y"], r["z"]]) - C2), 0.05)

            st = json.loads(call("/status")[0])
            self.assertEqual(set(st["last"]), {"robot", "phone"})

            with self.assertRaises(urllib.error.HTTPError) as ctx:  # image without intrinsics
                call("/localize?source=phone", jpg, {"Content-Type": "image/jpeg"})
            self.assertEqual(ctx.exception.code, 400)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
