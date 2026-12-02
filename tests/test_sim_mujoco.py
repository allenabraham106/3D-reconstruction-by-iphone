#!/usr/bin/env python3
"""Tests for sim/mujoco: build a MuJoCo scene from a synthetic room, walk a camera in it, place a humanoid.

The room is a 4 x 3 m box with a 1.0 x 0.6 x 0.75 m table, written in the layout run.py leaves behind
(robot/mesh_metric.ply, map_metric.ply, voxels.npz, occupancy_with_inferred.pgm/.yaml). No video or reconstruction is
needed. The humanoid is a made-up two-part model, so the WATonomous model is not required either.

    python tests/test_sim_mujoco.py

Needs the packages in sim/mujoco/requirements.txt; the tests are skipped when one is missing.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2  # noqa: F401
    import coacd  # noqa: F401
    import mujoco
    import scipy  # noqa: F401
    import skimage  # noqa: F401
    import trimesh
    HAVE_DEPS = True
except ImportError as e:  # pragma: no cover
    HAVE_DEPS = False
    MISSING = str(e)

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "sim" / "mujoco"
sys.path.insert(0, str(SIM))

RES = 0.05                      # occupancy cell size (m)
X0, Y0, W, H = -2.0, -1.5, 80, 60   # room spans x -2..2, y -1.5..1.5
TABLE = (-0.2, 0.8, -0.3, 0.3)  # x0, x1, y0, y1 of the table (m), 0.75 m high

FAKE_HUMANOID = """<mujoco model="fake_humanoid">
  <compiler angle="radian" meshdir="."/>
  <asset><material name="cad0" rgba="1 1 1 1"/></asset>
  <worldbody>
    <light pos="0 0 3"/>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <geom type="box" size="0.1 0.1 0.01" pos="0 0 0.02" group="1" material="cad0"/>
    <body name="torso" pos="0 0 0.9"><joint name="waist" type="hinge"/><geom type="box" size="0.2 0.1 0.3" group="1"/></body>
  </worldbody>
  <actuator><position joint="waist"/></actuator>
</mujoco>"""


def plane(o, u, v, nu, nv):
    """Flat grid mesh from corner o along edges u and v (vectors), nu x nv cells: (vertices, faces)."""
    o, u, v = (np.asarray(a, float) for a in (o, u, v))
    ii, jj = np.meshgrid(np.arange(nu + 1), np.arange(nv + 1), indexing="ij")
    V = o + ii[..., None] / nu * u + jj[..., None] / nv * v
    idx = np.arange((nu + 1) * (nv + 1)).reshape(nu + 1, nv + 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return V.reshape(-1, 3), F


def synthetic_robot_dir(robot: Path):
    """Write the files the builders read, for the room described above."""
    robot.mkdir(parents=True)
    h, t = 2.4, TABLE
    parts = [plane((-2, -1.5, 0), (4, 0, 0), (0, 3, 0), 100, 75),                          # floor
             plane((-2, -1.5, 0), (4, 0, 0), (0, 0, h), 100, 60), plane((-2, 1.5, 0), (4, 0, 0), (0, 0, h), 100, 60),
             plane((-2, -1.5, 0), (0, 3, 0), (0, 0, h), 75, 60), plane((2, -1.5, 0), (0, 3, 0), (0, 0, h), 75, 60),
             plane((t[0], t[2], 0.75), (t[1] - t[0], 0, 0), (0, t[3] - t[2], 0), 34, 20),    # table top
             plane((t[0], t[2], 0), (t[1] - t[0], 0, 0), (0, 0, 0.75), 34, 25), plane((t[0], t[3], 0), (t[1] - t[0], 0, 0), (0, 0, 0.75), 34, 25),
             plane((t[0], t[2], 0), (0, t[3] - t[2], 0), (0, 0, 0.75), 20, 25), plane((t[1], t[2], 0), (0, t[3] - t[2], 0), (0, 0, 0.75), 20, 25)]
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v); F.append(f + off); off += len(v)
    V, F = np.concatenate(V), np.concatenate(F)
    col = np.tile(np.array([[180, 170, 150, 255]], np.uint8), (len(V), 1))
    trimesh.Trimesh(V, F, vertex_colors=col, process=False).export(robot / "mesh_metric.ply")
    P = np.concatenate([plane((-2, -1.5, 0), (4, 0, 0), (0, 3, 0), 200, 150)[0]])
    trimesh.PointCloud(P, colors=np.tile(np.array([[150, 120, 90, 255]], np.uint8), (len(P), 1))).export(robot / "map_metric.ply")
    # 5 cm voxels of the table surface
    g = np.linspace(0, 1, 41)
    pts = []
    for a in np.linspace(t[0], t[1], 21):
        for b in np.linspace(t[2], t[3], 13):
            for z in (0.0, 0.75):
                pts.append((a, b, z))
    for z in np.arange(0, 0.76, 0.025):
        for a in np.linspace(t[0], t[1], 21):
            pts += [(a, t[2], z), (a, t[3], z)]
        for b in np.linspace(t[2], t[3], 13):
            pts += [(t[0], b, z), (t[1], b, z)]
    pts = np.array(pts)
    origin = np.array([-2.5, -2.0, -0.05])
    idx = np.unique(np.floor((pts - origin) / RES).astype(int), axis=0)
    np.savez(robot / "voxels.npz", voxel_size=RES, origin=origin, indices=idx)
    # occupancy: free floor, occupied border ring and table, [ix, iy]
    grid = np.full((W, H), 254, np.uint8)
    grid[:2, :] = grid[-2:, :] = grid[:, :2] = grid[:, -2:] = 0
    i0, i1 = int((t[0] - X0) / RES), int((t[1] - X0) / RES)
    j0, j1 = int((t[2] - Y0) / RES), int((t[3] - Y0) / RES)
    grid[i0:i1, j0:j1] = 0
    img = grid.T[::-1]                                                                      # pgm rows are top-down
    (robot / "occupancy_with_inferred.pgm").write_bytes(b"P5\n%d %d\n255\n" % (W, H) + img.tobytes())
    (robot / "occupancy_with_inferred.yaml").write_text(
        f"image: occupancy_with_inferred.pgm\nresolution: {RES}\norigin: [{X0}, {Y0}, 0.0]\nnegate: 0\n")


@unittest.skipUnless(HAVE_DEPS, "sim/mujoco requirements not installed")
class SimMujocoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.robot = base / "robot"
        cls.scene = base / "mujoco" / "scene"                      # scene/../../robot is where the tools look for the map
        synthetic_robot_dir(cls.robot)
        cls.scene.parent.mkdir(parents=True)
        r = subprocess.run([sys.executable, str(SIM / "build_snapped_scene.py"), str(cls.robot), str(cls.scene),
                            "--hull-threshold", "0.1", "--faces", "50000"], capture_output=True, text=True)
        cls.build = r
        if r.returncode != 0:
            raise RuntimeError(f"build_snapped_scene.py failed:\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_scene_files_and_model_load(self):
        for name in ("scene.xml", "room.obj", "room_tex.png", "floor.obj", "floor_tex.png", "footprint.npz"):
            self.assertTrue((self.scene / name).exists(), name)
        m = mujoco.MjModel.from_xml_path(str(self.scene / "scene.xml"))
        walls = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("wall_")]
        furn = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith("furn_")]
        self.assertGreaterEqual(len(walls), 4, "a 4-sided room needs at least 4 wall slabs")
        self.assertGreaterEqual(len(furn), 1, "the table should give at least one collision piece")

    def test_ball_rests_on_floor_and_thrown_balls_stay_inside(self):
        src = (self.scene / "scene.xml").read_text()
        balls = '<body name="drop" pos="-1.2 1.0 1.0"><freejoint/><geom type="sphere" size="0.05" mass="1"/></body>'
        balls += '<body name="throw" pos="-1.5 -1.0 1.0"><freejoint/><geom type="sphere" size="0.05" mass="1"/></body>'
        tmp = self.scene / "_test.xml"
        tmp.write_text(src.replace("</worldbody>", balls + "</worldbody>"))
        try:
            m = mujoco.MjModel.from_xml_path(str(tmp))
        finally:
            tmp.unlink()
        d = mujoco.MjData(m)
        j = m.body_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "throw")]
        d.qvel[j] = 8.0                                            # fast, towards the +x wall
        for _ in range(int(3.0 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        drop = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "drop")]
        throw = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "throw")]
        self.assertAlmostEqual(drop[2], 0.05, delta=0.03)          # resting on the floor
        self.assertLess(throw[0], 2.1)                             # stopped by the wall at x = 2

    def test_tour_planner_avoids_table_and_stays_in_room(self):
        import walk_camera as wc
        wps = wc.plan_tour(str(self.scene), str(self.robot), (-1.0, 1.0), 4, 0.35, seed=1)
        self.assertGreater(len(wps), 10)
        for x, y in wps:
            self.assertTrue(-2.0 < x < 2.0 and -1.5 < y < 1.5)
            dx = max(TABLE[0] - x, 0, x - TABLE[1]); dy = max(TABLE[2] - y, 0, y - TABLE[3])
            self.assertGreaterEqual(float(np.hypot(dx, dy)), 0.25, f"waypoint ({x:.2f}, {y:.2f}) is too close to the table")

    def test_humanoid_placement_heading_and_blocking(self):
        import place_humanoid as ph
        fake = Path(self.tmp.name) / "fake_humanoid.xml"
        fake.write_text(FAKE_HUMANOID)
        m, d = ph.build(str(self.scene), str(fake))
        pl = ph.Placer(m, d, str(self.scene), 0.35, True)
        pl.set(-1.0, 0.8, 0.0)
        x, y, yaw = pl.pose
        self.assertAlmostEqual(x, -1.0, places=6); self.assertAlmostEqual(y, 0.8, places=6); self.assertAlmostEqual(yaw, 0.0, places=6)
        self.assertAlmostEqual(float(d.qpos[pl.qw]), ph.FACING, places=6)   # the model's own heading offset is applied
        self.assertTrue(pl.clear(-1.0, 0.8))
        self.assertFalse(pl.clear(0.3, 0.0))                                 # the table
        for _ in range(100):                                                 # a push through the table must be stopped
            pl.set(-0.8, 0.0, 0.0)
            pl.move(1.0, 0.0, 0.0)
        self.assertFalse(abs(pl.pose[0] - 0.3) < 0.2 and abs(pl.pose[1]) < 0.2)

    def test_scene_info_inside_test(self):
        from scene_info import scene_info
        cx, cy, ext, inside, dirs = scene_info(str(self.scene))
        self.assertTrue(inside((0.0, -1.0)))
        self.assertFalse(inside((5.0, 5.0)))
        self.assertEqual(len(dirs), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
