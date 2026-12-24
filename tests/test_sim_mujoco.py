#!/usr/bin/env python3
"""Tests for sim/mujoco: build a MuJoCo scene from a synthetic room, walk a camera in it, place a humanoid.

The room is a 4 x 3 m box with a 1.0 x 0.6 x 0.75 m table, written in the layout run.py leaves behind
(robot/mesh_metric.ply, map_metric.ply, voxels.npz, occupancy_with_inferred.pgm/.yaml). No video or reconstruction is
needed. The humanoid is a made-up two-part model, so the WATonomous model is not required either.

    python tests/test_sim_mujoco.py

Needs the packages in sim/mujoco/requirements.txt; the tests are skipped when one is missing.
"""
from __future__ import annotations

import importlib.util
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

    def check_player(self, scene):
        import play
        g = play.Game(scene, at=(-1.4, 0.0, 0.0))                             # facing the table, 1.2 m away
        self.assertEqual(list(g.free.values()), ["table_1"])
        table = next(iter(g.free))
        before = g.d.xpos[table].copy()
        for _ in range(30):
            g.step(0, 0, 0)
        self.assertLess(np.abs(np.array(g.at) - [-1.4, 0, 0]).max(), 0.01)     # stands still on its own
        for _ in range(60 * 3):
            g.step(0.7, 0, 0)
        moved = g.d.xpos[table] - before
        self.assertGreater(moved[0], 0.2, "Pioneer walks into the table and pushes it along")
        self.assertLess(abs(moved[2]), 0.1)
        for _ in range(60 * 6):                                                # on until the wall at x = 2 stops them both
            g.step(0.7, 0, 0)
        self.assertLess(g.at[0], 2.0)
        v = g.d.geom_xpos[[i for i in range(g.m.ngeom) if g.m.geom_group[i] == 1]]
        self.assertTrue(-0.1 < v[:, 2].min() and v[:, 2].max() < 1.8, "Pioneer keeps standing on the floor")
        down = set()
        k = play.Keys(lambda code: code in down)
        k.released(87)
        self.assertGreater(k.way()[0], 0, "one step per key when holding can't be seen")
        down.update({13, 0})                                                   # W and A on a Mac
        self.assertEqual(k.way().tolist(), [0.9, 0, 1.8])
        down.clear(); k.released(87)
        self.assertEqual(k.way().tolist(), [0, 0, 0], "stops as soon as the keys are up")
        x, y, yaw = play.Game(scene).at                                        # picks its own start, clear of the table
        self.assertGreater(max(TABLE[0] - x, x - TABLE[1], TABLE[2] - y, y - TABLE[3]), 0.2)

    def check_walks(self, scene):
        """Sent across the room, Pioneer goes around the table without touching it, wherever the table is now."""
        import play
        g = play.Game(scene, at=(-1.4, 0.0, 0.0))
        table = next(iter(g.free))
        x0, y0 = (TABLE[0] + TABLE[1]) / 2, (TABLE[2] + TABLE[3]) / 2

        def walk(to, name="there"):
            g.guide.to(to, name)
            for _ in range(60 * 40):
                if g.guide.state != "walking":
                    break
                g.step(*g.guide.way())
            return g.guide.state
        before = g.d.xpos[table].copy()
        self.assertEqual(walk((1.5, y0, 0.5)), "there")
        x, y, yaw = g.at
        self.assertLess(np.hypot(x - 1.5, y - y0), 1.2)
        self.assertLess(abs(g.guide._angle(np.arctan2(y0 - y, 1.5 - x) - yaw)), 0.1, "faces it")
        self.assertLess(np.abs(g.d.xpos[table] - before).max(), 0.01, "went around the table")
        self.assertEqual(walk((9.0, 9.0, 0.5)), "no way")
        k = g.m.jnt_qposadr[g.m.body_jntadr[table]]
        g.d.qpos[k + 1] += 0.5; play.mujoco.mj_forward(g.m, g.d)               # the table was pushed: its new place is what counts
        g.guide.to((x0, y0, 0.4), "the table")
        np.testing.assert_allclose(g.guide.now[:2], [x0, y0 + 0.5], atol=0.03)
        self.assertEqual(walk((x0, y0, 0.4)), "there")
        import io
        q = play.listen(io.StringIO('{"go": [1, 2, 0.5], "name": "a"}\nnonsense\n{"go": [1, 2]}\n{"stop": true}\n'))
        self.assertEqual([q.get(timeout=5), q.get(timeout=5)], [{"go": [1.0, 2.0, 0.5], "name": "a"}, {"stop": True}])

    @unittest.skipUnless(importlib.util.find_spec("open3d"), "needs open3d")
    def test_finds_places_from_words(self):
        """The search around the detector: what counts as found, and where in 3D it is."""
        import json
        import find_place
        self.assertEqual([find_place.words(p) for p in ("Please walk over to the treadmill!", "Can you go to the sink?", "a globe", "where is the lamp", "go")],
                         ["the treadmill", "the sink", "a globe", "the lamp", "go"])
        import shutil
        scan = Path(self.tmp.name) / "words"
        shutil.copytree(self.robot, scan / "robot")
        t, top = TABLE, float(trimesh.load(self.robot / "mesh_metric.ply", process=False).vertices[:, 2].max())
        mid = np.array([(t[0] + t[1]) / 2, (t[2] + t[3]) / 2])
        # cameras held sideways, looking straight down at the table from under the ceiling
        cams = [dict(name=f"{i}.jpg", R=[[0, 1, 0], [1, 0, 0], [0, 0, -1]], C=[mid[0] + .1 * i, mid[1], min(top, 2.2) - 0.2], w=640, h=480, fx=300, fy=300, cx=320, cy=240) for i in range(3)]
        (scan / "robot" / "cameras_metric.json").write_text(json.dumps(cams))
        f = find_place.Finder(scan)
        e = np.eye(4) * 5
        box = np.tile([0.45, 0.45, 0.55, 0.55], (4, 1)).astype(np.float32)
        frame = np.array([0, 1, 2, 0])
        at = f._lift(frame, box)
        self.assertLess(np.abs(at[0, :2] - mid).max(), 0.05); self.assertGreater(at[0, 2], 0.1)
        f.cache.parent.mkdir(exist_ok=True)
        np.savez(f.cache, frame=frame, vector=np.array([e[0], e[0], e[0], e[1]]), bias=np.full(4, -3.0), box=box, at=at,
                 everyday=np.eye(4)[np.r_[2, np.full(len(find_place.EVERYDAY) - 1, 3)]])
        meaning = {"the table": np.eye(4)[0], "a giraffe": np.eye(4)[2] * .1, "the lamp": np.eye(4)[1]}
        f.text = lambda phrases: np.array([meaning[p] for p in phrases])
        got = f.find("go to the table")
        self.assertTrue(got["found"]); self.assertEqual(got["photos"], 3)
        self.assertLess(np.abs(np.array(got["at"][:2]) - mid - [.1, 0]).max(), 0.1)
        self.assertFalse(f.find("a giraffe")["found"])
        self.assertFalse(f.find("the lamp")["found"], "one photo alone is not enough")

    def test_objects_become_free_bodies_that_rest_on_the_floor(self):
        import json
        folder = Path(self.tmp.name) / "objects"; folder.mkdir()
        mesh = trimesh.load(self.robot / "mesh_metric.ply", process=False)
        t = TABLE
        c = np.asarray(mesh.triangles_center)
        table = (c[:, 0] > t[0] - .01) & (c[:, 0] < t[1] + .01) & (c[:, 1] > t[2] - .01) & (c[:, 1] < t[3] + .01) & (c[:, 2] > 0.06)
        keys = np.unique(np.floor(c[table] / 0.03).astype(np.int64), axis=0)
        np.savez(folder / "objects.npz", keys=keys, owner=np.zeros(len(keys), int), voxel_size=0.03)
        (folder / "objects.json").write_text(json.dumps([dict(id=0, name="table_1", label="table", movable=True, mass=20.0)]))
        scene = self.scene.parent / "scene_objects"
        r = subprocess.run([sys.executable, str(SIM / "build_snapped_scene.py"), str(self.robot), str(scene), "--objects", str(folder),
                            "--hull-threshold", "0.1", "--faces", "50000"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        self.check_player(scene)
        self.check_walks(scene)
        m = mujoco.MjModel.from_xml_path(str(scene / "scene.xml")); d = mujoco.MjData(m)
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
        self.assertFalse([n for n in names if n.startswith("furn_") and n != "furniture_visual"], "the table must not also stay in the room")
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table_1")
        self.assertAlmostEqual(float(m.body_mass[b]), 20.0, delta=0.1)
        self.assertEqual(m.njnt, 1)
        mujoco.mj_forward(m, d); start = d.qpos.copy()
        for _ in range(500):
            mujoco.mj_step(m, d)
        np.testing.assert_array_equal(d.qpos, start)                          # asleep: not even a millimetre until touched
        self.assertAlmostEqual(d.xpos[b][0], (t[0] + t[1]) / 2, delta=0.05)   # stands still where it was scanned
        self.assertLess(abs(d.xpos[b][2]), 0.03)
        x0 = d.xpos[b][0]
        for _ in range(500):                                                  # and slides when pushed hard enough
            d.xfrc_applied[b][0] = 300.0
            mujoco.mj_step(m, d)
        self.assertGreater(d.xpos[b][0] - x0, 0.1)

    def test_trim_removes_overlap_and_keeps_the_rest(self):
        from build_snapped_scene import trim
        def cube(lo, hi):
            b = trimesh.creation.box(np.subtract(hi, lo)).apply_translation(np.add(lo, hi) / 2)
            return np.asarray(b.vertices), np.asarray(b.faces)
        seat, pillow = cube((0, 0, 0), (1, 1, 0.5)), cube((0.3, 0.3, 0.45), (0.6, 0.6, 0.8))
        q, g = trim(seat, [pillow])
        self.assertAlmostEqual(q[:, 2].max(), 0.448, places=3)                # 5 cm overlap plus the 2 mm gap, taken off the top
        self.assertAlmostEqual(trimesh.Trimesh(q, g).volume, 0.448, places=3)  # closed, faces pointing out
        np.testing.assert_array_equal(trim(seat, [cube((2, 0, 0), (3, 1, 1))])[0], seat[0])   # no overlap: untouched
        self.assertIsNone(trim(cube((.4, .4, .5), (.5, .5, .6)), [pillow]))   # buried: nothing left

    def test_furniture_takes_its_unclaimed_legs_along(self):
        from build_snapped_scene import adopt_leftovers
        ij = np.argwhere(np.ones((20, 20)))
        top = np.column_stack([ij, np.full(len(ij), 15)])
        other = np.array([[10, 10, 8], [10, 10, 0], [10, 10, 30], [40, 10, 8], [5, 5, 8]])   # leg, floor, above, elsewhere, someone else's
        keys = np.vstack([top, other]); per_key = np.r_[np.zeros(len(top), int), -np.ones(5, int)]
        unowned = np.r_[np.zeros(len(top), bool), [True, True, True, True, False]]
        out = adopt_leftovers([dict(on_floor=True)], keys, unowned, per_key, 0.03)
        self.assertEqual(out[-5:].tolist(), [0, -1, -1, -1, -1])

    def test_seat_under_a_pillow_is_filled_and_the_pillow_is_free(self):
        from build_snapped_scene import support_loose
        G = np.zeros((20, 20, 12), bool); G[:, :, 5] = True; G[6:12, 6:12] = False   # a seat with a hole where the pillow hid it
        ij = np.argwhere(np.ones((6, 6))) + 6
        pillow = np.column_stack([ij, np.full(len(ij), 7)]) + 0.5
        out = support_loose(G, np.zeros(3), 1.0, pillow)
        self.assertTrue(out[6:12, 6:12, :6].all())
        self.assertFalse(out[6:12, 6:12, 7:].any())

    def test_scene_info_inside_test(self):
        from scene_info import scene_info
        cx, cy, ext, inside, dirs = scene_info(str(self.scene))
        self.assertTrue(inside((0.0, -1.0)))
        self.assertFalse(inside((5.0, 5.0)))
        self.assertEqual(len(dirs), 8)


@unittest.skipUnless(HAVE_DEPS, "sim/mujoco requirements not installed")
class SegmentObjectsTests(unittest.TestCase):
    """The 3D half of segment_objects.py (no detector needed)."""

    def test_quarter_turns_make_images_upright(self):
        from segment_objects import quarter_turns
        def cam(up_x, up_y):                                                  # world up seen in the image (x right, y down)
            R = np.zeros((3, 3)); R[0, 2], R[1, 2] = up_x, up_y
            return R
        img = np.zeros((5, 5)); marks = {(0, -1): (0, 2), (-1, 0): (2, 0), (1, 0): (2, 4), (0, 1): (4, 2)}
        for up, px in marks.items():                                          # a pixel on the "up" side must end on top
            im = img.copy(); im[px] = 1
            self.assertEqual(np.rot90(im, -quarter_turns(cam(*up)))[0, 2], 1, up)

    def test_merge_joins_views_and_keeps_nested_objects_apart(self):
        from segment_objects import merge
        couch, pillow = np.arange(0, 1000), np.arange(400, 460)
        P = [dict(vox=couch[:700], cls=0, score=.9, frame=0), dict(vox=couch[300:], cls=0, score=.9, frame=1),
             dict(vox=pillow, cls=1, score=.8, frame=0), dict(vox=pillow[5:], cls=1, score=.8, frame=1),
             dict(vox=np.arange(2000, 2300), cls=0, score=.9, frame=2)]
        o = sorted(merge(P, 3000, 2), key=lambda o: -(o["votes"] > 0).sum())
        self.assertEqual([int((x["votes"] > 0).sum()) for x in o], [1000, 300, 60])
        self.assertEqual([len(x["frames"]) for x in o], [2, 1, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
