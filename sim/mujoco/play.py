"""Walk Pioneer around a scanned room under physics and push the furniture.

    mjpython play.py <scene_dir>                       # WASD or the arrow keys walk and turn, Q and E step sideways
    python   play.py <scene_dir> --film push.mp4       # no window: Pioneer walks up to something heavy and pushes it
    python   play.py <scene_dir> --film go.mp4 --go 1.1 3.6 0.1      # no window: it walks to that point (find_place.py knows them)

scene_dir comes from build_snapped_scene.py; only objects made with --objects can move. In the window, drag turns the view,
scroll zooms, Backspace starts over, and double-clicking an object then Ctrl + right-dragging pulls it.
With --orders, lines like {"go": [1.1, 3.6, 0.1], "name": "the treadmill"} on stdin send Pioneer there on its own (walk_to.py);
it answers with lines like go {"state": "there", "name": "the treadmill"}. Any walking key takes over.

Pioneer is the phone app's model (--robot: any .robot file from tools/urdf_to_app_model.py). It is a 60 kg body that slides
over the floor with limited force (--force, newtons): walls stop it, light things move, heavy things move slowly. The legs and
arms are animated to match the speed. A robot of another height is scaled from that. It does not balance and cannot fall: there is no walking controller here.
"""
import argparse
import json
import math
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from walk_camera import inflate, key_poller, load_free_map  # noqa: E402
from scene_info import scene_info  # noqa: E402
from walk_to import Guide  # noqa: E402

ROBOT = Path(__file__).resolve().parents[2] / "ios" / "PhoneScan" / "Pioneer.robot"
STRIDE = 0.55                    # metres per step, as in the app
RADIUS = 0.24


def quat(axis, angle):
    return np.r_[math.cos(angle / 2), np.asarray(axis, float) / np.linalg.norm(axis) * math.sin(angle / 2)]


def mul(*qs):
    out = np.array([1.0, 0, 0, 0])
    for q in qs:
        r = np.zeros(4); mujoco.mju_mulQuat(r, out, np.asarray(q, float)); out = r
    return out


def turned(q, v):
    r = np.zeros(3); mujoco.mju_rotVecQuat(r, np.asarray(v, float), np.asarray(q, float)); return r


class Body:
    """The app's robot model as MuJoCo bodies without joints: the walk is drawn by turning them, physics never sees it."""

    def __init__(self, path):
        b = Path(path).read_bytes()
        if b[:4] != b"PRBT":
            sys.exit(f"{path} is not a .robot file")
        n = struct.unpack("<I", b[4:8])[0]
        self.man, self.buf = json.loads(b[8:8 + n]), b[8 + n:]
        self.links = self.man["links"]
        self.joints = {L["joint"]["name"]: L["joint"] for L in self.links
                       if L.get("joint") and L["joint"]["type"] in ("revolute", "continuous")}
        self.link_of = {L["joint"]["name"]: i for i, L in enumerate(self.links) if L.get("joint")}
        self.index = {L["name"]: i for i, L in enumerate(self.links)}
        fx, fy = self.man.get("forward") or [0, -1]
        self.root = quat([0, 0, 1], -math.atan2(fy, fx))
        self.fixed = [mul(quat([0, 0, 1], j["rpy"][2]), quat([0, 1, 0], j["rpy"][1]), quat([1, 0, 0], j["rpy"][0]))
                      if (j := L.get("joint")) else self.root for L in self.links]
        self.phase = self.amp = self.reach = 0.0
        self.rest = self.fk({})
        self.scale = min(1.4, max(0.5, (self.man.get("height") or 1.64) / 1.64))
        self.gait = {k: v for k, v in self.man.get("gait", {}).items()}

    def add(self, spec, parent):
        off, made = self.man["index_offset"], []
        for i, L in enumerate(self.links):
            j = L.get("joint")
            pos = j["xyz"] if j else [0, 0, -(self.man.get("foot_z") or 0)]
            made.append((made[self.index[L["parent"]]] if j else parent).add_body(name=f"pioneer_{L['name']}", pos=pos, quat=self.fixed[i]))
            for k, p in enumerate(L["parts"]):
                v = np.frombuffer(self.buf, "<f4", p["v"][1] * 6, p["v"][0] * 24).reshape(-1, 6)[:, :3]
                f = np.frombuffer(self.buf, "<u4", p["i"][1], off + p["i"][0] * 4)
                if len(f) < 12 or np.linalg.matrix_rank(v - v.mean(0), tol=1e-4) < 3:
                    continue                                    # MuJoCo wants meshes with some thickness
                name = f"pioneer_{i}_{k}"
                spec.add_mesh(name=name, uservert=v.astype(float).ravel(), userface=f.astype(np.int32),
                              inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                made[-1].add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, rgba=p["color"], contype=0, conaffinity=0, mass=0, group=1)

    def fk(self, angles):
        """Turn and height of every link in the robot's own frame."""
        out = []
        for i, L in enumerate(self.links):
            j = L.get("joint")
            if not j:
                out.append((self.fixed[i], np.zeros(3), self.fixed[i])); continue
            q, p, _ = out[self.index[L["parent"]]]
            before = mul(q, self.fixed[i])
            out.append((mul(before, quat(j["axis"], angles.get(j["name"], 0.0))), p + turned(q, j["xyz"]), before))
        return out

    def _side(self, name):                                      # +1 when the joint's larger range is the positive one
        return 1 if abs(self.joints[name]["upper"]) >= abs(self.joints[name]["lower"]) else -1

    def _clamp(self, name, a):
        j = self.joints[name]
        return min(j["upper"], max(j["lower"], a)) if j["upper"] > j["lower"] else a

    def pose(self, m, moved, pushing, dt):
        """Moves the legs on by `moved` metres; the arms come up while it is pushing something."""
        self.phase += moved / (STRIDE * self.scale) * math.pi
        self.amp += (float(abs(moved) > 0.05 * dt) - self.amp) * (1 - math.exp(-dt / 0.15))
        self.reach += (float(pushing) - self.reach) * (1 - math.exp(-dt / 0.2))
        g, a, drop = self.gait, {}, []
        role = lambda r, s: (g.get(r) or {}).get(s)
        for n in g.get("curl") or []:
            a[n] = 0.25 * (self.joints[n]["upper"] if self._side(n) > 0 else self.joints[n]["lower"])
        for side, o in (("left", 0.0), ("right", math.pi)):
            s, lift = math.sin(self.phase + o) * self.amp, max(0.0, math.cos(self.phase + o)) * self.amp
            hip, knee, ankle, sh, el = (role(r, side) for r in ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "elbow"))
            if hip: a[hip] = self._clamp(hip, self._side(hip) * (0.04 + 0.34 * s + 0.16 * lift))
            if knee: a[knee] = self._clamp(knee, self._side(knee) * (0.08 + 0.55 * lift))
            if el: a[el] = 0.12 * (self.joints[el]["upper"] if self._side(el) > 0 else self.joints[el]["lower"])
            if sh and hip:
                ax = [turned(self.rest[self.link_of[n]][2], self.joints[n]["axis"]) for n in (sh, hip)]
                forward = (1 if ax[0] @ ax[1] > 0 else -1) * self._side(hip)     # the way this arm swings forward
                a[sh] = self._clamp(sh, forward * ((1 - self.reach) * -0.28 * s + self.reach * 0.6))
        now = self.fk(a)
        for side in ("left", "right"):                          # level soles, the lower foot on the floor
            ankle = role("ankle_pitch", side)
            if ankle:
                i = self.link_of[ankle]
                q = mul(now[i][2] * [1, -1, -1, -1], self.rest[i][2])
                a[ankle] = self._clamp(ankle, math.remainder(2 * math.atan2(q[1:] @ np.asarray(self.joints[ankle]["axis"]), q[0]), 2 * math.pi))
                drop.append(max(0.0, now[i][1][2] - self.rest[i][1][2]))
        for n, v in a.items():
            i = self.link_of[n]
            m.body_quat[self.ids[i]] = mul(self.fixed[i], quat(self.joints[n]["axis"], v))
        m.body_pos[self.ids[0]][2] = -(self.man.get("foot_z") or 0) - (min(drop) if drop else 0)

    def bind(self, m):
        self.ids = [m.body(f"pioneer_{L['name']}").id for L in self.links]


def movable(m):
    """Bodies that can be pushed: {body id: name}."""
    return {b: m.body(b).name for b in range(1, m.nbody) if m.body_jntnum[b] and m.jnt_type[m.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE}


def boxes(m, d, geoms):
    """World-aligned bounds of mesh geoms: (n, 2, 3)."""
    out = []
    for g in geoms:
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        out.append((v.min(0), v.max(0)))
    return np.array(out).reshape(-1, 2, 3)


def slivers(m, d):
    """Bits of furniture the scene builder left in the room that would pin a movable thing in place: small ones right next
    to it, and any that sit inside its own outline (a couch's front edge, clutter under a table)."""
    from scipy.spatial import ConvexHull
    free = movable(m)
    solid = np.flatnonzero((m.geom_contype > 0) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
    room = [g for g in solid if m.geom_bodyid[g] == 0]
    B = boxes(m, d, room)
    out = set()
    for b in free:
        mine = [g for g in solid if m.geom_bodyid[g] == b]
        if not mine or not room:
            continue
        T = boxes(m, d, mine)
        for g, (lo, hi) in zip(room, B):
            if np.prod(hi - lo) < 0.02 and ((T[:, 0] - 0.04 < hi) & (T[:, 1] + 0.04 > lo)).all(1).any():
                out.add(m.geom(g).name)
        V = np.concatenate([m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
                            for g in mine for k in [m.geom_dataid[g]]])
        side = ConvexHull(V[:, :2]).equations                   # outward normal and offset of every edge seen from above
        for g, (lo, hi) in zip(room, B):
            mid = (lo + hi) / 2
            if (side[:, :2] @ mid[:2] + side[:, 2]).max() < 0.08 and hi[2] < V[:, 2].max() + 0.05:
                out.add(m.geom(g).name)
    return out


def start(m, d, D, robot_dir):
    """A clear spot facing something heavy that has room to move; else near the middle of the room."""
    free = movable(m)
    cx, cy, *_ = scene_info(D)
    solid = [g for g in range(m.ngeom) if m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 3]
    B = boxes(m, d, solid)
    fm = load_free_map(D, str(robot_dir))
    if fm is None:
        return cx, cy, 0.0
    ok, org, res = inflate(*fm, RADIUS + 0.12)
    P = org + (np.argwhere(ok) + 0.5) * res
    if len(B) and len(P):                                       # also clear of the furniture's own shapes
        gap = np.maximum(np.maximum(B[None, :, 0, :2] - P[:, None], P[:, None] - B[None, :, 1, :2]), 0)
        P = P[np.linalg.norm(gap, axis=2).min(1) > RADIUS + 0.2]
    if not len(P):
        return cx, cy, 0.0
    if not free:
        x, y = P[np.argmin(np.linalg.norm(P - [cx, cy], axis=1))]
        return x, y, 0.0
    best = (0.0, None)
    for b in free:                                              # the heaviest thing with open floor behind it
        c = d.xipos[b][:2]
        r = np.linalg.norm(P - c, axis=1)
        for p in P[(r > 1.0) & (r < 2.2)][::3]:
            to = (c - p) / np.linalg.norm(c - p)
            ij = ((c + np.arange(0.6, 2.2, 0.1)[:, None] * to - org) / res).astype(int)
            on = (ij >= 0).all(1) & (ij < fm[0].shape).all(1)
            room = np.mean([bool(o and fm[0][tuple(k)]) for o, k in zip(on, ij)])
            score = room * min(m.body_mass[b], 60) ** 0.5
            if score > best[0]:
                best = (score, (p[0], p[1], math.atan2(to[1], to[0])))
    if best[1]:
        return best[1]
    x, y = P[np.argmin(np.linalg.norm(P - [cx, cy], axis=1))]
    return x, y, 0.0


class Game:
    def __init__(self, D, robot=ROBOT, force=150.0, at=None):
        D = str(D).rstrip("/")
        m = mujoco.MjModel.from_xml_path(f"{D}/scene.xml"); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        maps = os.path.normpath(os.path.join(D, "..", "..", "robot"))
        x, y, yaw = at or start(m, d, D, maps)
        drop, things = slivers(m, d), set(movable(m).values())
        spec = mujoco.MjSpec.from_file(f"{D}/scene.xml")
        for g in list(spec.worldbody.geoms):
            if g.name in drop:
                spec.delete(g)
            elif g.name.startswith("wall_"):
                g.rgba[3] = 0.25                                # see into the room from outside
        for b in spec.bodies:
            if b.name in things:
                for g in b.geoms:
                    g.priority = 1       # against the floor, use the object's own friction (materials.py)
        self.body = Body(robot)
        k = self.body.scale                                     # a taller robot is wider, heavier and reaches higher
        base = spec.worldbody.add_body(name="pioneer", pos=[x, y, 0], quat=quat([0, 0, 1], yaw), gravcomp=1)
        for n, t, ax in (("px", "SLIDE", [1, 0, 0]), ("py", "SLIDE", [0, 1, 0]), ("pyaw", "HINGE", [0, 0, 1])):
            base.add_joint(name=n, type=getattr(mujoco.mjtJoint, f"mjJNT_{t}"), axis=ax)
        common = dict(group=4, friction=[0.3, 0.005, 0.0001], priority=2)
        base.add_geom(name="pioneer_body", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=[0, 0, 0.2 + RADIUS * k, 0, 0, 1.5 * k - RADIUS * k], size=[RADIUS * k, 0, 0], mass=59 * k ** 3, **common)
        base.add_geom(name="pioneer_hands", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.28 * k, 0, 0.78 * k], size=[0.07 * k, 0.22 * k, 0.1 * k], mass=1, **common)
        self.body.add(spec, base)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
        self.m = spec.compile(); self.d = mujoco.MjData(self.m)
        self.body.bind(self.m)
        self.yaw0, self.force, self.dropped = yaw, force, drop
        self.dof = self.m.joint("px").dofadr[0]; self.q = self.m.joint("px").qposadr[0]
        self.mine = {self.m.geom("pioneer_body").id, self.m.geom("pioneer_hands").id}
        self.free = movable(self.m)
        self.pushing = False
        self.body.pose(self.m, 0, False, 1 / 60); mujoco.mj_forward(self.m, self.d)
        self.guide = Guide(self, D, maps)

    @property
    def at(self):
        x, y, a = self.d.qpos[self.q:self.q + 3]
        c, s = math.cos(self.yaw0), math.sin(self.yaw0)
        p = self.m.body("pioneer").pos
        return p[0] + c * x - s * y, p[1] + s * x + c * y, self.yaw0 + a

    def step(self, fwd, side, turn, dt=1 / 60):
        """One drawn frame: walk at (fwd, side) m/s and turn at `turn` rad/s, as far as the force allows."""
        m, d, k, q = self.m, self.d, self.dof, self.q
        before = d.qpos[q:q + 2].copy()
        for _ in range(max(1, round(dt / m.opt.timestep))):
            a = d.qpos[q + 2]; c, s = math.cos(a), math.sin(a)
            f = 5000 * self.body.scale ** 3 * (np.array([c * fwd - s * side, s * fwd + c * side]) - d.qvel[k:k + 2])
            f *= min(1.0, self.force / max(np.linalg.norm(f), 1e-9))
            d.qfrc_applied[k:k + 2] = f
            d.qfrc_applied[k + 2] = np.clip(400 * self.body.scale ** 5 * (turn - d.qvel[k + 2]), -120, 120)
            mujoco.mj_step(m, d)
        pairs = d.contact.geom[:d.ncon]
        self.pushing = any((a in self.mine and m.geom_bodyid[b] in self.free) or (b in self.mine and m.geom_bodyid[a] in self.free) for a, b in pairs)
        a = d.qpos[q + 2]
        gone = (d.qpos[q:q + 2] - before) @ [math.cos(a), math.sin(a)]
        self.body.pose(m, gone, self.pushing and fwd > 0, dt)


def options(opt):
    opt.geomgroup[:] = 0; opt.geomgroup[1] = opt.geomgroup[2] = 1


# what each key does, by macOS key code and by the viewer's own code: forward, side, turn
KEYS = {(126, 265): (1, 0, 0), (13, 87): (1, 0, 0), (125, 264): (-1, 0, 0), (1, 83): (-1, 0, 0),         # up W, down S
        (123, 263): (0, 0, 1), (0, 65): (0, 0, 1), (124, 262): (0, 0, -1), (2, 68): (0, 0, -1),          # left A, right D
        (43, 44): (0, 1, 0), (12, 81): (0, 1, 0), (47, 46): (0, -1, 0), (14, 69): (0, -1, 0)}            # , Q and . E
SPEED = np.array([0.9, 0.6, 1.8])
HELP = ("Walk\nTurn\nStep sideways\nLook around\nStart over", "W S or up down\nA D or left right\nQ E\ndrag, scroll\nBackspace")


class Keys:
    """Which way the held keys push. Without key-hold (not Mac or Windows, or macOS won't tell), each key release is one short step."""
    def __init__(self, held):
        self.held, self.works, self.until, self.nudge = held, False, 0.0, np.zeros(3)

    def released(self, code):
        for (_, k), way in KEYS.items():
            if k == code and not self.works:
                self.until, self.nudge = time.time() + 0.4, np.array(way, float)

    def way(self):
        w = sum((np.array(way, float) for (k, _), way in KEYS.items() if self.held and self.held(k)), np.zeros(3))
        self.works = self.works or bool(w.any())
        if not self.works and time.time() < self.until:
            w = self.nudge
        return np.clip(w, -1, 1) * SPEED


def free_letters():
    """Takes the letter keys away from the viewer's display switches (W is wireframe, A draws a skeleton), which would blink with
    every step. The viewer reads its shortcuts from two tables in the MuJoCo library when it opens. True if they were cleared."""
    import ctypes
    try:
        folder = Path(mujoco.__file__).parent
        found = sorted(folder.rglob("libmujoco*")) + [folder / "mujoco.dll"]      # the second is its name on Windows
        lib = ctypes.CDLL(str(next(f for f in found if f.is_file() and f.suffix != ".a")))
        for name, n in (("mjVISSTRING", int(mujoco.mjtVisFlag.mjNVISFLAG)), ("mjRNDSTRING", int(mujoco.mjtRndFlag.mjNRNDFLAG))):
            table = (ctypes.c_char_p * 3 * n).in_dll(lib, name)      # name, on by default, shortcut
            if any(len(row[2] or b"") > 1 or row[1] not in (b"0", b"1") for row in table):
                return False                                       # not the layout we know: leave it alone
            for row in table:
                row[2] = b""
        return True
    except (OSError, ValueError, StopIteration, AttributeError):
        return False


def clear_view(g, elevation=-28, distance=4.2):
    """The camera angle (degrees) with the least furniture between it and Pioneer, from behind if that is as good."""
    m, d = g.m, g.d
    x, y, yaw = g.at
    group = np.array([0, 1, 1, 0, 0, 0], np.uint8)
    see_through = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("wall_")]
    kept = m.geom_group[see_through].copy(); m.geom_group[see_through] = 5
    mine, best = m.body("pioneer").id, None
    hit = np.zeros(1, np.int32)
    for off in range(-180, 180, 15):
        az, el = math.radians(math.degrees(yaw) - 25 + off), math.radians(elevation)
        back = -np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])     # towards the camera
        across, blocked = np.array([-math.sin(az), math.cos(az), 0]), 0
        for z in (0.3, 0.9, 1.5):
            for w in (-0.5, 0, 0.5):
                t = mujoco.mj_ray(m, d, np.array([x, y, z]) + across * w, back, group, 1, mine, hit)
                blocked += 0 <= t < distance
        score = blocked + abs(off) / 90
        if best is None or score < best[0]:
            best = (score, math.degrees(az))
    m.geom_group[see_through] = kept
    return best[1]


class Walls:
    """Hides the walls between the camera and Pioneer; the far ones stay."""
    def __init__(self, m):
        self.m = m
        self.ids = np.array([i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("wall_")], int)

    def update(self, d, at, azimuth):
        if len(self.ids):
            a = math.radians(azimuth)
            near = (d.geom_xpos[self.ids, :2] - at) @ [-math.cos(a), -math.sin(a)] > 0
            self.m.geom_rgba[self.ids, 3] = np.where(near, 0.0, 0.5)


def listen(stream):
    """Orders arriving on a stream, one JSON object a line, without waiting for them."""
    got = queue.Queue()

    def run():
        for line in stream:
            try:
                o = json.loads(line)
                if "go" in o:
                    o["go"] = [float(v) for v in o["go"]]
                    if len(o["go"]) != 3 or not np.isfinite(o["go"]).all():
                        continue
                got.put(o)
            except (ValueError, TypeError):
                pass
    threading.Thread(target=run, daemon=True).start()
    return got


def play(g, seconds=0, held=None, orders=None):
    import mujoco.viewer
    guide, told = g.guide, "idle"
    keys, walls = Keys(held or key_poller()), Walls(g.m)
    free_letters()
    with mujoco.viewer.launch_passive(g.m, g.d, key_callback=keys.released, show_left_ui=False, show_right_ui=False) as v:
        with v.lock():
            options(v.opt)
            x, y, _ = g.at
            v.cam.lookat[:] = [x, y, 0.9]; v.cam.distance = 4.2; v.cam.azimuth = clear_view(g); v.cam.elevation = -28
        v.set_texts((None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, *HELP))
        v.sync()
        looks = [(o, k, np.array(getattr(o, k)).copy()) for o, k in ((v.opt, "flags"), (v.user_scn, "flags"), (v.opt, "geomgroup"))]
        frame, label = v.opt.frame, v.opt.label
        print("ready", flush=True)
        t0 = last = time.time()
        while v.is_running() and (not seconds or time.time() - t0 < seconds):
            now = time.time(); dt = min(0.05, max(1 / 120, now - last)); last = now
            fwd, side, turn = keys.way()
            while orders and not orders.empty():
                o = orders.get()
                guide.to(o["go"], str(o.get("name", ""))) if "go" in o else guide.stop()
                told = None                                      # say so even if it's the same word again
            if fwd or side or turn:
                guide.stop()
            elif guide.state == "walking":
                with v.lock():
                    fwd, side, turn = guide.way(dt)
            if guide.state != told:
                told = guide.state
                print("go " + json.dumps({"state": told, "name": guide.name}), flush=True)
            with v.lock():
                g.step(fwd, side, turn, dt)
                v.user_scn.ngeom = 0
                guide.draw(v.user_scn)
                if fwd or side or turn:                          # follows Pioneer; the angle stays yours
                    v.cam.lookat[:2] += (np.array(g.at[:2]) - v.cam.lookat[:2]) * (1 - math.exp(-dt / 0.25))
                walls.update(g.d, g.at[:2], v.cam.azimuth)
                for o, k, was in looks:                          # if free_letters couldn't: undo what the letters switched
                    getattr(o, k)[:] = was
                v.opt.frame, v.opt.label = frame, label
            v.sync()
            time.sleep(max(0, 1 / 60 - (time.time() - now)))


def film(g, path, seconds, fps=30, go=None):
    import cv2
    r = mujoco.Renderer(g.m, 720, 1280, max_geom=20000)
    opt = mujoco.MjvOption(); options(opt)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    cam = mujoco.MjvCamera(); cam.distance = 4.2; cam.elevation = -28; cam.azimuth = clear_view(g)
    walls = Walls(g.m)
    if go:
        g.guide.to(go)
    for _ in range(int(seconds * fps)):
        g.step(*(g.guide.way(1 / fps) if go else (0.7, 0, 0)), 1 / fps)
        cam.lookat[:] = [*g.at[:2], 0.8]
        walls.update(g.d, g.at[:2], cam.azimuth)
        r.update_scene(g.d, camera=cam, scene_option=opt)
        g.guide.draw(r.scene)
        out.write(r.render()[..., ::-1])
    out.release()
    print(f"wrote {path}" + (f" ({g.guide.state})" if go else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_dir"); ap.add_argument("--robot", type=Path, default=ROBOT)
    ap.add_argument("--force", type=float, default=150.0, help="hardest it can push (N)")
    ap.add_argument("--at", nargs=3, type=float, metavar=("X", "Y", "YAW"), help="start here (metres, degrees)")
    ap.add_argument("--go", nargs=3, type=float, metavar=("X", "Y", "Z"), help="with --film: walk to this point")
    ap.add_argument("--orders", action="store_true", help="take places to go to from stdin")
    ap.add_argument("--film", type=Path); ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    g = Game(a.scene_dir, a.robot, a.force, (a.at[0], a.at[1], math.radians(a.at[2])) if a.at else None)
    print(f"{len(g.free)} things to push; Pioneer at ({g.at[0]:.2f}, {g.at[1]:.2f})", flush=True)
    if a.film:
        film(g, a.film, a.seconds or (15 if a.go else 6), go=a.go)
    else:
        play(g, a.seconds, orders=listen(sys.stdin) if a.orders else None)


if __name__ == "__main__":
    main()
