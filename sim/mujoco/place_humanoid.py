"""Put the Pioneer humanoid in a built scene and slide it around (x, y, yaw only: it does not walk or fall).

    mjpython place_humanoid.py <scene_dir> --drive                    # arrow keys move it, , and . strafe; viewer is a free camera
    python   place_humanoid.py <scene_dir> --x 1 --y 2 --yaw 90 --render shot.png
    python   place_humanoid.py <scene_dir> --tour 4 --out run1         # planned walk between 4 random spots, chase-camera frames + mp4

The humanoid is merged in from a MJCF you point it at (--humanoid, or $PIONEER_HUMANOID_XML; the WATO repo's whole-body model) (meshes only; its actuators, loop constraints, lights and
floor are left out). It stays frozen in the model's default pose on three joints (slide x, slide y, hinge yaw), and only
mj_forward is called, so there is no physics. In --drive and --tour it is kept off the scan's obstacles using the occupancy
map (turn that off with --no-block).
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from walk_camera import inflate, key_poller, load_free_map, plan_tour, save_png  # noqa: E402

DEFAULT_HUMANOID = os.environ.get("PIONEER_HUMANOID_XML")        # path to a humanoid MJCF, e.g. pioneer_humanoid/assets/pioneer_whole_body_humanoid/pioneer_whole_body_humanoid.xml


def build(D, humanoid_xml):
    """Scene + humanoid in one model. Returns (model, data)."""
    hdir = os.path.dirname(os.path.abspath(humanoid_xml))
    hroot = ET.parse(humanoid_xml).getroot()
    assets = []
    for c in hroot.find("asset"):
        if c.tag == "texture" or c.get("name") == "floor":                     # skybox / checker floor: not wanted
            continue
        if c.tag == "mesh":
            c.set("file", os.path.join(hdir, c.get("file")))
        assets.append(ET.tostring(c, encoding="unicode"))
    body = ['<body name="humanoid" pos="0 0 0"><joint name="hum_x" type="slide" axis="1 0 0" damping="0"/>'
            '<joint name="hum_y" type="slide" axis="0 1 0" damping="0"/><joint name="hum_yaw" type="hinge" axis="0 0 1" damping="0"/>'
            '<inertial pos="0 0 0.5" mass="1" diaginertia="0.1 0.1 0.1"/>']
    for c in hroot.find("worldbody"):
        if c.tag == "light" or c.get("name") == "floor":
            continue
        if c.tag == "geom" and c.get("type") != "mesh":                        # world-level collision box: visual only here
            c.set("contype", "0"); c.set("conaffinity", "0")
        body.append(ET.tostring(c, encoding="unicode"))
    body.append("</body>")
    src = Path(f"{D}/scene.xml").read_text()
    src = src.replace("</asset>", "".join(assets) + "</asset>", 1).replace("</worldbody>", "".join(body) + "</worldbody>", 1)
    tmp = f"{D}/_humanoid.xml"
    Path(tmp).write_text(src)
    try:
        m = mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)
    hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "humanoid")
    for g in range(m.ngeom):                                                   # nothing of the humanoid collides (no physics anyway)
        b = m.geom_bodyid[g]
        while b != 0 and b != hid:
            b = m.body_parentid[b]
        if b == hid:
            m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
    return m, mujoco.MjData(m)


FACING = np.pi / 2   # the model faces -y in its own frame (its left foot is at +x); +90 deg makes yaw 0 face +x like the camera walker


class Placer:
    def __init__(self, m, d, D, radius, block):
        self.m, self.d = m, d
        self.qx, self.qy, self.qw = (m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ("hum_x", "hum_y", "hum_yaw"))
        self.ok = None
        fm = load_free_map(D, os.path.normpath(os.path.join(D, "..", "..", "robot")))
        self.fm = fm
        if fm is not None and block:
            self.ok, self.org, self.res = inflate(*fm, radius)

    def clear(self, x, y):
        if self.ok is None:
            return True
        i, j = int((x - self.org[0]) / self.res), int((y - self.org[1]) / self.res)
        return 0 <= i < self.ok.shape[0] and 0 <= j < self.ok.shape[1] and bool(self.ok[i, j])

    def set(self, x, y, yaw):
        self.d.qpos[self.qx], self.d.qpos[self.qy], self.d.qpos[self.qw] = x, y, yaw + FACING
        mujoco.mj_forward(self.m, self.d)

    @property
    def pose(self):
        return self.d.qpos[self.qx], self.d.qpos[self.qy], self.d.qpos[self.qw] - FACING

    def move(self, dx, dy, dyaw):
        """Try the move; slide along obstacles by trying each axis on its own."""
        x, y, yaw = self.pose
        for nx, ny in ((x + dx, y + dy), (x + dx, y), (x, y + dy)):
            if self.clear(nx, ny):
                x, y = nx, ny
                break
        self.set(x, y, yaw + dyaw)

    def start(self):
        if self.fm is None:
            return 0.0, 0.0
        c = np.argwhere(self.ok if self.ok is not None else self.fm[0])
        mid = np.argwhere(self.fm[0]).mean(0)
        ij = c[np.argmin(np.linalg.norm(c - mid, axis=1))]
        org, res = (self.org, self.res) if self.ok is not None else (self.fm[1], self.fm[2])
        return org[0] + (ij[0] + 0.5) * res, org[1] + (ij[1] + 0.5) * res


def chase_cam(x, y, yaw, dist=4.5, el=-62):                                   # high enough to look over the 2.4+ m walls
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [x, y, 0.9]; cam.distance = dist; cam.elevation = el; cam.azimuth = np.degrees(yaw) + 25
    return cam


def scene_opt():
    opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1; opt.geomgroup[2] = 1
    return opt


def render_still(pl, a):
    r = mujoco.Renderer(pl.m, a.height_px, a.width_px, max_geom=20000)
    r.update_scene(pl.d, camera=chase_cam(*pl.pose), scene_option=scene_opt()); save_png(a.render, r.render())
    print(f"saved {a.render}")


def drive(pl, a):
    import mujoco.viewer
    held = key_poller()
    if held is None:
        sys.exit("--drive needs macOS key polling; use --render or --tour instead")
    with mujoco.viewer.launch_passive(pl.m, pl.d) as v:
        v.opt.geomgroup[1] = 1; v.opt.geomgroup[2] = 1; v.opt.geomgroup[3] = 0
        v.cam.lookat[:] = [*pl.pose[:2], 0.9]; v.cam.distance = 5; v.cam.elevation = -30
        print("hold UP/DOWN to walk, LEFT/RIGHT to turn, , and . to strafe; drag the mouse to orbit; close the window to quit")
        dt = 0.01
        while v.is_running():
            t0 = time.time()
            x, y, yaw = pl.pose
            fwd = (held(126) - held(125)) * a.speed; strafe = (held(43) - held(47)) * a.speed * 0.7; turn = (held(123) - held(124)) * a.turn_speed
            if fwd or strafe or turn:
                pl.move((fwd * np.cos(yaw) - strafe * np.sin(yaw)) * dt, (fwd * np.sin(yaw) + strafe * np.cos(yaw)) * dt, turn * dt)
                v.cam.lookat[:] = [*pl.pose[:2], 0.9]
            v.sync()
            time.sleep(max(0, dt - (time.time() - t0)))


def tour(pl, a):
    os.makedirs(f"{a.out}/frames", exist_ok=True)
    x, y, yaw = pl.pose
    wps = plan_tour(a.scene_dir, os.path.normpath(os.path.join(a.scene_dir, "..", "..", "robot")), (x, y), a.tour, a.radius, a.seed)
    r = mujoco.Renderer(pl.m, a.height_px, a.width_px, max_geom=20000)
    opt, dt, n, poses = scene_opt(), 1.0 / a.fps, 0, []
    for tx, ty in wps:
        while np.hypot(tx - pl.pose[0], ty - pl.pose[1]) > 0.1 and n < a.max_frames:
            x, y, yaw = pl.pose
            err = (np.arctan2(ty - y, tx - x) - yaw + np.pi) % (2 * np.pi) - np.pi
            turn = float(np.clip(2.0 * err, -1.5, 1.5)); fwd = a.speed if abs(err) < 0.6 else 0.0
            pl.set(x + fwd * dt * np.cos(yaw), y + fwd * dt * np.sin(yaw), yaw + turn * dt)
            r.update_scene(pl.d, camera=chase_cam(*pl.pose), scene_option=opt); save_png(f"{a.out}/frames/{n:05d}.png", r.render())
            poses.append(f"{n * dt:.3f} {pl.pose[0]:.4f} {pl.pose[1]:.4f} {pl.pose[2]:.4f}"); n += 1
    Path(f"{a.out}/poses_xyyaw.txt").write_text("\n".join(poses) + "\n")
    print(f"wrote {n} frames to {a.out}/frames, poses in poses_xyyaw.txt (t x y yaw)")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{a.out}/frames/%05d.png",
                        "-pix_fmt", "yuv420p", f"{a.out}/run.mp4"], check=False)
        print(f"video: {a.out}/run.mp4")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_dir"); ap.add_argument("--humanoid", default=DEFAULT_HUMANOID, help="humanoid MJCF (default: $PIONEER_HUMANOID_XML)")
    ap.add_argument("--drive", action="store_true"); ap.add_argument("--render", help="save a still of the humanoid to this png")
    ap.add_argument("--tour", type=int); ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--x", type=float); ap.add_argument("--y", type=float); ap.add_argument("--yaw", type=float, default=0.0, help="degrees")
    ap.add_argument("--turn-speed", type=float, default=3.0, help="rad/s when turning with the arrow keys")
    ap.add_argument("--speed", type=float, default=1.0, help="m/s"); ap.add_argument("--radius", type=float, default=0.35,
                    help="keep-out margin from obstacles (m)")
    ap.add_argument("--no-block", action="store_true", help="let it move through obstacles")
    ap.add_argument("--fps", type=float, default=10.0); ap.add_argument("--max-frames", type=int, default=1500)
    ap.add_argument("--width-px", type=int, default=960); ap.add_argument("--height-px", type=int, default=720)
    a = ap.parse_args()
    a.scene_dir = a.scene_dir.rstrip("/")
    if not a.humanoid or not os.path.exists(a.humanoid):
        sys.exit("give the humanoid MJCF with --humanoid <file.xml> (or set PIONEER_HUMANOID_XML); the WATonomous pioneer_humanoid repo has "
                 "assets/pioneer_whole_body_humanoid/pioneer_whole_body_humanoid.xml")
    m, d = build(a.scene_dir, a.humanoid)
    pl = Placer(m, d, a.scene_dir, a.radius, not a.no_block)
    x, y = (a.x, a.y) if a.x is not None and a.y is not None else pl.start()
    pl.set(x, y, np.radians(a.yaw))
    top = max(d.geom_xpos[g][2] + m.geom_rbound[g] for g in range(m.ngeom) if m.geom_group[g] == 1 and m.geom_bodyid[g] != 0)
    print(f"humanoid at ({x:.2f}, {y:.2f}), yaw {a.yaw:.0f} deg; its highest mesh reaches about {top:.2f} m (upper bound)")
    if a.render:
        render_still(pl, a)
    if a.tour:
        if not a.out:
            sys.exit("--tour needs --out <dir>")
        tour(pl, a)
    if a.drive:
        drive(pl, a)


if __name__ == "__main__":
    main()
