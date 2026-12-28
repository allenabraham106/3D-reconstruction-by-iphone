"""A head-height camera that walks around a built scene (collides with walls and furniture).

    mjpython walk_camera.py <scene_dir> --drive                       # keyboard: arrow keys walk/turn, , and . strafe
    python   walk_camera.py <scene_dir> --waypoints "1,2;3,2;3,-1" --out run1   # scripted walk, saves frames + depth + poses
    python   walk_camera.py <scene_dir> --tour 5 --seconds 120 --out run1                    # planned walk between 5 random walkable spots
    python   walk_camera.py <scene_dir> --out run1 --seconds 20 --forward 0.6    # no waypoints: walks forward and turns at obstacles

The walker is a capsule on three joints (slide x, slide y, hinge yaw) with a camera "head" at --height metres.
Collision hulls (group 3) and walls stop it; things lower than 15 cm pass under the capsule.

--out <dir> writes: frames/00000.png ..., depth/00000.npy (float16 metres), poses_tum.txt (camera pose in the world,
timestamp x y z qx qy qz qw; MuJoCo cameras look along -z, so rotate to your convention), run.mp4 if ffmpeg is installed.
Scripted runs render with mujoco.Renderer (offscreen OpenGL); --drive only shows the head camera view in the viewer.
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_info import scene_info  # noqa: E402


def save_png(path, img):
    img = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8); h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    def chunk(t, data): return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 4)) + chunk(b"IEND", b""))


def walker_xml(args):
    h = args.height
    return (f'<body name="walker" pos="0 0 0">'
            f'<joint name="wx" type="slide" axis="1 0 0" damping="0"/><joint name="wy" type="slide" axis="0 1 0" damping="0"/>'
            f'<joint name="wyaw" type="hinge" axis="0 0 1" damping="0"/>'
            f'<geom name="walker_body" type="capsule" fromto="0 0 {0.15 + args.radius:.3f} 0 0 {h - 0.1:.3f}" size="{args.radius}" mass="60" group="4" rgba="0 0.6 1 1"/>'
            f'<camera name="head" pos="0 0 {h}" xyaxes="0 -1 0 0 0 1" fovy="{args.fov}"/></body>')


def load(D, args):
    src = Path(f"{D}/scene.xml").read_text()
    tmp = f"{D}/_walk.xml"
    Path(tmp).write_text(src.replace("</worldbody>", walker_xml(args) + "</worldbody>"))
    try:
        m = mujoco.MjModel.from_xml_path(tmp)
    finally:
        os.remove(tmp)
    return m, mujoco.MjData(m)


def place(m, d, x, y, yaw):
    d.qpos[0], d.qpos[1], d.qpos[2] = x, y, yaw
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def free_start(m, d, D, args):
    """First collision-free spot near the middle of the footprint (spiral search)."""
    cx, cy, ext, inside, _ = scene_info(D)
    fm = load_free_map(D, args.map)
    if fm is not None:                                              # nearest walkable cell to the middle of the walkable area
        ok, org, res = inflate(*fm, args.radius + 0.15); c = np.argwhere(ok); mid = np.argwhere(fm[0]).mean(0)
        for ij in c[np.argsort(np.linalg.norm(c - mid, axis=1))][:400]:
            x, y = org[0] + (ij[0] + 0.5) * res, org[1] + (ij[1] + 0.5) * res
            place(m, d, x, y, 0.0)
            if d.ncon == 0:
                return x, y
    for r in np.arange(0, ext / 2, 0.2):
        for a in np.linspace(0, 2 * np.pi, max(1, int(8 * r / 0.2)), endpoint=False):
            x, y = cx + r * np.cos(a), cy + r * np.sin(a)
            if not inside((x, y)):
                continue
            place(m, d, x, y, 0.0)
            if d.ncon == 0:
                return x, y
    raise SystemExit("no collision-free start found; give --start x y")


def load_free_map(D, robot_dir):
    """Walkable grid from the scan's occupancy map, in scene metres: returns (free[ix,iy], origin_xy, cell_m) or None."""
    pgm = os.path.join(robot_dir, "occupancy_with_inferred.pgm"); yml = pgm.replace(".pgm", ".yaml")
    if not (os.path.exists(pgm) and os.path.exists(f"{D}/footprint.npz")):
        return None
    raw = Path(pgm).read_bytes(); toks, i = [], 0
    while len(toks) < 4:                                            # P5 header: magic, width, height, maxval (skip comments)
        while raw[i:i + 1].isspace(): i += 1
        if raw[i:i + 1] == b"#":
            while raw[i:i + 1] != b"\n": i += 1
            continue
        j = i
        while not raw[j:j + 1].isspace(): j += 1
        toks.append(raw[i:j]); i = j
    w, h = int(toks[1]), int(toks[2]); img = np.frombuffer(raw, np.uint8, offset=i + 1).reshape(h, w)
    free = (img[::-1].T >= 250)
    fp = np.load(f"{D}/footprint.npz")                              # origin and res already in scene metres
    return free & fp["env"][:free.shape[0], :free.shape[1]] if fp["env"].shape == free.shape else free, fp["origin"], float(fp["res"])


def inflate(free, org, res, margin):
    """Cells whose whole neighbourhood of radius `margin` is walkable (unknown counts as blocked)."""
    r = int(np.ceil(margin / res)); blocked = ~free
    ok = ~blocked.copy(); pad = np.pad(blocked, r)
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                ok &= ~pad[r + dx:r + dx + free.shape[0], r + dy:r + dy + free.shape[1]]
    return ok, org, res


def plan_tour(D, robot_dir, start, n_goals, margin, seed=0):
    """A* between random walkable goals on the scan's free grid (obstacles inflated by `margin`). Returns waypoint list."""
    import heapq
    fm = load_free_map(D, robot_dir)
    if fm is None:
        raise SystemExit(f"--tour needs the scan's occupancy map: pass --map <robot_dir> (looked in {robot_dir})")
    ok, org, res = inflate(*fm, margin)
    to_ij = lambda x, y: (int((x - org[0]) / res), int((y - org[1]) / res))
    to_xy = lambda i, j: (org[0] + (i + 0.5) * res, org[1] + (j + 0.5) * res)
    cells = np.argwhere(ok)
    if len(cells) == 0:
        raise SystemExit("no clear walkable cells after inflating obstacles; lower --radius")

    def astar(a, b):
        q = [(0, a)]; g = {a: 0}; came = {}
        while q:
            _, u = heapq.heappop(q)
            if u == b:
                path = [u]
                while u in came: u = came[u]; path.append(u)
                return path[::-1]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0: continue
                    v = (u[0] + dx, u[1] + dy)
                    if not (0 <= v[0] < ok.shape[0] and 0 <= v[1] < ok.shape[1]) or not ok[v]: continue
                    c = g[u] + (1.414 if dx and dy else 1.0)
                    if c < g.get(v, 1e9):
                        g[v] = c; came[v] = u; heapq.heappush(q, (c + np.hypot(b[0] - v[0], b[1] - v[1]), v))
        return None

    rng = np.random.default_rng(seed)
    cur = tuple(cells[np.argmin(np.linalg.norm(np.array(cells) - np.array(to_ij(*start)), axis=1))])
    wps = []
    for _ in range(n_goals):
        goal = tuple(cells[rng.integers(len(cells))])
        path = astar(cur, goal)
        if path is None:
            continue
        wps += [to_xy(*p) for p in path[::max(1, int(0.2 / res))]] + [to_xy(*goal)]
        cur = goal
    return wps


class Walker:
    """Velocity-commanded base: set joint velocities each step, contacts do the rest."""
    def __init__(self, m, d):
        self.m, self.d = m, d

    def command(self, fwd, strafe, turn):
        yaw = self.d.qpos[2]
        self.d.qvel[0] = fwd * np.cos(yaw) - strafe * np.sin(yaw)
        self.d.qvel[1] = fwd * np.sin(yaw) + strafe * np.cos(yaw)
        self.d.qvel[2] = turn
        mujoco.mj_step(self.m, self.d)


# macOS key code -> Windows virtual key: up, down, left, right, comma, period, W, S, A, D, Q, E
WINDOWS_KEYS = {126: 0x26, 125: 0x28, 123: 0x25, 124: 0x27, 43: 0xBC, 47: 0xBE,
                13: 0x57, 1: 0x53, 0: 0x41, 2: 0x44, 12: 0x51, 14: 0x45}


def key_poller():
    """Real 'is this key held right now' on macOS (CoreGraphics) and Windows (user32), via ctypes, nothing to install; None
    elsewhere. The viewer's own key callback only fires on key release, so holding a key can't be seen through it.
    Takes macOS key codes on both."""
    try:
        import ctypes
        if sys.platform == "win32":
            user = ctypes.windll.user32

            def held(code):
                owner = ctypes.c_ulong()
                user.GetWindowThreadProcessId(ctypes.c_void_p(user.GetForegroundWindow()), ctypes.byref(owner))
                # only while our window is in front, so typing elsewhere doesn't walk the robot
                return owner.value == os.getpid() and bool(user.GetAsyncKeyState(WINDOWS_KEYS.get(code, 0)) & 0x8000)

            user.GetForegroundWindow.restype = ctypes.c_void_p
            return held
        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGEventSourceKeyState.restype = ctypes.c_bool; cg.CGEventSourceKeyState.argtypes = [ctypes.c_int32, ctypes.c_uint16]
        return lambda code: bool(cg.CGEventSourceKeyState(1, code))
    except Exception:
        return None


def drive(m, d, args):
    import mujoco.viewer
    held = key_poller()
    # macOS key codes: up 126, down 125, left 123, right 124, comma 43, period 47. Arrow keys only (letters are viewer shortcuts: W = wireframe ...)
    cmd = {"t": 0.0, "fwd": 0.0, "strafe": 0.0, "turn": 0.0}
    glfw_keys = {265: (1, 0, 0), 264: (-1, 0, 0), 263: (0, 0, 1), 262: (0, 0, -1), 44: (0, 1, 0), 46: (0, -1, 0)}

    def on_key(code):                                               # fallback when key state can't be polled: one nudge per key release
        if code in glfw_keys:
            f, s_, t = glfw_keys[code]
            cmd.update(t=time.time() + 0.3, fwd=f * args.forward, strafe=s_ * args.forward * 0.7, turn=t * 1.2)

    w = Walker(m, d)
    with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as v:
        v.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED; v.cam.fixedcamid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head")
        v.opt.geomgroup[2] = 1; v.opt.geomgroup[3] = 0
        print("hold UP/DOWN to walk, LEFT/RIGHT to turn, , and . to strafe; close the window to quit"
              + ("" if held else "  (key-hold not available here: each key release gives one short step)"))
        while v.is_running():
            t0 = time.time()
            if held:
                fwd = (held(126) - held(125)) * args.forward; turn = (held(123) - held(124)) * 1.2; strafe = (held(43) - held(47)) * args.forward * 0.7
            else:
                on = time.time() < cmd["t"]; fwd, strafe, turn = (cmd["fwd"], cmd["strafe"], cmd["turn"]) if on else (0, 0, 0)
            w.command(fwd, strafe, turn)
            v.sync()
            time.sleep(max(0, m.opt.timestep - (time.time() - t0)))


def scripted(m, d, D, args):
    out = args.out; os.makedirs(f"{out}/frames", exist_ok=True); os.makedirs(f"{out}/depth", exist_ok=True)
    cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head")
    r = mujoco.Renderer(m, args.height_px, args.width_px, max_geom=20000)
    w = Walker(m, d)
    wps = [tuple(float(c) for c in p.split(",")) for p in args.waypoints.split(";")] if args.waypoints else []
    if args.tour:
        wps = plan_tour(D, args.map, (d.qpos[0], d.qpos[1]), args.tour, args.radius + 0.15, args.seed)
        print(f"planned tour: {len(wps)} waypoints")
    steps_per = max(1, int(round(1.0 / args.fps / m.opt.timestep)))
    poses, n, t_sim, k = [], 0, 0.0, 0
    stuck_ref, stuck_t = np.array(d.qpos[:2]), 0.0
    log = []

    def shoot():
        nonlocal n
        r.update_scene(d, camera=cam_id); rgb = r.render()
        r.enable_depth_rendering(); r.update_scene(d, camera=cam_id); dep = r.render(); r.disable_depth_rendering()
        save_png(f"{out}/frames/{n:05d}.png", rgb); np.save(f"{out}/depth/{n:05d}.npy", dep.astype(np.float16))
        R = d.cam_xmat[cam_id].reshape(3, 3); p = d.cam_xpos[cam_id]
        q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten())                    # w x y z
        poses.append(f"{t_sim:.4f} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f} {q[0]:.6f}")
        n += 1

    while t_sim < args.seconds and (not wps or k < len(wps)):
        if wps:
            tx, ty = wps[k]
            dx, dy = tx - d.qpos[0], ty - d.qpos[1]
            if np.hypot(dx, dy) < (0.15 if args.tour else 0.25):
                log.append(f"reached waypoint {k} at t={t_sim:.1f}s"); k += 1; continue
            err = (np.arctan2(dy, dx) - d.qpos[2] + np.pi) % (2 * np.pi) - np.pi
            turn = float(np.clip(2.0 * err, -1.5, 1.5)); fwd = args.forward if abs(err) < 0.5 else 0.0
        else:                                                                    # explore: walk forward, turn away when blocked
            fwd, turn = args.forward, 0.0
        for _ in range(steps_per):
            w.command(fwd, 0.0, turn)
        t_sim += steps_per * m.opt.timestep
        if t_sim - stuck_t > 0.5:                                                # every 0.5 s: did we actually move?
            moved = np.linalg.norm(d.qpos[:2] - stuck_ref)
            if wps and moved < 0.03 and fwd > 0:
                log.append(f"stuck on the way to waypoint {k} at t={t_sim:.1f}s ({d.qpos[0]:.2f},{d.qpos[1]:.2f}); skipping it"); k += 1
            elif not wps and moved < 0.05:                                       # blocked: turn a random amount
                tt = np.random.uniform(0.6, 2.0) * np.random.choice([-1, 1])
                for _ in range(int(abs(tt) / m.opt.timestep)):
                    w.command(0.0, 0.0, 1.5 * np.sign(tt))
                t_sim += abs(tt)
            stuck_ref, stuck_t = np.array(d.qpos[:2]), t_sim
        shoot()
    Path(f"{out}/poses_tum.txt").write_text("\n".join(poses) + "\n")
    print("\n".join(log)); print(f"wrote {n} frames ({args.width_px}x{args.height_px} @ {args.fps} Hz) to {out}/")
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", f"{out}/frames/%05d.png",
                        "-pix_fmt", "yuv420p", f"{out}/run.mp4"], check=False)
        print(f"video: {out}/run.mp4")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_dir"); ap.add_argument("--drive", action="store_true")
    ap.add_argument("--waypoints", help='"x,y;x,y;..." in scene metres'); ap.add_argument("--start", nargs=2, type=float)
    ap.add_argument("--tour", type=int, help="walk between N random walkable spots, planned (A*) on the scan's free-space map")
    ap.add_argument("--map", help="robot/ dir of the scan (occupancy_with_inferred.pgm); default <scene_dir>/../../robot"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out"); ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--forward", type=float, default=0.8, help="walking speed m/s")
    ap.add_argument("--height", type=float, default=1.5, help="camera height m"); ap.add_argument("--radius", type=float, default=0.2)
    ap.add_argument("--fov", type=float, default=70.0); ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--width-px", type=int, default=640); ap.add_argument("--height-px", type=int, default=480)
    a = ap.parse_args()
    D = a.scene_dir.rstrip("/")
    a.map = a.map or os.path.normpath(os.path.join(D, "..", "..", "robot"))
    m, d = load(D, a)
    x, y = a.start if a.start else free_start(m, d, D, a)
    place(m, d, x, y, 0.0)
    print(f"start ({x:.2f}, {y:.2f}), camera height {a.height} m")
    if a.drive:
        drive(m, d, a)
    else:
        if not a.out:
            sys.exit("scripted runs need --out <dir>")
        scripted(m, d, D, a)


if __name__ == "__main__":
    main()
