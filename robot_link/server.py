#!/usr/bin/env python3
"""Robot link server: the bridge between the Pioneer Home app and the robot.

Run it on the robot's computer (or a laptop next to it):

    python -m robot_link.server --maps out --camera realsense            # robot with a D455
    python -m robot_link.server --maps out --camera ros:/camera/color/image_raw --ros
    python -m robot_link.server --maps out                                # phone-only testing

The app connects to http://<robot>:8770 and can:

    GET  /status                 robot name, active map, camera, last poses, build progress
    GET  /maps                   maps that are ready (out/<name>/robot/memory.npz or reloc_map.npz)
    POST /maps/activate?name=X   switch the active map
    GET  /map/info               occupancy grid size / resolution / origin (nav2 conventions)
    GET  /map/occupancy.png      the nav2 floor map (?style=mono for the app's paper look)
    GET  /map/topdown.png        photo-like top-down view of the scan, aligned with the grid
    GET  /map/cloud.ply          the coloured 3D scan for the app's 3D map (walls cut at 1.4 m, <= 400k points)
    GET  /map/path.json          the scan route: keyframe camera positions in order, and where each one looked
    GET  /map/splat              the photoreal view (.splat, map frame), if robot_link.splat added one; /status
                                 lists it as "splat": {id, bytes}, null when there is none
    GET  /map/occluder           the scan's surfaces, simplified: hides the robot behind furniture in the photo view
    GET  /camera/stream          live view from the robot's camera (MJPEG, ~10 fps, <= 960 px wide)
    GET  /camera/snapshot.jpg    one frame from the robot's camera
    GET  /robot/model            this robot's 3D model for the app (from --robot-urdf / --robot-model);
                                 404 if none, and the app shows its built-in Pioneer
    POST /localize?source=robot  grab a frame from the robot camera and localize it
    POST /localize?source=phone  body = JPEG, headers X-Fx X-Fy X-Cx X-Cy: localize the phone
         &x=&y=[&z=&yaw=]        optional pose prior in the map frame (e.g. from odometry); without
                                 one, a fix from the same source in the last 30 s is the prior
    POST /upload                 body = zipped Pioneer Home capture, header X-Capture-Name:
                                 runs run.py --arkit, builds the relocalization map, then trains the photo
                                 view (robot_link.photo; --no-photo to skip); /status "job" has each step's progress
    POST /photo?map=X            make the photo view of a map that has none, or carry on with it
    (a phone that follows itself sends X-Follow, where it thinks it is: kept with the fix in
                                 out/<map>/robot/follow.jsonl, to see afterwards who was wrong)
    GET  /scans                  every map with what it has, and the address to type into the app

Any humanoid works: pass --robot-urdf (plus --robot-forward if it doesn't face +x, as REP-103
robots do) and the app draws that robot, with its name, instead of the Pioneer:

    python -m robot_link.server --maps out --robot-urdf ~/my_robot/urdf/robot.urdf --name "Atlas"

Every pose is in the robot map frame: metres, Z up, floor at Z = 0, the same frame as
robot/occupancy.yaml. With --ros, robot poses are published as /initialpose
(geometry_msgs/PoseWithCovarianceStamped, frame "map"), which nav2's AMCL and most SLAM
stacks accept to start (or re-start) in a known map, plus /pioneer_home/camera_pose.
"""
from __future__ import annotations

import os

# macOS: PyTorch and pycolmap / OpenCV each bundle libomp, and loading both aborts with
# "OMP: Error #15". Allowing the duplicate is the standard workaround; must be set before
# any of them is imported.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import argparse
import atexit
import hashlib
import json
import math
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from .localize import Localizer, Pose
from .robots import BUILTIN, Robots

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from receive_server import safe_extract  # noqa: E402

SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


# ----------------------------------------------------------------------------- cameras

class Camera:
    """Something that returns (BGR image, 3x3 K)."""
    description = "none"

    def grab(self) -> tuple[np.ndarray, np.ndarray]:
        raise RuntimeError("this robot link has no camera configured (start it with --camera)")


class FileCamera(Camera):
    """For testing: always returns the same image."""
    def __init__(self, path: str, K: np.ndarray):
        self.path, self.K = path, K
        self.description = f"file {Path(path).name}"

    def grab(self):
        img = cv2.imread(self.path)
        if img is None:
            raise RuntimeError(f"cannot read {self.path}")
        return img, self.K


class RealSenseCamera(Camera):
    """Intel RealSense (the Pioneer humanoid's D455) colour stream via pyrealsense2."""
    def __init__(self, width=1280, height=720, fps=30):
        import pyrealsense2 as rs
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        prof = self.pipe.start(cfg)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        self.description = f"RealSense {width}x{height}"
        for _ in range(15):  # let auto-exposure settle
            self.pipe.wait_for_frames()

    def grab(self):
        frames = self.pipe.wait_for_frames(timeout_ms=3000)
        return np.asanyarray(frames.get_color_frame().get_data()).copy(), self.K


class RosCamera(Camera):
    """Latest frame from a ROS 2 image topic (+ its camera_info). Needs rclpy."""
    def __init__(self, node, topic: str):
        from sensor_msgs.msg import CameraInfo, Image
        self.topic = topic
        self.description = f"ROS {topic}"
        self.lock = threading.Lock()
        self.img = None
        self.K = None
        info_topic = topic.rsplit("/", 1)[0] + "/camera_info"
        node.create_subscription(Image, topic, self._on_image, 2)
        node.create_subscription(CameraInfo, info_topic, self._on_info, 2)

    def _on_info(self, msg):
        self.K = np.array(msg.k, np.float64).reshape(3, 3)

    def _on_image(self, msg):
        buf = np.frombuffer(bytes(msg.data), np.uint8)
        if msg.encoding in ("bgr8", "rgb8"):
            img = buf.reshape(msg.height, msg.width, 3)
            if msg.encoding == "rgb8":
                img = img[..., ::-1]
        elif msg.encoding in ("mono8",):
            img = buf.reshape(msg.height, msg.width)
        else:
            return
        with self.lock:
            self.img = img.copy()

    def grab(self):
        t0 = time.time()
        while time.time() - t0 < 3:
            with self.lock:
                if self.img is not None and self.K is not None:
                    return self.img.copy(), self.K
            time.sleep(0.05)
        raise RuntimeError(f"no image on {self.topic} (and camera_info) within 3 s")


class FrameHub:
    """Shares one camera between any number of live viewers.

    A single thread grabs frames only while someone is watching, caps the rate (the camera is
    also used for localization), shrinks them for Wi-Fi and JPEG-encodes once for everybody.
    """
    def __init__(self, camera: Camera, fps: float = 10.0, max_width: int = 960, quality: int = 75):
        self.camera, self.fps, self.max_width, self.quality = camera, fps, max_width, quality
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.size = (0, 0)
        self.seq = 0
        self.viewers = 0
        self.error: str | None = None
        self.measured_fps = 0.0
        self._thread: threading.Thread | None = None

    def _encode(self, img: np.ndarray) -> bytes:
        h, w = img.shape[:2]
        if w > self.max_width:
            img = cv2.resize(img, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        self.size = (img.shape[1], img.shape[0])
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()

    def _run(self):
        last = time.time()
        while True:
            with self.cond:
                if self.viewers == 0:
                    self._thread = None
                    return
            t0 = time.time()
            try:
                img, _ = self.camera.grab()
                jpg = self._encode(img)
                with self.cond:
                    self.jpeg, self.seq, self.error = jpg, self.seq + 1, None
                    dt = max(1e-3, time.time() - last)
                    self.measured_fps = 0.8 * self.measured_fps + 0.2 * (1 / dt) if self.measured_fps else 1 / dt
                    last = time.time()
                    self.cond.notify_all()
            except Exception as e:  # camera unplugged, topic silent...
                with self.cond:
                    self.error = str(e)
                    self.cond.notify_all()
                time.sleep(0.5)
            time.sleep(max(0.0, 1 / self.fps - (time.time() - t0)))

    def join(self):
        with self.cond:
            self.viewers += 1
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()

    def leave(self):
        with self.cond:
            self.viewers = max(0, self.viewers - 1)

    def next_frame(self, after: int, timeout: float = 3.0) -> tuple[int, bytes | None]:
        with self.cond:
            self.cond.wait_for(lambda: self.seq > after or self.error is not None, timeout)
            if self.seq > after:
                return self.seq, self.jpeg
            return after, None

    def snapshot(self) -> bytes:
        img, _ = self.camera.grab()
        return self._encode(img)


# ----------------------------------------------------------------------------- ROS output

class RosPublisher:
    """Publishes robot poses so the robot's own stack can start in the phone-built map."""
    def __init__(self, node, base_from_camera: np.ndarray):
        from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
        self.node = node
        self.PoseStamped, self.PoseCov = PoseStamped, PoseWithCovarianceStamped
        self.initial = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 1)
        self.camera = node.create_publisher(PoseStamped, "/pioneer_home/camera_pose", 1)
        self.base_from_camera = base_from_camera

    def publish(self, pose: Pose) -> None:
        R = np.array(pose.R)
        t = np.array(pose.t)
        world_from_cam = np.eye(4)
        world_from_cam[:3, :3] = R.T
        world_from_cam[:3, 3] = -R.T @ t
        world_from_base = world_from_cam @ np.linalg.inv(self.base_from_camera)
        stamp = self.node.get_clock().now().to_msg()

        cam = self.PoseStamped()
        cam.header.frame_id, cam.header.stamp = "map", stamp
        _fill_pose(cam.pose, world_from_cam)
        self.camera.publish(cam)

        msg = self.PoseCov()
        msg.header.frame_id, msg.header.stamp = "map", stamp
        _fill_pose(msg.pose.pose, world_from_base)
        cov = np.zeros(36)
        cov[0] = cov[7] = 0.05 ** 2       # x, y: 5 cm
        cov[14] = 0.05 ** 2
        cov[21] = cov[28] = math.radians(2) ** 2
        cov[35] = math.radians(3) ** 2    # yaw: 3 degrees
        msg.pose.covariance = cov.tolist()
        self.initial.publish(msg)


def _model_info(path: Path) -> dict:
    """Name, height, joint count and a content id for a .robot file (the app caches by id)."""
    import hashlib
    import struct
    data = path.read_bytes()
    if data[:4] != b"PRBT":
        raise SystemExit(f"{path} is not a robot model (convert a URDF with --robot-urdf)")
    n = struct.unpack("<I", data[4:8])[0]
    m = json.loads(data[8:8 + n])
    joints = sum(1 for L in m["links"] if L.get("joint") and L["joint"]["type"] in ("revolute", "continuous"))
    return {"name": m.get("name"), "height": round(m.get("height", 0), 2), "joints": joints,
            "id": hashlib.sha1(data).hexdigest()[:12], "bytes": len(data), "source": m.get("source")}


def prepare_robot_model(urdf: Path, cache_dir: Path, forward: str = "+x", gait: Path | None = None,
                        name: str | None = None, triangles: int = 90_000) -> Path:
    """Convert a URDF once (cached by the URDF's and its meshes' content) to the app's .robot format."""
    import hashlib
    sys.path.insert(0, str(ROOT / "tools"))
    from urdf_to_app_model import convert
    h = hashlib.sha1()
    h.update(urdf.read_bytes())
    for f in sorted(urdf.parent.rglob("*")):
        if f.is_file() and f.suffix.lower() in (".stl", ".obj", ".dae", ".glb", ".gltf", ".ply"):
            h.update(f.name.encode())
            h.update(str(f.stat().st_size).encode())
    h.update(f"{forward}|{gait}|{name}|{triangles}".encode())
    out = cache_dir / f"{urdf.stem}-{h.hexdigest()[:10]}.robot"
    if not out.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        convert(urdf, out, triangles, None, forward, gait, name, source=urdf.name)
    return out


def _read_ply_xyzrgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary little-endian PLY with float x y z and uchar r g b (what robot_map.py writes)."""
    data = path.read_bytes()
    end = data.index(b"end_header") + len(b"end_header")
    end = data.index(b"\n", end) + 1
    header = data[:end].decode(errors="replace").splitlines()
    n = int(next(l for l in header if l.startswith("element vertex")).split()[-1])
    props = [l.split() for l in header if l.startswith("property")]
    tmap = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1",
            "int": "<i4", "short": "<i2", "ushort": "<u2"}
    dtype = [(p[2], tmap[p[1]]) for p in props if p[1] != "list"]
    arr = np.frombuffer(data, dtype=dtype, count=n, offset=end)
    P = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    names = arr.dtype.names
    if {"red", "green", "blue"} <= set(names):
        C = np.stack([arr["red"], arr["green"], arr["blue"]], 1).astype(np.float32)
    else:
        C = np.full((n, 3), 160, np.float32)
    return P, C


def _fill_pose(p, T: np.ndarray) -> None:
    from scipy.spatial.transform import Rotation
    p.position.x, p.position.y, p.position.z = map(float, T[:3, 3])
    q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x, y, z, w
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, q)


def base_from_camera_matrix(spec: str) -> np.ndarray:
    """'x y z roll pitch yaw' of the camera mount on the robot base (metres, degrees).

    The camera's optical frame (z forward, x right, y down) is first turned into a
    body frame (x forward, y left, z up), then rotated/offset by the mount.
    """
    from scipy.spatial.transform import Rotation
    x, y, z, roll, pitch, yaw = map(float, spec.split())
    body_from_optical = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", [roll, pitch, yaw], degrees=True).as_matrix() @ body_from_optical
    T[:3, 3] = [x, y, z]
    return T


# ----------------------------------------------------------------------------- state

class RobotLink:
    def __init__(self, maps: Path, name: str, camera: Camera, publisher: RosPublisher | None,
                 captures: Path, robot_model: Path | None = None, make_photos: bool = True):
        self.maps_root = maps
        self.name = name
        self.robot_model = robot_model
        self.robot_info = _model_info(robot_model) if robot_model else None
        self.frames = FrameHub(camera)
        self.camera = camera
        self.publisher = publisher
        self.captures = captures
        self.lock = threading.Lock()
        self.active: str | None = None
        self.localizer: Localizer | None = None
        self.last: dict[str, dict] = {}
        self.job: dict = {"state": "idle"}
        self.make_photos = make_photos
        self.work = threading.Lock()                 # one scan at a time
        self.children: list[subprocess.Popen] = []
        self.robots = Robots(self.maps_root / "_robots")
        self.window: dict = {"state": "closed"}      # the physics room on this computer's screen
        self.viewer: subprocess.Popen | None = None
        self.places = None                           # finds what "go to ..." means in the open room
        self.going = threading.Lock()                # one phrase at a time
        ready = self.available_maps()
        if ready:
            self.activate(ready[0])

    def available_maps(self) -> list[str]:
        if not self.maps_root.exists():
            return []
        found = {p.parent.parent for pat in ("*/robot/memory.npz", "*/robot/reloc_map.npz")
                 for p in self.maps_root.glob(pat)}
        return [p.name for p in sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)]

    def activate(self, name: str) -> None:
        loc = None
        if (self.maps_root / name / "robot" / "memory.npz").exists():
            try:  # learned features + pose retrieval: robust to lighting change (memory.py)
                from .memory import MemoryLocalizer
                loc = MemoryLocalizer(self.maps_root / name)
            except ImportError as e:
                sys.stderr.write(f"[robot_link] memory.npz found but {e}: using the SIFT map\n")
        if loc is None:
            loc = Localizer(self.maps_root / name)
        with self.lock:
            self.active, self.localizer = name, loc
            self.last = {}

    def status(self) -> dict:
        info = self.localizer.grid if self.localizer else None
        return {"name": self.name, "map": self.active, "maps": self.available_maps(),
                "robot": self.robot_info,
                "camera": self.camera.description, "ros": self.publisher is not None,
                "live": {"available": type(self.camera) is not Camera, "viewers": self.frames.viewers,
                         "fps": round(self.frames.measured_fps, 1), "size": list(self.frames.size)},
                "grid": info, "last": self.last, "job": self.job, "physics": self.window, "splat": self.splat_info()}

    def splat_path(self) -> Path | None:
        p = self.maps_root / self.active / "robot" / "splat.splat" if self.active else None
        return p if p and p.is_file() else None

    def splat_info(self) -> dict | None:
        """Size and an id that changes with the file, so the app downloads each splat once."""
        p = self.splat_path()
        if p is None:
            return None
        st = p.stat()
        return {"id": hashlib.md5(f"{self.active}/{st.st_size}/{st.st_mtime_ns}".encode()).hexdigest(), "bytes": st.st_size}

    PRIOR_MAX_AGE = 30.0  # s: how long a previous fix is trusted as the next one's prior

    def localize(self, source: str, image: np.ndarray | None = None, K: np.ndarray | None = None,
                 prior: dict | None = None, fresh: bool = False) -> dict:
        if self.localizer is None:
            return {"ok": False, "reason": "no map loaded yet: send a scan from the app first"}
        if image is None:
            image, K = self.camera.grab()
        t0 = time.time()
        if hasattr(self.localizer, "_pose_retrieve"):  # MemoryLocalizer takes a pose prior
            if prior is None and not fresh:  # the previous fix from the same camera, if recent
                last = self.last.get(source)
                if last and time.time() - last.get("time", 0) < self.PRIOR_MAX_AGE:
                    prior = last
            pose = self.localizer.localize(image, K, prior=prior)
        else:
            pose = self.localizer.localize(image, K)
        out = pose.to_dict()
        out.update(source=source, map=self.active, seconds=round(time.time() - t0, 2), time=time.time())
        if pose.ok:
            self.last[source] = out
            if source == "robot" and self.publisher:
                self.publisher.publish(pose)
        return out

    def log_follow(self, fix: dict, note: str) -> None:
        """One line per re-fix: where the phone thought it was, and where the photo says it is."""
        try:
            v = note.split(",")
            row = {"time": round(fix.get("time", time.time()), 1), "phone": [float(a) for a in v[:4]],
                   "support": int(v[4]), "last": v[5][:12], "ok": fix["ok"],
                   "fix": [round(fix.get(k, 0.0), 2) for k in ("x", "y", "z", "yaw_deg", "pitch_deg")],
                   "inliers": fix.get("inliers", 0), "seconds": fix.get("seconds")}
            path = self.maps_root / self.active / "robot" / "follow.jsonl"
            if path.exists() and path.stat().st_size > 2_000_000:
                path.unlink()
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        except (ValueError, IndexError, TypeError, OSError):
            pass  # a log, never a reason to fail a fix

    def occupancy_png(self, style: str = "color") -> bytes:
        if not self.active:
            raise FileNotFoundError("no map")
        grid = cv2.imread(str(self.maps_root / self.active / "robot" / "occupancy.pgm"), cv2.IMREAD_GRAYSCALE)
        if grid is None:
            raise FileNotFoundError("map has no occupancy.pgm")
        lut = np.zeros((256, 3), np.uint8)
        if style == "mono":                # paper: free = off-white, occupied = ink, unknown = grey
            lut[:] = (178, 184, 186)
            lut[254] = (232, 238, 240)
            lut[0] = (36, 38, 40)
        else:                              # WATonomous night palette
            lut[:] = (48, 40, 30)          # unknown (BGR)
            lut[254] = (232, 228, 222)     # free
            lut[0] = (150, 94, 30)         # occupied: logo blue
        img = lut[grid]
        k = max(1, int(np.ceil(800 / max(grid.shape))))
        img = cv2.resize(img, (grid.shape[1] * k, grid.shape[0] * k), interpolation=cv2.INTER_NEAREST)
        return cv2.imencode(".png", img)[1].tobytes()

    def topdown_png(self, px_m: float = 0.01, ceiling_cut: float = 2.0) -> bytes:
        """Greyscale "aerial photo" of the scan: the highest point below the ceiling in each 1 cm
        cell, shaded by its colour and height. Same extent as the occupancy grid, so the app can
        draw poses with the grid's pixel coordinates."""
        if not self.active or not self.localizer or not self.localizer.grid:
            raise FileNotFoundError("no map")
        robot = self.maps_root / self.active / "robot"
        cache = robot / "topdown.png"
        if cache.exists():
            return cache.read_bytes()
        ply = robot / "map_metric.ply"
        if not ply.exists():
            raise FileNotFoundError("map has no map_metric.ply")
        P, C = _read_ply_xyzrgb(ply)
        g = self.localizer.grid
        W = int(round(g["width"] * g["resolution"] / px_m))
        H = int(round(g["height"] * g["resolution"] / px_m))
        keep = P[:, 2] < ceiling_cut
        P, C = P[keep], C[keep]
        col = ((P[:, 0] - g["origin"][0]) / px_m).astype(int)
        row = H - 1 - ((P[:, 1] - g["origin"][1]) / px_m).astype(int)
        ok = (col >= 0) & (col < W) & (row >= 0) & (row < H)
        col, row, z, C = col[ok], row[ok], P[ok, 2], C[ok]
        order = np.argsort(z)                      # later (higher) points win
        lum = (0.299 * C[:, 0] + 0.587 * C[:, 1] + 0.114 * C[:, 2]).astype(np.float32)
        img = np.full((H, W), np.nan, np.float32)
        hgt = np.zeros((H, W), np.float32)
        img[row[order], col[order]] = lum[order]
        hgt[row[order], col[order]] = z[order]
        seen = ~np.isnan(img)
        img = np.where(seen, img, 0)
        # soften gaps between points, then shade: tall things a little darker and with a drop shadow
        k = np.ones((5, 5), np.float32)
        cnt = cv2.filter2D(seen.astype(np.float32), -1, k)
        img = np.where(seen, img, cv2.filter2D(img, -1, k) / np.maximum(cnt, 1e-6))
        hgt = np.where(seen, hgt, cv2.filter2D(hgt, -1, k) / np.maximum(cnt, 1e-6))
        covered = cnt > 0
        shade = 1 - 0.18 * np.clip(hgt / 1.2, 0, 1)
        shadow = cv2.GaussianBlur(np.roll(np.roll(hgt, 3, 0), 3, 1), (0, 0), 3)
        shade *= 1 - 0.25 * np.clip((shadow - hgt) / 0.6, 0, 1)
        out = img * shade
        lo, hi = np.percentile(out[covered], [2, 98]) if covered.any() else (0, 255)
        out = np.clip((out - lo) / max(hi - lo, 1e-6), 0, 1) ** 1.15 * 225 + 18   # punchy, like an aerial photo
        edges = cv2.morphologyEx(covered.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        out[edges] *= 0.55                                                        # crisp outline of the scanned area
        paper = np.full((H, W), 214, np.uint8)
        grey = np.where(covered, out, paper).astype(np.uint8)
        grain = np.random.default_rng(0).normal(0, 3.0, grey.shape)
        grey = np.clip(grey + grain, 0, 255).astype(np.uint8)
        png = cv2.imencode(".png", cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR))[1].tobytes()
        cache.write_bytes(png)
        return png

    def cloud_ply(self, max_points: int = 400_000, wall_cut: float = 1.4) -> bytes:
        """Binary PLY (float x y z, uchar r g b) of the scan for the app's 3D map. Everything above
        `wall_cut` metres is dropped, so the room reads like a dollhouse: low walls, the floor and
        furniture in full view, and the 1.6 m robot standing taller than its walls."""
        if not self.active:
            raise FileNotFoundError("no map")
        robot = self.maps_root / self.active / "robot"
        cache = robot / "cloud_app.ply"
        if cache.exists():
            return cache.read_bytes()
        ply = robot / "map_metric.ply"
        if not ply.exists():
            raise FileNotFoundError("map has no map_metric.ply")
        P, C = _read_ply_xyzrgb(ply)
        keep = P[:, 2] < wall_cut
        P, C = P[keep], C[keep]
        if len(P) > max_points:
            idx = np.random.default_rng(0).choice(len(P), max_points, replace=False)
            P, C = P[np.sort(idx)], C[np.sort(idx)]
        arr = np.empty(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        arr["x"], arr["y"], arr["z"] = P[:, 0], P[:, 1], P[:, 2]
        arr["red"], arr["green"], arr["blue"] = np.clip(C, 0, 255).astype(np.uint8).T
        header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        data = header.encode() + arr.tobytes()
        cache.write_bytes(data)
        return data

    def occluder(self, cell: float = 0.04, floor: float = 0.06) -> bytes:
        """The scan's mesh on a coarse grid: uint32 vertex and triangle counts, float32 x y z per vertex,
        uint32 a b c per triangle. The floor is left out so its bumps never hide the robot's feet."""
        if not self.active:
            raise FileNotFoundError("no map")
        robot = self.maps_root / self.active / "robot"
        src, cache = robot / "mesh_metric.ply", robot / "occluder_app.bin"
        if not src.exists():
            raise FileNotFoundError("map has no mesh")
        if cache.exists() and cache.stat().st_mtime_ns >= src.stat().st_mtime_ns:
            return cache.read_bytes()
        from recon.tsdf import read_mesh_ply
        V, F, _ = read_mesh_ply(src)
        key = np.floor((V - V.min(0)) / cell).astype(np.int64)
        dims = key.max(0) + 1
        _, inv, n = np.unique(key @ [1, dims[0], dims[0] * dims[1]], return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        P = np.stack([np.bincount(inv, V[:, k]) / n for k in range(3)], 1)     # one vertex per cell: the mean
        T = inv[F]
        T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2]) & (P[T, 2].max(1) > floor)]
        T = T[np.unique(np.sort(T, 1), axis=0, return_index=True)[1]]
        used, T = np.unique(T, return_inverse=True)
        P, T = P[used].astype("<f4"), T.reshape(-1, 3).astype("<u4")
        data = np.array([len(P), len(T)], "<u4").tobytes() + P.tobytes() + T.tobytes()
        cache.write_bytes(data)
        return data

    def scan_path(self) -> dict:
        """Keyframe camera centres in capture order (map frame), for drawing the scan route."""
        if not self.active:
            raise FileNotFoundError("no map")
        cams = json.loads((self.maps_root / self.active / "robot" / "cameras_metric.json").read_text())
        return {"map": self.active, "points": [[round(float(v), 3) for v in c["C"]] for c in cams],
                "looks": [[round(float(v), 4) for v in c["R"][2]] for c in cams]}   # unit view directions

    # ---- from a scan to a map with a photo view, one scan at a time

    STEPS = [("unpack", "Unpacking the scan"), ("map", "Building the 3D map"), ("find", "Learning to find itself"),
             ("prepare", "Preparing the photos"), ("train", "Training the photo view"), ("finish", "Adding it to the map")]

    def _begin(self, name: str, skip: tuple = (), steps: list | None = None) -> None:
        self.job = {"state": "starting", "name": name, "started": time.time(),
                    "steps": [{"id": k, "title": t, "state": "skipped" if k in skip else "waiting", "done": 0.0}
                              for k, t in steps or self.STEPS]}

    def _step(self, step: str, done: float = 0.0, state: str | None = None) -> None:
        """Moves the job to `step`; everything before it is finished. New lists, so /status never sees half a change."""
        ids = [s["id"] for s in self.job["steps"]]
        steps = []
        for s in self.job["steps"]:
            s = dict(s)
            if s["state"] != "skipped":
                if ids.index(s["id"]) < ids.index(step) or (s["id"] == step and done >= 1):
                    s.update(state="done", done=1.0)
                elif s["id"] == step:
                    s.update(state="running", done=round(float(done), 3))
            steps.append(s)
        self.job = {**self.job, "steps": steps, **({"state": state} if state else {})}

    def _fail(self, error: Exception, map_ready: str | None) -> None:
        sys.stderr.write(f"[robot_link] {error}\n")
        steps = [{**s, "state": "failed"} if s["state"] == "running" else s for s in self.job["steps"]]
        # the map itself can be used without its photo view
        self.job = {**self.job, "steps": steps, "error": str(error), "state": "done" if map_ready else "failed",
                    **({"map": map_ready} if map_ready else {})}

    def _reconstruct(self, dest: Path) -> Path:
        """run.py, with its log lines turned into progress."""
        marks = [("[arkit]", 0.02), ("[sfm] features", 0.08), ("[sfm] matching", 0.2), ("[sfm] mapping", 0.4), ("[sfm] registered", 0.45),
                 ("[mvs] fused", 0.9), ("[mvs] wrote", 0.95), ("[robot_map]", 0.99)]
        p = subprocess.Popen([sys.executable, "-u", str(ROOT / "run.py"), str(dest), "--arkit", "--out", str(self.maps_root)],
                             cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        self.children.append(p)
        done, tail = 0.0, ""
        for line in p.stdout:
            sys.stdout.write(line)
            tail = line.strip() or tail
            m = re.match(r"\[mvs\] stereo (\d+)/(\d+)", line)
            at = 0.45 + 0.45 * int(m[1]) / int(m[2]) if m else next((v for k, v in marks if line.startswith(k)), 0)
            if at > done:
                done = at
                self._step("map", done)
        p.stdout.close()
        code = p.wait()
        self.children.remove(p)
        if code:
            raise RuntimeError(f"building the map failed: {tail}")
        return self.maps_root / dest.name

    def _photo_view(self, out_dir: Path) -> None:
        from .photo import make
        started: list = []

        def on_start(proc):
            started.append(proc)
            self.children.append(proc)
        try:
            make(out_dir, progress=lambda step, done: self._step(step, done, "making the photo view"), on_start=on_start)
        finally:
            for p in started:
                self.children.remove(p)

    def ingest_upload(self, name: str, zip_path: Path) -> None:
        """Unzip a capture, reconstruct it, build its relocalization map and its photo view, in the background."""
        def run():
            with self.work:
                ready = None
                try:
                    dest = self.captures / name
                    self._begin(name, () if self.make_photos else ("prepare", "train", "finish"))
                    self._step("unpack", state="unzipping")
                    safe_extract(zip_path, dest)
                    self._step("map", state="reconstructing")
                    out_dir = self._reconstruct(dest)
                    (out_dir / "source.txt").write_text(str(dest))
                    self._step("find", state="building relocalization map")
                    from .reloc_map import build
                    build(out_dir)
                    try:  # the learned-feature memory, where torch / kornia / open3d are installed
                        from .memory import build as build_memory
                        self._step("find", 0.3)
                        build_memory(out_dir)
                    except ImportError as e:
                        sys.stderr.write(f"[robot_link] no relocalization memory ({e}): SIFT map only\n")
                    self.activate(out_dir.name)
                    ready = out_dir.name
                    self._step("find", 1)
                    self.job = {**self.job, "map": ready}
                    if self.make_photos:
                        for old in ("splat", "splat_work", "objects", "mujoco/scene_objects"):     # a re-sent scan has new cameras
                            shutil.rmtree(out_dir / old, ignore_errors=True)
                        (out_dir / "robot" / "splat.splat").unlink(missing_ok=True)
                        self._photo_view(out_dir)
                    self.job = {**self.job, "state": "done", "finished": time.time()}
                except Exception as e:  # report to the app instead of dying silently
                    self._fail(e, ready)
        threading.Thread(target=run, daemon=True).start()

    def add_photo_view(self, name: str) -> None:
        """Make (or carry on making) the photo view of a map that has none."""
        def run():
            with self.work:
                try:
                    self._begin(name, ("unpack", "map", "find"))
                    self.job = {**self.job, "map": name}
                    self._photo_view(self.maps_root / name)
                    self.job = {**self.job, "state": "done", "finished": time.time()}
                except Exception as e:
                    self._fail(e, name)
        threading.Thread(target=run, daemon=True).start()

    def use_robot(self, id: str, remember: bool = True) -> None:
        """Shows this humanoid, here and on the phone, which fetches a new model when its id changes."""
        path = self.robots.path(id)
        if remember:
            self.robots.select(id)
        self.robot_model = None if id == BUILTIN else path      # the phone has the Pioneer already
        self.robot_info = _model_info(path) if self.robot_model else None
        self.name = self.robot_info["name"] if self.robot_info else "Pioneer"

    def add_physics(self, name: str) -> None:
        """Make a map's MuJoCo room, with the furniture as things that move, then open it."""
        from . import physics

        def run():
            started: list = []

            def on_start(proc):
                started.append(proc)
                self.children.append(proc)
            with self.work:
                try:
                    self._begin(name, () if physics.missing() else ("setup",), physics.STEPS)
                    self.job = {**self.job, "map": name}
                    physics.make(self.maps_root / name, lambda step, done: self._step(step, done, "building the physics room"), on_start)
                    self.job = {**self.job, "state": "done", "finished": time.time()}
                except Exception as e:
                    self._fail(e, name)
                    return
                finally:
                    for p in started:
                        self.children.remove(p)
            self.open_physics(name)
        threading.Thread(target=run, daemon=True).start()

    def open_physics(self, name: str) -> None:
        """Opens the MuJoCo window on this computer; one at a time."""
        from . import physics
        with self.lock:
            if self.window["state"] != "closed":
                return
            self.window = {"state": "opening", "map": name}

        def run():
            tail, code, opened = "", 1, False
            try:
                p = subprocess.Popen(physics.viewer_command(self.maps_root / name, self.robot_model), cwd=ROOT, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
                self.children.append(p)
                self.viewer = p
                for line in p.stdout:
                    if line.startswith("go {"):              # how the walk is going
                        with self.lock:
                            if self.window.get("go", {}).get("state") not in ("looking", "finding"):       # a newer phrase is being looked up
                                self.window = {**self.window, "go": json.loads(line[3:])}
                        continue
                    sys.stdout.write(line)
                    tail = line.strip() or tail
                    if tail == "ready":
                        opened = True
                        self.window = {"state": "open", "map": name}
                p.stdout.close()
                code = p.wait()
                self.children.remove(p)
                p.stdin.close()
            except (OSError, RuntimeError) as e:
                tail = str(e)
            with self.lock:
                self.viewer, places, self.places = None, self.places, None
            if places:
                self.children.remove(places.process)
                places.close()
            self.window = {"state": "closed", **({"map": name, "error": f"The physics window closed: {tail}"} if code > 0 or (code and not opened) else {})}
        threading.Thread(target=run, daemon=True).start()

    def go_to(self, phrase: str) -> None:
        """Sends the robot in the open physics room to whatever the phrase means. `window["go"]` says how that goes:
        looking (through the photos, once per map, with "done"), finding, walking, there, near, stuck, no way, not found, failed."""
        from . import physics
        if not self.going.acquire(blocking=False):
            raise RuntimeError("still finding the last one")

        def tell(viewer, **go):
            with self.lock:
                if self.viewer is viewer:                            # not once that window is gone
                    self.window = {**self.window, "go": go}

        def run():
            viewer = self.viewer
            try:
                tell(viewer, state="finding", name=phrase)
                with self.lock:
                    if self.viewer is None or viewer is not self.viewer:
                        return
                    if self.places is None:
                        self.places = physics.Places(self.maps_root / self.window["map"])
                        self.children.append(self.places.process)
                    places = self.places
                places.on_look = lambda done: tell(viewer, state="looking", name=phrase, done=done)
                got = places.find(phrase)
                if not got["found"]:
                    return tell(viewer, state="not found", name=got["phrase"])
                tell(viewer, state="walking", name=got["phrase"])
                viewer.stdin.write(json.dumps({"go": got["at"], "name": got["phrase"]}) + "\n")
                viewer.stdin.flush()
            except (OSError, RuntimeError, ValueError) as e:
                with self.lock:
                    if self.viewer is viewer and self.places:        # start afresh next time
                        self.children.remove(self.places.process)
                        self.places.close()
                        self.places = None
                tell(viewer, state="failed", name=phrase, error=str(e))
            finally:
                self.going.release()
        threading.Thread(target=run, daemon=True).start()

    def scans(self) -> list[dict]:
        from .physics import has_scene
        out = []
        for name in self.available_maps():
            d = self.maps_root / name
            cams = d / "robot" / "cameras_metric.json"
            out.append({"name": name, "active": name == self.active, "photo": (d / "robot" / "splat.splat").exists(),
                        "can_make_photo": (d / "dense" / "cameras.json").exists(), "physics": has_scene(d),
                        "can_make_physics": all((d / f).exists() for f in ("frames", "robot/mesh_metric.ply", "robot/map_metric.ply",
                                                                           "robot/voxels.npz", "robot/occupancy_with_inferred.pgm")),
                        "made": cams.stat().st_mtime if cams.exists() else None})
        return out

    def stop_children(self) -> None:
        for p in list(self.children):
            p.terminate()


def lan_address(port: int) -> str:
    """What to type into the app: this computer's address on the local network."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as k:
        try:
            k.connect(("192.0.2.1", 9))              # picks the outgoing interface; nothing is sent
            return f"http://{k.getsockname()[0]}:{port}"
        except OSError:
            return f"http://127.0.0.1:{port}"


# ----------------------------------------------------------------------------- HTTP

def make_handler(link: RobotLink):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PioneerRobotLink/1.0"

        def log_message(self, fmt, *args):
            sys.stderr.write("[robot_link] " + fmt % args + "\n")

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path | None, ctype: str) -> None:
            """Streams a big file instead of loading it all."""
            if path is None:
                raise FileNotFoundError("this map has no photo view (see robot_link/splat.py)")
            with open(path, "rb") as f:
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
                self.end_headers()
                try:
                    shutil.copyfileobj(f, self.wfile, 1 << 18)
                except (BrokenPipeError, ConnectionResetError):
                    pass   # the app closed the map

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _from_studio(self) -> bool:
            """These open windows, read files and install things here. The header keeps web pages out: a browser won't send it."""
            return self.client_address[0] in ("127.0.0.1", "::1") and self.headers.get("X-Pioneer-Studio") == "1"

        def _body(self) -> bytes:
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n > 0 else b""

        def _stream(self):
            """multipart/x-mixed-replace MJPEG: each part is one JPEG, until the viewer goes away."""
            hub = link.frames
            if type(link.camera) is Camera:
                return self._json(503, {"ok": False, "reason": "this robot link has no camera (start it with --camera)"})
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            hub.join()
            seq = 0
            try:
                while True:
                    seq, jpg = hub.next_frame(seq)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                hub.leave()

        def do_GET(self):
            u = urlparse(self.path)
            try:
                if u.path == "/camera/stream":
                    return self._stream()
                if u.path == "/camera/snapshot.jpg":
                    try:
                        return self._send(200, link.frames.snapshot(), "image/jpeg")
                    except RuntimeError as e:
                        return self._json(503, {"ok": False, "reason": str(e)})
                if u.path == "/status":
                    return self._json(200, link.status())
                if u.path == "/scans":
                    from .photo import find_brush
                    return self._json(200, {"address": lan_address(self.server.server_address[1]), "scans": link.scans(), "robots": link.robots.list(), "robot": link.robots.active(), "brush": find_brush() is not None})
                if u.path == "/maps":
                    return self._json(200, {"maps": link.available_maps(), "active": link.active})
                if u.path == "/map/info":
                    return self._json(200, {"map": link.active, "grid": link.localizer.grid if link.localizer else None})
                if u.path == "/map/occupancy.png":
                    return self._send(200, link.occupancy_png(parse_qs(u.query).get("style", ["color"])[0]), "image/png")
                if u.path == "/robots/model":
                    return self._send(200, link.robots.path(parse_qs(u.query).get("id", [""])[0]).read_bytes(), "application/octet-stream")
                if u.path == "/robot/model":
                    if not link.robot_model:
                        return self._json(404, {"ok": False, "reason": "no robot model configured: the app uses its Pioneer"})
                    return self._send(200, link.robot_model.read_bytes(), "application/octet-stream")
                if u.path == "/map/cloud.ply":
                    return self._send(200, link.cloud_ply(), "application/octet-stream")
                if u.path == "/map/splat":
                    return self._send_file(link.splat_path(), "application/octet-stream")
                if u.path == "/map/occluder":
                    return self._send(200, link.occluder(), "application/octet-stream")
                if u.path == "/map/path.json":
                    return self._json(200, link.scan_path())
                if u.path == "/map/topdown.png":
                    try:
                        return self._send(200, link.topdown_png(), "image/png")
                    except FileNotFoundError:  # no point cloud: fall back to the plain grid
                        return self._send(200, link.occupancy_png("mono"), "image/png")
            except FileNotFoundError as e:
                return self._json(404, {"ok": False, "reason": str(e)})
            self._json(404, {"ok": False, "reason": "unknown path"})

        def do_POST(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            try:
                if u.path == "/maps/activate":
                    name = q.get("name", [""])[0]
                    if name not in link.available_maps():
                        return self._json(404, {"ok": False, "reason": f"no map named {name!r}"})
                    link.activate(name)
                    return self._json(200, {"ok": True, "map": name})
                if u.path == "/photo":
                    name = q.get("map", [link.active or ""])[0]
                    if name not in link.available_maps():
                        return self._json(404, {"ok": False, "reason": f"no map named {name!r}"})
                    if link.work.locked():
                        return self._json(409, {"ok": False, "reason": "still working on another scan"})
                    link.add_photo_view(name)
                    return self._json(200, {"ok": True, "map": name})
                if u.path.startswith("/robots/"):
                    if not self._from_studio():
                        return self._json(403, {"ok": False, "reason": "only from Pioneer Studio on this computer"})
                    id, what = q.get("id", [""])[0], u.path[len("/robots/"):]
                    try:
                        if what == "add":
                            id = link.robots.add(Path(q["path"][0]))
                            link.use_robot(id)
                        elif what == "use":
                            link.use_robot(id)
                        elif what in ("turn", "remove"):
                            getattr(link.robots, what)(id)
                            link.use_robot(link.robots.active())
                        else:
                            return self._json(404, {"ok": False, "reason": "unknown path"})
                    except Exception as e:               # the reason goes on the person's screen
                        sys.stderr.write(f"[robot_link] robots/{what}: {e!r}\n")
                        return self._json(400, {"ok": False, "reason": str(e.args[0]) if isinstance(e, (ValueError, KeyError)) and e.args
                                                else f"That robot couldn't be read ({e})."})
                    return self._json(200, {"ok": True, "id": id})
                if u.path == "/physics":                     # make the MuJoCo room if there is none, and open it
                    if not self._from_studio():
                        return self._json(403, {"ok": False, "reason": "only from Pioneer Studio on this computer"})
                    name = q.get("map", [link.active or ""])[0]
                    if name not in link.available_maps():
                        return self._json(404, {"ok": False, "reason": f"no map named {name!r}"})
                    from .physics import has_scene
                    if has_scene(link.maps_root / name):
                        link.open_physics(name)
                    elif link.work.locked():
                        return self._json(409, {"ok": False, "reason": "still working on another scan"})
                    else:
                        link.add_physics(name)
                    return self._json(200, {"ok": True, "map": name})
                if u.path == "/goto":                        # "the treadmill": walk there in the open physics room
                    if not self._from_studio():
                        return self._json(403, {"ok": False, "reason": "only from Pioneer Studio on this computer"})
                    phrase = " ".join(q.get("to", [""])[0].split())[:200]
                    if not phrase:
                        return self._json(400, {"ok": False, "reason": "Go where? Type something that's in the room."})
                    if link.window["state"] != "open":
                        return self._json(409, {"ok": False, "reason": "Open the physics room first."})
                    try:
                        link.go_to(phrase)
                    except RuntimeError:
                        return self._json(409, {"ok": False, "reason": "Still finding the last one."})
                    return self._json(200, {"ok": True, "to": phrase})
                if u.path == "/localize":
                    source = q.get("source", ["robot"])[0]
                    body = self._body()
                    image = K = None
                    if body:
                        image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                        if image is None:
                            return self._json(400, {"ok": False, "reason": "body is not a JPEG/PNG image"})
                        h = self.headers
                        try:
                            fx, fy = float(h["X-Fx"]), float(h["X-Fy"])
                            cx, cy = float(h.get("X-Cx", image.shape[1] / 2)), float(h.get("X-Cy", image.shape[0] / 2))
                        except (TypeError, KeyError, ValueError):
                            return self._json(400, {"ok": False, "reason": "send intrinsics as X-Fx, X-Fy, X-Cx, X-Cy headers"})
                        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
                    prior = None  # optional: the caller's own estimate, e.g. odometry (x, y, yaw in the map frame)
                    if "x" in q and "y" in q:
                        try:
                            prior = {"x": float(q["x"][0]), "y": float(q["y"][0]), "z": float(q.get("z", ["1.4"])[0]),
                                     "yaw_deg": float(q.get("yaw", ["0"])[0]), "pitch_deg": 0.0}
                        except ValueError:
                            return self._json(400, {"ok": False, "reason": "x, y, z, yaw must be numbers"})
                    out = link.localize(source, image, K, prior, fresh=q.get("fresh", ["0"])[0] == "1")
                    if self.headers.get("X-Follow"):
                        link.log_follow(out, self.headers["X-Follow"])
                    return self._json(200, out)
                if u.path == "/upload":
                    name = SAFE_NAME.sub("_", self.headers.get("X-Capture-Name") or "capture").strip("._") or "capture"
                    link.captures.mkdir(parents=True, exist_ok=True)
                    zp = link.captures / f"{name}.zip"
                    zp.write_bytes(self._body())
                    link.ingest_upload(name, zp)
                    return self._json(200, {"ok": True, "name": name, "job": "started"})
            except RuntimeError as e:  # camera problems
                return self._json(503, {"ok": False, "reason": str(e)})
            self._json(404, {"ok": False, "reason": "unknown path"})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", type=Path, default=ROOT / "out", help="run.py output root")
    ap.add_argument("--captures", type=Path, default=ROOT / "captures", help="where uploads are unzipped")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--name", default=None, help="robot name in the app (default: the model's, else Pioneer)")
    ap.add_argument("--robot-urdf", type=Path, default=None, help="your humanoid's URDF: the app draws it")
    ap.add_argument("--robot-forward", default="+x", choices=["+x", "-x", "+y", "-y"],
                    help="URDF axis the robot faces (REP-103: +x; the Pioneer: -y)")
    ap.add_argument("--robot-gait", type=Path, default=None,
                    help="JSON naming the hip/knee/ankle/shoulder joints if they aren't auto-detected")
    ap.add_argument("--robot-model", type=Path, default=None, help="an already converted .robot file")
    ap.add_argument("--camera", default="none",
                    help="none | realsense | ros:/camera/color/image_raw | file:img.jpg")
    ap.add_argument("--camera-K", default=None, help="fx,fy,cx,cy (for --camera file:...)")
    ap.add_argument("--no-photo", action="store_true", help="don't train a photo view (Gaussian splat) for new scans")
    ap.add_argument("--ros", action="store_true", help="publish /initialpose and /pioneer_home/camera_pose")
    ap.add_argument("--base-from-camera", default="0.08 0 1.45 0 0 0",
                    help="camera mount on the robot base: 'x y z roll pitch yaw' (m, deg)")
    a = ap.parse_args()

    node = None
    if a.ros or a.camera.startswith("ros:"):
        import rclpy
        rclpy.init()
        node = rclpy.create_node("pioneer_home_robot_link")
        threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    if a.camera == "none":
        cam: Camera = Camera()
    elif a.camera == "realsense":
        cam = RealSenseCamera()
    elif a.camera.startswith("ros:"):
        cam = RosCamera(node, a.camera[4:])
    elif a.camera.startswith("file:"):
        fx, fy, cx, cy = map(float, (a.camera_K or "").split(","))
        cam = FileCamera(a.camera[5:], np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]))
    else:
        raise SystemExit(f"unknown --camera {a.camera}")

    pub = RosPublisher(node, base_from_camera_matrix(a.base_from_camera)) if a.ros else None
    model = a.robot_model
    if a.robot_urdf:
        model = prepare_robot_model(a.robot_urdf, a.maps / "_robots", a.robot_forward, a.robot_gait, a.name)
    name = a.name or (_model_info(model)["name"] if model else None) or "Pioneer"
    link = RobotLink(a.maps, name, cam, pub, a.captures, model, not a.no_photo)
    if not model and not a.name and link.robots.active() != BUILTIN:       # the one chosen in Pioneer Studio last time
        link.use_robot(link.robots.active(), remember=False)
    atexit.register(link.stop_children)
    if sys.platform == "darwin":  # a Mac that dozes off drops the phone, and stops a scan half way
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))      # so closing the Mac app stops the training too
    httpd = ThreadingHTTPServer((a.host, a.port), make_handler(link))
    print(f"[robot_link] {name} on http://{a.host}:{a.port}  map={link.active}  camera={cam.description}"
          f"  model={'built-in Pioneer' if not model else link.robot_info['name'] + ' (' + str(link.robot_info['joints']) + ' joints)'}"
          f"  ros={'on' if pub else 'off'}\n[robot_link] in the app, connect to {lan_address(a.port)}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
