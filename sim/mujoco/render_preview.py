"""Render two oblique views of a scene with the walls hidden (like a viewer's overview), into <scene_dir>/previews/.

    python render_preview.py <scene_dir> <tag>
"""
import os, sys, zlib, struct, numpy as np, mujoco
if len(sys.argv) < 3:
    sys.exit(__doc__)
D, TAG = sys.argv[1].rstrip("/"), sys.argv[2]
os.makedirs(f"{D}/previews", exist_ok=True)
def save_png(path, img):
    img = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8); h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    def chunk(t, data): return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
m = mujoco.MjModel.from_xml_path(f"{D}/scene.xml"); d = mujoco.MjData(m)
for g in range(m.ngeom):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if n and n.startswith("wall_"): m.geom_group[g] = 4
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_info import scene_info
cx, cy, extent, _, _ = scene_info(D)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 720, 1000, max_geom=20000); opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[2] = 1
for name, (di, az, el) in {"oblique": (1.25 * extent, 20, -52), "oblique2": (1.0 * extent, 160, -45)}.items():
    cam = mujoco.MjvCamera(); cam.lookat[:] = [cx, cy, 0.6]; cam.distance = di; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, camera=cam, scene_option=opt); save_png(f"{D}/previews/{TAG}_{name}.png", r.render())
print("done")
