"""Sanity-check a built scene and render previews.

    python check_scene.py <scene_dir> [tag]

Loads scene.xml, drops a ball in the middle of the room (it should rest on the floor), throws fast balls outward
(they should stay inside the walls), then renders corner / top / inside views into <scene_dir>/previews/<tag>_*.png.
Needs the scene's footprint.npz (written by build_snapped_scene.py).
"""
import os, sys, time, zlib, struct, numpy as np, mujoco
if len(sys.argv) < 2:
    sys.exit(__doc__)
D = sys.argv[1].rstrip("/"); TAG = sys.argv[2] if len(sys.argv) > 2 else "check"
os.makedirs(f"{D}/previews", exist_ok=True)
def save_png(path, img):
    img = np.ascontiguousarray(img[:, :, :3], dtype=np.uint8); h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))
    def chunk(t, data): return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
t0 = time.time(); m = mujoco.MjModel.from_xml_path(f"{D}/scene.xml"); d = mujoco.MjData(m)
print(f"loaded {D} in {time.time()-t0:.1f}s: ngeom={m.ngeom}")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_info import scene_info
cx, cy, extent, inside, dirs = scene_info(D)
# physics: a ball at the room centre (should rest on the floor or on furniture), and fast balls thrown outward from the
# centre at head height (they should stay inside the walls)
src = open(f"{D}/scene.xml").read()
bodies = f'<body name="b0" pos="{cx} {cy} 1.5"><freejoint/><geom type="sphere" size="0.05" mass="1" rgba="1 0 0 1"/></body>'
for i, dv in enumerate(dirs):
    bodies += f'<body name="w{i}" pos="{cx + 0.3 * dv[0]} {cy + 0.3 * dv[1]} 2.0"><freejoint/><geom type="sphere" size="0.05" mass="1" rgba="0 0 1 1"/></body>'
open(f"{D}/_test.xml", "w").write(src.replace("</worldbody>", bodies + "</worldbody>"))
m = mujoco.MjModel.from_xml_path(f"{D}/_test.xml"); d = mujoco.MjData(m)
for i, dv in enumerate(dirs):
    j = m.body_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"w{i}")]
    d.qvel[j] = dv[0] * 8; d.qvel[j + 1] = dv[1] * 8
t0 = time.time()
for _ in range(int(4.0 / m.opt.timestep)): mujoco.mj_step(m, d)
print(f"4 s of physics in {time.time()-t0:.2f}s")
b0 = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "b0")]; print(f"centre ball rests at z={b0[2]:.3f} (expect ~0.05 on bare floor, higher if it landed on furniture)")
n_out = 0
for i in range(len(dirs)):
    p = d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"w{i}")]
    ok = inside(p); n_out += (not ok)
    print(f"ball thrown in direction {i}: ended {'INSIDE' if ok else 'OUTSIDE'} the room at z={p[2]:.2f}")
print(f"{len(dirs) - n_out}/{len(dirs)} thrown balls stayed inside")
r = mujoco.Renderer(m, 720, 1280, max_geom=20000)
opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[2] = 1
views = {"corner": ([cx, cy, 1.0], 1.2 * extent, 45, -30), "top": ([cx, cy, 0.5], 1.6 * extent, 90, -89), "inside": ([cx, cy, 1.0], 2.0, 200, -8), "inside2": ([cx, cy, 1.2], 2.5, 20, -10)}
for name, (la, di, az, el) in views.items():
    cam = mujoco.MjvCamera(); cam.lookat[:] = la; cam.distance = di; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, camera=cam, scene_option=opt); save_png(f"{D}/previews/{TAG}_{name}.png", r.render())
os.remove(f"{D}/_test.xml")
print(f"rendered previews into {D}/previews/")
