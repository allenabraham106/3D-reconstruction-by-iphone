"""Open a scanned-room scene in the MuJoCo viewer.

    mjpython view_scene.py <scene_dir> [--seconds N]

scene_dir holds a scene.xml made by build_snapped_scene.py. On macOS the passive
viewer needs mjpython (the `python -m mujoco.viewer` command-line form crashed on this setup, so use this script).
Collision geoms are in group 3 and hidden by default; enable it in the viewer's Group panel to see them.
"""
import os
import sys
import time

import mujoco
import mujoco.viewer

args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.replace(".", "").isdigit()]
if not args:
    sys.exit(__doc__)
secs = float(sys.argv[sys.argv.index("--seconds") + 1]) if "--seconds" in sys.argv else 0.0
m = mujoco.MjModel.from_xml_path(f"{args[0].rstrip('/')}/scene.xml")
d = mujoco.MjData(m)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene_info import scene_info
cx, cy, extent, _, _ = scene_info(args[0].rstrip("/"))
with mujoco.viewer.launch_passive(m, d) as v:
    v.cam.lookat[:] = [cx, cy, 1.0]; v.cam.distance = 1.3 * extent; v.cam.azimuth = 45; v.cam.elevation = -35
    t0 = time.time()
    while v.is_running() and (secs == 0 or time.time() - t0 < secs):
        mujoco.mj_step(m, d); v.sync(); time.sleep(0.002)
print("viewer ran OK")
