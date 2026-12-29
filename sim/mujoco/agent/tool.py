"""The agent's commands (see START_HERE.md). <work> is <scan>/<tag>_furniture.

  tool.py view <work> <frame> [frame ...]     upright frames with a pixel grid      -> <work>/view/<frame>.jpg
  tool.py build <work> <name>                 runs <work>/models/<name>.py
  tool.py check <work> <name> [frame ...]     your model next to and over the video -> <work>/check/<name>.jpg
  tool.py run <work> <script.py>              runs any script of yours with `from kit import *` working (measuring)
  tool.py overlaps <work>                     which built things' collision boxes run into each other
"""
import json
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def setup(work):
    work = Path(work).resolve()
    os.environ["FURNITURE_WORK"] = str(work)
    sys.path.insert(0, str(HERE))
    sys.dont_write_bytecode = True
    return work


def view(work, ids):
    import cv2
    import kit
    (work / "view").mkdir(exist_ok=True)
    for i in map(int, ids):
        im = kit.upright(i)
        for u in range(100, im.shape[1], 100):
            cv2.line(im, (u, 0), (u, 14), (0, 255, 0), 2); cv2.putText(im, str(u), (u - 18, 30), 0, .5, (0, 255, 0), 1)
        for v in range(100, im.shape[0], 100):
            cv2.line(im, (0, v), (14, v), (0, 255, 0), 2); cv2.putText(im, str(v), (16, v + 5), 0, .5, (0, 255, 0), 1)
        cv2.imwrite(str(work / "view" / f"{i}.jpg"), im)
        print(work / "view" / f"{i}.jpg")


def render(work, name, ids):
    """[(photo, render, mask)] of built/<name> from the pose of each frame, all upright."""
    import mujoco
    import numpy as np
    import kit
    built = (work / "built").as_posix()
    c = kit.CAMS[ids[0]]
    xml = f"""<mujoco><compiler meshdir="{built}" texturedir="{built}"/>
  <visual><global offwidth="{c['w']}" offheight="{c['h']}"/><headlight ambient="0.55 0.55 0.55" diffuse="0.5 0.5 0.5" specular="0 0 0"/><map znear="0.01"/></visual>
  <statistic extent="5" center="0 0 0"/>
  <asset><texture name="t" type="2d" file="{name}.png"/><material name="m" texture="t" specular="0" shininess="0"/>
    <mesh name="o" file="{name}.obj" inertia="shell"/></asset>
  <worldbody><geom type="mesh" mesh="o" material="m"/></worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, c["h"], c["w"])
    out = []
    for i in ids:
        c = kit.CAMS[i]; R = np.array(c["R"]); C = -np.array(c["t"]) @ R

        def look():
            r.update_scene(d, camera=mujoco.MjvCamera())
            for g in r.scene.camera:
                g.pos[:] = C; g.forward[:] = R[2]; g.up[:] = -R[1]
                g.frustum_near = .05; g.frustum_far = 50
                g.frustum_top = .05 * c["h"] / 2 / c["fy"]; g.frustum_bottom = -g.frustum_top
                g.frustum_center = 0; g.frustum_width = .05 * c["w"] / 2 / c["fx"]
            return r.render()

        img = look()[..., ::-1].copy()
        r.enable_segmentation_rendering(); mask = look()[..., 0] >= 0; r.disable_segmentation_rendering()
        k = kit._turns(i)
        out.append((kit.upright(i), np.rot90(img, k).copy(), np.rot90(mask, k).copy()))
    return out


def check(work, name, ids):
    import cv2
    import numpy as np
    import kit
    if not ids:
        ids = kit.BRIEF["objects"].get(name, {}).get("frames", [])[:3]
    ids = [int(i) for i in ids]
    if not ids:
        sys.exit("say which frames to check against: tool.py check <work> <name> <frame> ...")
    rows = []
    for i, (photo, img, mask) in zip(ids, render(work, name, ids)):
        over = photo.copy()
        over[mask] = (0.5 * photo[mask] + 0.5 * img[mask]).astype(np.uint8)
        alone = np.where(mask[..., None], img, 40).astype(np.uint8)
        row = np.hstack([photo, alone, over])
        row = cv2.resize(row, (int(row.shape[1] * 560 / row.shape[0]), 560))
        cv2.putText(row, f"{i}: video | model | overlaid", (8, 26), 0, .8, (0, 255, 255), 2)
        rows.append(row)
    W = max(x.shape[1] for x in rows)
    rows = [cv2.copyMakeBorder(x, 0, 8, 0, W - x.shape[1], 0) for x in rows]
    (work / "check").mkdir(exist_ok=True)
    cv2.imwrite(str(work / "check" / f"{name}.jpg"), np.vstack(rows))
    print(work / "check" / f"{name}.jpg")


def overlaps(work):
    """Pairs of built things whose collision boxes intersect (by sampling each box)."""
    import numpy as np
    specs = [json.loads(p.read_text()) for p in sorted((work / "built").glob("*.json"))]

    def rot(yaw):
        a = np.radians(yaw)
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    grid = np.stack(np.meshgrid(*[np.linspace(-0.48, 0.48, 9)] * 3), -1).reshape(-1, 3)
    found = 0
    for i, a in enumerate(specs):
        for b in specs[i + 1:]:
            deep = 0.0
            for p in a["boxes"]:
                pts = (grid * p["size"]) @ rot(p["yaw"]).T + p["center"]
                for q in b["boxes"]:
                    local = (pts - q["center"]) @ rot(q["yaw"])
                    depth = (np.array(q["size"]) / 2 - np.abs(local)).min(1)
                    deep = max(deep, float(depth.max()))
            if deep > 0.01:
                found += 1
                print(f"{a['name']} and {b['name']} overlap by about {deep * 100:.0f} cm")
    print(f"{found} overlapping pairs among {len(specs)} things")


def main():
    if sys.argv[1:2] == ["overlaps"] and len(sys.argv) == 3:
        return overlaps(setup(sys.argv[2]))
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    cmd, work, rest = sys.argv[1], setup(sys.argv[2]), sys.argv[3:]
    if cmd == "view":
        view(work, rest)
    elif cmd == "run":
        sys.path.insert(0, str(Path(rest[0]).resolve().parent))
        runpy.run_path(rest[0], run_name="__main__")
    elif cmd == "build":
        script = work / "models" / f"{rest[0]}.py"
        sys.path.insert(0, str(script.parent))
        runpy.run_path(str(script), run_name="__main__")
    elif cmd == "check":
        check(work, rest[0], rest[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
