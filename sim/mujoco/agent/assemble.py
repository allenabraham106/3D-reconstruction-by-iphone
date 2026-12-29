"""The finish step: the agent's models into the room, collision that matches them, nothing invisible left to bump into.

  python assemble.py <shell_scene> <work> <objects_dir> <out_scene>
"""
import json
import re
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from materials import friction_of, mass_of        # noqa: E402


def rot(yaw):
    a = np.radians(yaw)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def inside(pts, boxes, pad):
    hit = np.zeros(len(pts), bool)
    for b in boxes:
        q = (pts - b["center"]) @ rot(b["yaw"])
        hit |= (np.abs(q) <= np.array(b["size"]) / 2 + pad).all(1)
    return hit


def read_obj(path):
    v, vt, f = [], [], []
    for line in open(path):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append(line.split()[1:3])
        elif line.startswith("f "):
            f.append([int(p.split("/")[0]) - 1 for p in line.split()[1:4]])
    return np.array(v), vt, np.array(f)


def remove_body(xml, name):
    xml = re.sub(rf'\n[ \t]*<body name="{name}".*?</body>', "", xml, flags=re.S)
    return re.sub(rf'\n[ \t]*<(?:mesh|texture|material) name="{name}(?:_hull_\d+|_tex|_mat)?"[^>]*/>', "", xml)


def separate(path, names):
    """Takes apart whatever starts out overlapping. Bodies start asleep, so an overlap stays hidden until Pioneer touches
    something, and then the pieces are thrown apart. Scan collision that cuts into a model goes; a model that is in a wall
    or in another model moves sideways until it is clear."""
    xml = path.read_text()
    m = mujoco.MjModel.from_xml_path(str(path)); d = mujoco.MjData(m)
    m.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
    owner = {}                                                    # collision geom -> the model it belongs to
    for g in range(m.ngeom):
        hit = re.fullmatch(r"(.+)_col_\d+", m.geom(g).name or "")
        if hit and hit[1] in names:
            owner[g] = hit[1]
    joint = {n: m.joint(f"{n}_free").qposadr[0] for n in names if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{n}_free") >= 0}
    start = {n: m.qpos0[q:q + 2].copy() for n, q in joint.items()}
    off = set()                                                   # scan hulls to remove

    for _ in range(100):
        mujoco.mj_forward(m, d)
        push = {}
        for c in d.contact[:d.ncon]:
            if c.dist > -0.002:
                continue
            for g, other, sign in ((c.geom1, c.geom2, -1), (c.geom2, c.geom1, 1)):    # the normal points from geom1 to geom2
                n = owner.get(g)
                if n is None:
                    continue
                name = m.geom(other).name or ""
                if re.fullmatch(r"furn_\d+", name):
                    off.add(other); m.geom_contype[other] = m.geom_conaffinity[other] = 0
                    continue
                if n not in joint or not (name.startswith("wall_") or other in owner):
                    continue
                way = sign * np.array(c.frame[:2])
                if np.linalg.norm(way) < 0.5:                                          # one over the other
                    if other not in owner or c.dist > -0.01:
                        continue                                                       # resting on it
                    way = d.xipos[m.geom_bodyid[g]][:2] - d.xipos[m.geom_bodyid[other]][:2]
                step = way / max(np.linalg.norm(way), 1e-9) * (0.001 - c.dist) * (0.5 if owner.get(other) in joint else 1.0)
                best = push.setdefault(n, {})
                if np.linalg.norm(step) > np.linalg.norm(best.get(other, 0)):
                    best[other] = step
        if not push:
            break
        for n, steps in push.items():
            q = joint[n]
            d.qpos[q:q + 2] += max(steps.values(), key=np.linalg.norm)

    for g in off:
        name, mesh = m.geom(g).name, m.mesh(m.geom_dataid[g]).name
        xml = re.sub(rf'\n[ \t]*<geom name="{name}" [^\n]*', "", xml)
        xml = re.sub(rf'\n[ \t]*<mesh name="{mesh}" [^\n]*', "", xml)
    moved = {}
    for n, q in joint.items():
        by = np.linalg.norm(d.qpos[q:q + 2] - start[n])
        if by > 0.001:
            moved[n] = by
            xml = re.sub(rf'(<body name="{n}" pos=")[^"]*(")', rf'\g<1>{d.qpos[q]:.4f} {d.qpos[q + 1]:.4f} 0\g<2>', xml)
    path.write_text(xml)
    print(f"overlaps: removed {len(off)} pieces of scan collision; moved " +
          (", ".join(f"{n} {x * 100:.0f} cm" for n, x in moved.items()) or "nothing"))


def main(shell, work, objects, out):
    shell, work, objects, out = map(Path, (shell, work, objects, out))
    built = sorted((work / "built").glob("*.json"))
    if not built:
        sys.exit(f"nothing built yet in {work / 'built'}: run the agent step first ({work / 'START_HERE.md'})")
    detected = {o["name"]: o for o in json.loads((objects / "objects.json").read_text())}
    drop = json.loads((work / "drop.json").read_text()) if (work / "drop.json").exists() else []
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(shell, out)
    xml = (out / "scene.xml").read_text()
    asleep = 'sleep="init"' in xml
    for name in drop:
        xml = remove_body(xml, name)

    assets, bodies, models, names = [], [], [], []
    (out / "objects").mkdir(exist_ok=True)
    for spec_path in built:
        spec = json.loads(spec_path.read_text()); n = spec["name"]
        v, vt, f = read_obj(spec_path.with_suffix(".obj"))
        xml = remove_body(xml, n)
        info = dict(detected.get(n, {}), label=spec["label"])
        info.setdefault("mass", spec["mass"] or 5.0)
        mass = spec["mass"] or (mass_of(info) if n in detected else 5.0)
        info["friction_override"] = spec.get("friction")
        origin = np.r_[(v[:, :2].min(0) + v[:, :2].max(0)) / 2, 0.0] if spec["movable"] else np.zeros(3)
        with open(out / "objects" / f"{n}.obj", "w") as fh:
            fh.write(f"o {n}\n")
            fh.writelines("v %.5f %.5f %.5f\n" % tuple(p) for p in v - origin)
            fh.writelines(f"vt {a} {b}\n" for a, b in vt)
            fh.writelines(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n" for a, b, c in f)
        shutil.copy(spec_path.with_suffix(".png"), out / "objects" / f"{n}.png")
        assets += [f'    <texture name="{n}_tex" type="2d" file="objects/{n}.png"/>',
                   f'    <material name="{n}_mat" texture="{n}_tex" specular="0" shininess="0"/>',
                   f'    <mesh name="{n}" file="objects/{n}.obj" inertia="shell"/>']
        vol = np.array([np.prod(b["size"]) for b in spec["boxes"]])
        geoms = [f'<geom name="{n}_visual" type="mesh" mesh="{n}" material="{n}_mat" contype="0" conaffinity="0" group="2" mass="0"/>']
        for i, (b, share) in enumerate(zip(spec["boxes"], vol / vol.sum())):
            c = np.array(b["center"]) - origin
            geoms.append(f'<geom name="{n}_col_{i}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{b["size"][0]/2:.4f} '
                         f'{b["size"][1]/2:.4f} {b["size"][2]/2:.4f}" euler="0 0 {np.radians(b["yaw"]):.5f}" group="3" rgba="0 0 0 0" '
                         f'friction="{friction_of(info)} 0.01 0.001"' + (f' mass="{mass * share:.5f}"/>' if spec["movable"] else "/>"))
        if spec["movable"]:
            bodies += [f'    <body name="{n}" pos="{origin[0]:.4f} {origin[1]:.4f} 0"' + (' sleep="init">' if asleep else ">"),
                       f'      <freejoint name="{n}_free"/>', *("      " + g for g in geoms), "    </body>"]
        else:
            bodies += ["    " + g for g in geoms]
        models.append((trimesh.Trimesh(v, f, process=False).sample(6000), spec["boxes"]))
        names.append(n)
    xml = xml.replace("  </asset>", "\n".join(assets) + "\n  </asset>")
    xml = xml.replace("  </worldbody>", "\n".join(bodies) + "\n  </worldbody>")

    # the lumpy scan of anything that now has a model goes
    surface = cKDTree(np.concatenate([p for p, _ in models]))
    boxes = [b for _, bs in models for b in bs]
    if (out / "kept.obj").exists():
        v, vt, f = read_obj(out / "kept.obj")
        cen = v[f].mean(1)
        gone = (surface.query(cen)[0] < 0.18) | inside(cen, boxes, 0.08)
        if (~gone).any():
            with open(out / "kept.obj", "w") as fh:
                fh.write("o kept\n")
                for k, face in enumerate(f[~gone]):
                    for i in face:
                        fh.write("v %.4f %.4f %.4f\nvt %s %s\n" % (*v[i], *vt[i]))
                    fh.write(f"f {3*k+1}/{3*k+1} {3*k+2}/{3*k+2} {3*k+3}/{3*k+3}\n")
        else:
            xml = re.sub(r'\n[ \t]*<(?:geom|mesh) name="kept(?:_visual)?"[^>]*/>', "", xml)
        print(f"scan pieces: removed {gone.sum():,} of {len(f):,} faces that the models replace")
    (out / "scene.xml").write_text(xml)

    # scan collision that a model already covers, or that has nothing visible there
    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml")); d = mujoco.MjData(m); mujoco.mj_forward(m, d)

    def verts(g):
        i = m.geom_dataid[g]; s = m.mesh_vertadr[i]
        return m.mesh_vert[s:s + m.mesh_vertnum[i]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]

    def faces(g):
        i = m.geom_dataid[g]; s = m.mesh_faceadr[i]
        return m.mesh_face[s:s + m.mesh_facenum[i]]

    seen = [trimesh.Trimesh(verts(g), faces(g), process=False).sample(40000) for g in range(m.ngeom)
            if (m.geom(g).name or "").endswith("_visual") and not m.geom(g).name.startswith(("floor", "furniture"))]
    seen = cKDTree(np.concatenate(seen))
    covered, ghost, total = [], [], 0
    for g in range(m.ngeom):
        name = m.geom(g).name or ""
        if re.fullmatch(r"furn_\d+", name):
            total += 1
            v = verts(g)
            pts = trimesh.Trimesh(v, ConvexHull(v).simplices).sample(400)
            row = (name, m.mesh(m.geom_dataid[g]).name)
            if inside(pts, boxes, 0.08).mean() > 0.4:
                covered.append(row)
            elif (seen.query(pts)[0] < 0.10).mean() < 0.25:
                ghost.append(row)
    for geom, mesh in covered + ghost:
        xml = re.sub(rf'\n[ \t]*<geom name="{geom}" [^\n]*', "", xml)
        xml = re.sub(rf'\n[ \t]*<mesh name="{mesh}" [^\n]*', "", xml)
    (out / "scene.xml").write_text(xml)
    print(f"scan collision: removed {len(covered)} covered by models and {len(ghost)} with nothing visible, of {total}")

    separate(out / "scene.xml", names)

    m = mujoco.MjModel.from_xml_path(str(out / "scene.xml")); d = mujoco.MjData(m)
    m.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)        # so anything unstable shows now
    mujoco.mj_forward(m, d)
    bodies = [m.body(i).name for i in range(1, m.nbody)]
    start = {n: d.body(n).xpos.copy() for n in bodies}
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    moved = {n: float(np.linalg.norm(d.body(n).xpos - p)) for n, p in start.items()}
    free = sum(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) >= 0 for n in names)
    print(f"wrote {out / 'scene.xml'}: {len(names)} models ({free} movable), dropped {len(drop)}")
    for n, x in moved.items():
        if x > 0.02:
            print(f"  WARNING: {n} moves {x * 100:.0f} cm by itself; its collision boxes may overlap something")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
