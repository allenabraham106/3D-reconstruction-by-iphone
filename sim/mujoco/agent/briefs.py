"""Prepares everything the furniture agent needs: <scan>/<tag>_furniture with a brief and pictures of each object.

  python briefs.py <scan_dir> <objects_dir> <tag>
"""
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pose_agreement(kit, scan):
    """Per frame: how well the photo matches the scan seen from its pose (correlation of brightness). Low = bad pose."""
    import cv2
    import numpy as np
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(scan / "robot" / "mesh_metric.ply"))
    world = o3d.t.geometry.RaycastingScene(); world.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    grey = np.asarray(mesh.vertex_colors)[np.asarray(mesh.triangles)].mean(1) @ [0.3, 0.59, 0.11]
    out = []
    for i, c in enumerate(kit.cams()):
        R = np.array(c["R"]); o = -np.array(c["t"]) @ R
        u, v = np.meshgrid(np.linspace(0, c["w"] - 1, 96), np.linspace(0, c["h"] - 1, 72))
        d = np.stack([(u - c["w"] / 2) / c["fx"], (v - c["h"] / 2) / c["fy"], np.ones_like(u)], -1) @ R
        hit = world.cast_rays(o3d.core.Tensor(np.concatenate([np.broadcast_to(o, d.shape), d], -1).astype(np.float32)))
        ok = np.isfinite(hit["t_hit"].numpy())
        photo = cv2.GaussianBlur(cv2.cvtColor(kit.frame(i), cv2.COLOR_BGR2GRAY), (0, 0), 4)[v.astype(int), u.astype(int)]
        out.append(float(np.corrcoef(photo[ok], grey[hit["primitive_ids"].numpy()[ok]])[0, 1]) if ok.sum() > 500 else 0.0)
    return np.nan_to_num(out)


def main(scan, objects, tag):
    scan, objects = Path(scan).resolve(), Path(objects).resolve()
    work = scan / f"{tag}_furniture"
    for d in ("models", "items", "built"):
        (work / d).mkdir(parents=True, exist_ok=True)
    if not (work / "brief.json").exists():
        (work / "brief.json").write_text('{"objects": {}}')
    os.environ["FURNITURE_WORK"] = str(work)
    sys.path.insert(0, str(HERE))
    import cv2
    import numpy as np
    import kit

    info = json.loads((objects / "objects.json").read_text())
    z = np.load(objects / "objects.npz")
    vox = float(z["voxel_size"])
    pos = np.array([-np.array(c["t"]) @ np.array(c["R"]) for c in kit.CAMS])
    sharp = np.array([min(cv2.Laplacian(cv2.cvtColor(kit.frame(i), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var(), 150) for i in range(len(kit.CAMS))])
    agree = pose_agreement(kit, scan)
    bad = [int(i) for i in np.flatnonzero(agree < 0.3)]
    print(f"{len(bad)} of {len(agree)} frames have poses that do not match the scan: not used")
    brief = {"bad_frames": bad, "objects": {}}
    for o in info:
        if o["label"] == "door":                                     # part of the walls, painted by the pipeline
            continue
        pts = (z["keys"][z["owner"] == o["id"]] + 0.5) * vox
        score, views = np.zeros(len(kit.CAMS)), []
        for i in range(len(kit.CAMS)):
            uv, depth = kit.project(i, pts)
            w, h = kit.CAMS[i]["w"], kit.CAMS[i]["h"]
            if kit._turns(i) % 2:
                w, h = h, w
            seen = (depth > 0.2) & (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
            d = np.linalg.norm(pos[i] - pts.mean(0))
            score[i] = seen.mean() ** 2 * (0.3 + sharp[i] / 150) / max(d, 1.2)
        angle = np.arctan2(*(pos[:, :2] - pts.mean(0)[:2]).T[::-1])
        for i in np.argsort(-score):                                 # best first, from different sides
            if score[i] <= 0 or len(views) == 6:
                break
            if int(i) in bad:
                continue
            if all(abs(np.angle(np.exp(1j * (angle[i] - angle[j])))) > 0.35 or abs(int(i) - int(j)) > 40 for j in views):
                views.append(int(i))
        item = work / "items" / o["name"]; item.mkdir(exist_ok=True)
        for i in views:
            im = kit.upright(i)
            uv, depth = kit.project(i, pts)
            for u, v in uv[depth > 0.2][::4].astype(int):
                cv2.circle(im, (int(u), int(v)), 2, (0, 255, 255), -1)
            cv2.imwrite(str(item / f"{i}.jpg"), im)
        brief["objects"][o["name"]] = dict(label=o["label"], movable=o["movable"], center=o["center"], size=o["size"],
                                           frames=views, pictures=f"items/{o['name']}/")
    (work / "brief.json").write_text(json.dumps(brief, indent=1))

    step = max(len(kit.CAMS) // 40, 1)                               # the whole video, to spot what the detector missed
    tiles = []
    for i in range(0, len(kit.CAMS), step):
        im = kit.upright(i)
        im = cv2.resize(im, (int(im.shape[1] * 320 / im.shape[0]), 320))
        im = cv2.copyMakeBorder(im, 0, 0, 0, max(428 - im.shape[1], 0), 0)[:, :428]
        cv2.putText(im, str(i), (6, 24), 0, .8, (0, 255, 255), 2)
        tiles.append(im)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(work / "overview.jpg"), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
    shutil.copy(HERE / "FURNITURE_AGENT.md", work / "START_HERE.md")
    guide = (work / "START_HERE.md").read_text(encoding="utf-8")
    repo = HERE.parents[2]
    python = Path(sys.executable).as_posix()
    for key, value in (("{WORK}", work.as_posix()), ("{SCAN}", scan.as_posix()), ("{PYTHON}", python), ("{TAG}", tag),
                       ("{TOOL}", (HERE / "tool.py").as_posix()), ("{KIT}", (HERE / "kit.py").as_posix()), ("{REPO}", repo.as_posix())):
        guide = guide.replace(key, value)
    (work / "START_HERE.md").write_text(guide, encoding="utf-8")
    print(f"briefs for {len(brief['objects'])} objects -> {work}")
    return work


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
