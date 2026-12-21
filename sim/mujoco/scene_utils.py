"""Shared helpers for the scene builder: scan-mesh cleanup, decimation, the flat-colour-per-face OBJ writer
(MuJoCo meshes do not read vertex colours), and the occupancy-map reader."""
import cv2
import numpy as np
import fast_simplification


def clean_mesh(m, floor_cut=-0.10, min_component_frac=0.004):
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    col = np.asarray(m.visual.vertex_colors)[:, :3]
    keep = np.all(v[f][:, :, 2] >= floor_cut, axis=1)          # drop reflections below the floor
    f = f[keep]
    # keep only sizeable connected pieces (removes floaters)
    n = len(v)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    fl = lab[f[:, 0]]
    sizes = np.bincount(fl)
    big = sizes >= max(50, min_component_frac * len(f))
    f = f[big[fl]]
    return v, f, col, int(len(keep) - keep.sum()), int((~big).sum())


def decimate(v, f, col, n_faces):
    if len(f) <= n_faces:
        return v, f, col
    red = 1.0 - n_faces / len(f)
    v2, f2 = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_reduction=red, agg=5)
    # colours for the new vertices: nearest original vertex
    from scipy.spatial import cKDTree
    _, nn = cKDTree(v).query(v2)
    return v2.astype(np.float64), f2, col[nn]


def write_textured_obj(path_obj, path_png, v, f, col):
    """Flat colour per face: every face gets one texel of an atlas, all 3 of its vertices point at that texel's centre."""
    nf = len(f)
    side = int(np.ceil(np.sqrt(nf)))
    fc = col[f].mean(axis=1)                       # (nf, 3) mean vertex colour
    atlas = np.zeros((side * side, 3), np.uint8)
    atlas[:nf] = np.clip(fc, 0, 255).astype(np.uint8)
    atlas = atlas.reshape(side, side, 3)
    cv2.imwrite(str(path_png), atlas[:, :, ::-1])  # PNG, BGR order for OpenCV
    ii = np.arange(nf)
    u = ((ii % side) + 0.5) / side
    t = 1.0 - ((ii // side) + 0.5) / side          # OBJ v axis points up
    with open(path_obj, "w") as fh:
        fh.write("o room\n")
        vv = v[f].reshape(-1, 3)                   # duplicated: 3 vertices per face
        np.savetxt(fh, vv, fmt="v %.4f %.4f %.4f")
        vt = np.repeat(np.stack([u, t], axis=1), 3, axis=0)
        np.savetxt(fh, vt, fmt="vt %.6f %.6f")
        k = np.arange(1, 3 * nf + 1).reshape(nf, 3)
        for a, b, c in k:
            fh.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return side


def read_map(robot_dir, name="occupancy_with_inferred"):
    """Occupancy map as (free, occ) boolean arrays indexed [ix, iy] (x right, y up), plus resolution and origin."""
    img = cv2.imread(str(robot_dir / f"{name}.pgm"), cv2.IMREAD_UNCHANGED)
    res, origin = None, None
    for line in (robot_dir / f"{name}.yaml").read_text().splitlines():
        if line.startswith("resolution:"):
            res = float(line.split(":")[1])
        if line.startswith("origin:"):
            origin = [float(x) for x in line.split("[")[1].split("]")[0].split(",")]
    grid = img[::-1].T                      # rows are top-down in the pgm: flip to y up, then index [ix, iy]
    return grid >= 250, grid <= 50, res, np.array(origin[:2])


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r
