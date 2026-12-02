"""Centre, size and an 'inside the room' test for a built scene (reads its footprint.npz)."""
import numpy as np


def scene_info(D):
    """Returns (cx, cy, extent_m, inside(xy) -> bool, dirs: list of unit xy vectors to throw balls along)."""
    fp = np.load(f"{D}/footprint.npz"); env = fp["env"]; org = fp["origin"]; res = float(fp["res"])
    near = env.copy()
    for _ in range(3):                       # dilate by 3 cells (numpy only, so no scipy is needed to check a scene)
        p = np.pad(near, 1)
        near = p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]
    cells = np.argwhere(env)
    mid = cells.mean(axis=0)
    ix, iy = cells[np.argmin(np.linalg.norm(cells - mid, axis=1))]

    def inside(p):
        i, j = int((p[0] - org[0]) / res), int((p[1] - org[1]) / res)
        return 0 <= i < env.shape[0] and 0 <= j < env.shape[1] and bool(near[i, j])

    dirs = [np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    return org[0] + (ix + 0.5) * res, org[1] + (iy + 0.5) * res, max(env.shape) * res, inside, dirs
