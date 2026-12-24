"""Walks play.py's Pioneer to a point in the room, around whatever stands in the way right now (furniture can have been pushed).

    guide = Guide(game, scene_dir)
    guide.to([x, y, z], "the treadmill")      # plans; guide.state: "walking", then "there", "near", "stuck" or "no way"
    game.step(*guide.way(), dt)               # every frame

The way is the shortest one that keeps some distance to things, on a grid made from the scan's floor and the shapes the physics
collides with. Pioneer stops in front of the target, in sight of it and turned to it; "near" is as close as it can get when that isn't close. If something holds it up it plans again.
"""
import heapq
import math

import cv2
import mujoco
import numpy as np

from walk_camera import load_free_map

FAST, TURN = 0.8, 1.6                       # m/s, rad/s
CLOSE, SPACE, NEAR, FAR = 0.29, 0.44, 1.7, 3.0         # nearest it passes things, room it needs to stop and turn, "there", "near"


def outline(m, d, g):
    """A solid geom's corners in the world, or None if Pioneer can walk over or under it."""
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]]
    elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        v = np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T * m.geom_size[g]
    else:
        return None
    v = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    return v if v[:, 2].max() > 0.06 and v[:, 2].min() < 1.6 else None


class Guide:
    def __init__(self, game, scene_dir, robot_dir):
        self.g, m = game, game.m
        self.state, self.name, self.path, self.goal = "idle", "", np.zeros((0, 2)), None
        self.solid = [i for i in range(m.ngeom) if m.geom_contype[i] and m.geom_bodyid[i] != m.body("pioneer").id and i not in game.mine]
        self.first = mujoco.MjData(m); mujoco.mj_forward(m, self.first)          # everything where it was scanned
        got = load_free_map(str(scene_dir), str(robot_dir))
        if got is None:                                                          # no map of the floor: the room's shapes alone
            V = np.concatenate([v for i in self.solid if (v := outline(m, self.first, i)) is not None] + [np.array([[*game.at[:2], 0]])])
            org, res = V[:, :2].min(0) - 0.5, 0.05
            got = np.ones(np.ceil((V[:, :2].max(0) + 0.5 - org) / res).astype(int), bool), org, res
        self.floor, self.org, self.res = got[0].copy(), np.asarray(got[1], float), got[2]
        self.floor |= self._under(self.first, [i for i in self.solid if m.geom_bodyid[i] in game.free])      # floor once they move
        self.walls = self._under(self.first, [i for i in self.solid if (m.geom(i).name or "").startswith("wall_")])

    def _under(self, d, geoms):
        """Cells below these shapes."""
        out = np.zeros(self.floor.shape, np.uint8)
        for i in geoms:
            v = outline(self.g.m, d, i)
            if v is not None:
                p = np.round(((v[:, :2] - self.org) / self.res - 0.5) * 16).astype(np.int32)[:, ::-1]        # a cell counts by its middle
                cv2.fillConvexPoly(out, cv2.convexHull(p), 1, shift=4)
        return out > 0

    def to(self, target, name=""):
        """Sets off for a point given where things were scanned."""
        m, t = self.g.m, np.array(target, float)
        self.name, self.carrier, best = name, None, 0.15
        away = lambda v: np.linalg.norm(np.maximum(0, np.maximum(v.min(0) - t, t - v.max(0))))
        for b in self.g.free:                                                    # part of something that can be pushed: goes with it
            V = [v for i in self.solid if m.geom_bodyid[i] == b and (v := outline(m, self.first, i)) is not None]
            if V:
                off = min(min(map(away, V)), 0.1 + away(np.concatenate(V)))       # or in the hollow of it, like under a table
                if off < best:
                    best, self.carrier = off, b
        if self.carrier is not None:
            self.offset = self.first.xmat[self.carrier].reshape(3, 3).T @ (t - self.first.xpos[self.carrier])
        self.target, self.tries = t, 0
        self._plan()
        return self.state

    def stop(self):
        self.state, self.path, self.goal = "idle", np.zeros((0, 2)), None

    @property
    def now(self):
        """Where the target is now."""
        if self.carrier is None:
            return self.target
        return self.g.d.xpos[self.carrier] + self.g.d.xmat[self.carrier].reshape(3, 3) @ self.offset

    def _plan(self):
        here, t = np.array(self.g.at[:2]), self.now[:2]
        free = self.floor & ~self._under(self.g.d, self.solid)
        room = cv2.distanceTransform(np.pad(free, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] * self.res
        P = self.org + (np.argwhere(np.ones_like(free)).reshape(*free.shape, 2) + 0.5) * self.res
        away = np.linalg.norm(P - here, axis=2)
        ok = (room > CLOSE) | ((away < 0.5) & free)                              # it may already stand close to something
        if not ok.any():
            return self._fail()
        s = np.unravel_index(np.where(ok, away, np.inf).argmin(), ok.shape)
        cost, came = self._spread(ok, 1 + 3 * np.clip((0.6 - room) / 0.3, 0, 1), s)
        off = np.linalg.norm(P - t, axis=2)
        total = np.where((room > SPACE) & (off > 0.55) & (off < FAR), cost + 4 * off, np.inf)
        for k in np.argsort(total, axis=None)[:4000]:
            c = np.unravel_index(k, ok.shape)
            if not np.isfinite(total[c]):
                break
            line = ((np.linspace(P[c], t, 60)[:-6] - self.org) / self.res).astype(int)
            line = line[((line >= 0) & (line < ok.shape)).all(1)]
            if self.walls[tuple(line.T)].any():                                  # the other side of a wall
                continue
            way = [c]
            while way[-1] != s:
                way.append(came[way[-1]])
            self.path, self.state, self.goal, self.i = self._smooth(P[tuple(np.array(way[::-1]).T)], room), "walking", P[c], 0
            self.still, self.last = 0.0, here
            return None
        self._fail()

    def _fail(self):
        self.stop(); self.state = "no way"

    def _spread(self, ok, weight, s):
        """Dijkstra from cell s: the cost to reach every cell in metres, and the cell before it."""
        cost, came, heap = np.full(ok.shape, np.inf), {}, [(0.0, s)]
        cost[s] = 0.0
        steps = [(a, b, math.hypot(a, b) * self.res) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
        while heap:
            c, p = heapq.heappop(heap)
            if c > cost[p]:
                continue
            for a, b, far in steps:
                q = (p[0] + a, p[1] + b)
                if 0 <= q[0] < ok.shape[0] and 0 <= q[1] < ok.shape[1] and ok[q]:
                    n = c + far * weight[q]
                    if n < cost[q]:
                        cost[q], came[q] = n, p
                        heapq.heappush(heap, (n, q))
        return cost, came

    def _smooth(self, path, room):
        """Rounds the grid's corners where there is space to."""
        p = path.copy()
        for _ in range(60):
            q = p.copy()
            q[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
            ij = np.clip(((q - self.org) / self.res).astype(int), 0, np.array(room.shape) - 1)
            fits = room[tuple(ij.T)] > CLOSE + 0.03
            p[fits] = q[fits]
        return p

    def way(self, dt=1 / 60):
        """(forward, sideways, turn) for Game.step."""
        if self.state != "walking":
            return 0.0, 0.0, 0.0
        x, y, yaw = self.g.at
        here = np.array([x, y])
        near = self.path[self.i:self.i + 40]
        self.i += int(np.linalg.norm(near - here, axis=1).argmin())
        if np.linalg.norm(self.path[self.i] - here) > 0.7:                       # someone moved it, or started over
            return self._again(count=False)
        left = np.linalg.norm(np.diff(self.path[self.i:], axis=0), axis=1).sum() + np.linalg.norm(self.path[-1] - here) * (self.i == len(self.path) - 1)
        if left < 0.06 or (left < 0.25 and self.still > 0.5):                    # here: turn to it
            t = self.now
            err = self._angle(math.atan2(t[1] - y, t[0] - x) - yaw)
            self.still += dt
            if abs(err) < 0.04 or self.still > 5:
                self.state = "there" if math.hypot(t[0] - x, t[1] - y) < NEAR else "near"
                return 0.0, 0.0, 0.0
            return 0.0, 0.0, float(np.clip(3 * err, -TURN, TURN))
        ahead = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.path[self.i:], axis=0), axis=1))]
        aim = self.path[self.i + min(int(np.searchsorted(ahead, 0.35)), len(ahead) - 1)] - here
        err = self._angle(math.atan2(aim[1], aim[0]) - yaw)
        if np.linalg.norm(here - self.last) > 0.05 or abs(err) > 0.6:
            self.still, self.last = 0.0, here
        self.still += dt
        if self.still > 1.5:
            return self._again()
        fwd = min(FAST, 0.15 + 1.5 * left) * max(0.0, math.cos(min(abs(err) * 1.6, math.pi / 2)))
        return fwd, 0.0, float(np.clip(3.5 * err, -TURN, TURN))

    def _again(self, count=True):
        self.tries += count
        if self.tries > 3:
            self.stop(); self.state = "stuck"
        else:
            self._plan()
        return 0.0, 0.0, 0.0

    @staticmethod
    def _angle(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def draw(self, scn):
        """The way still to go as dots on the floor, and a ring where Pioneer will stand."""
        if self.goal is None:
            return
        blue, rest = np.array([0.24, 0.42, 0.88, 1], np.float32), self.path[self.i:] if self.state == "walking" else self.path[:0]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rest, axis=0), axis=1))] if len(rest) else np.zeros(0)
        dots = [rest[int(np.searchsorted(s, u))] for u in np.arange(0.35, s[-1] - 0.2, 0.16)] if len(rest) else []
        a = np.linspace(0, 2 * math.pi, 25)
        ring = self.goal + 0.3 * np.stack([np.cos(a), np.sin(a)], 1)
        for i in range(len(dots) + 24):
            if scn.ngeom >= scn.maxgeom:
                return
            o = scn.geoms[scn.ngeom]
            if i < len(dots):
                mujoco.mjv_initGeom(o, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.032, 0.032, 0.004]), np.r_[dots[i], 0.012], np.eye(3).ravel(), blue)
            else:
                k = i - len(dots)
                mujoco.mjv_initGeom(o, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), blue)
                mujoco.mjv_connector(o, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.011, np.r_[ring[k], 0.015], np.r_[ring[k + 1], 0.015])
            o.emission = 0.6
            scn.ngeom += 1
