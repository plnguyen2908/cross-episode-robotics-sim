"""Oracle floor routing for LinearBot house datagen.

The grid is rasterized from the compiled scene's collision geometry, so it covers
every room count and furniture arrangement. Datagen may use simulator state;
physics contact remains the authority while the base follows a route.
"""

import heapq

import mujoco as mj
import numpy as np
from scipy import ndimage

RESOLUTION = 0.04
# Ignore floor slabs and anything above the mast.
BAND = (0.03, 1.85)
STEPS = [(dx, dy, np.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]


def _corners(m, d, g):
    a = m.geom_aabb[g]
    R = d.geom_xmat[g].reshape(3, 3)
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return d.geom_xpos[g] + (a[:3] + signs * a[3:]) @ R.T


def _hull(points):
    points = sorted(set(map(tuple, np.round(points, 5))))
    if len(points) < 3:
        return np.array(points)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and np.cross(np.subtract(out[-1], out[-2]), np.subtract(p, out[-2])) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(points), half(points[::-1])
    return np.array(lower[:-1] + upper[:-1])


class FloorGrid:
    def __init__(self, m, d, skip_bodies=(), bounds=None, robot_prefix="robot_0/"):
        self.m = m
        skip = set(skip_bodies)
        polygons = []
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        for g in range(m.ngeom):
            if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] in (
                mj.mjtGeom.mjGEOM_PLANE,
                mj.mjtGeom.mjGEOM_HFIELD,
            ):
                continue
            body = m.geom_bodyid[g]
            if body in skip or m.body(body).name.startswith(robot_prefix):
                continue
            c = _corners(m, d, g)
            if c[:, 2].max() < BAND[0] or c[:, 2].min() > BAND[1]:
                continue
            polygons.append(_hull(c[:, :2]))
            lo, hi = np.minimum(lo, c[:, :2].min(0)), np.maximum(hi, c[:, :2].max(0))
        if bounds is not None:
            lo, hi = np.asarray(bounds[:2]), np.asarray(bounds[2:])
        self.origin = lo - 0.5
        shape = np.ceil((hi + 0.5 - self.origin) / RESOLUTION).astype(int)
        self.blocked = np.zeros(shape, bool)
        for poly in polygons:
            self._fill(poly)
        # Metres to the nearest blocked cell centre.
        self.clearance = ndimage.distance_transform_edt(~self.blocked) * RESOLUTION

    def _fill(self, poly):
        if len(poly) < 3:
            return
        i0 = np.clip(np.floor((poly.min(0) - self.origin) / RESOLUTION).astype(int), 0, None)
        i1 = np.minimum(np.ceil((poly.max(0) - self.origin) / RESOLUTION).astype(int) + 1, self.blocked.shape)
        if np.any(i1 <= i0):
            return
        xs = self.origin[0] + (np.arange(i0[0], i1[0]) + 0.5) * RESOLUTION
        ys = self.origin[1] + (np.arange(i0[1], i1[1]) + 0.5) * RESOLUTION
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        inside = np.ones(X.shape, bool)
        # Counter-clockwise hull: a point is inside when left of every edge.
        # Grow by half a cell so thin panels still rasterize.
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            edge = b - a
            n = np.hypot(*edge)
            if n < 1e-9:
                continue
            inside &= (edge[0] * (Y - a[1]) - edge[1] * (X - a[0])) / n >= -RESOLUTION / 2
        self.blocked[i0[0] : i1[0], i0[1] : i1[1]] |= inside

    def cell(self, xy):
        return tuple(np.clip(((np.asarray(xy) - self.origin) / RESOLUTION).astype(int), 0, np.array(self.blocked.shape) - 1))

    def point(self, cell):
        return self.origin + (np.asarray(cell) + 0.5) * RESOLUTION

    def free(self, xy, radius):
        return self.clearance[self.cell(xy)] > radius

    def nearest_free(self, xy, radius, limit=1.0):
        c = np.array(self.cell(xy))
        r = int(limit / RESOLUTION)
        window = self.clearance[
            max(0, c[0] - r) : c[0] + r + 1,
            max(0, c[1] - r) : c[1] + r + 1,
        ]
        ok = np.argwhere(window > radius)
        if not len(ok):
            return None
        ok = ok + [max(0, c[0] - r), max(0, c[1] - r)]
        best = ok[np.argmin(np.sum((ok - c) ** 2, axis=1))]
        return self.point(best)

    def line_free(self, a, b, radius):
        n = max(2, int(np.linalg.norm(np.subtract(b, a)) / (RESOLUTION / 2)))
        return all(self.free(p, radius) for p in np.linspace(a, b, n))

    def route(self, start, goal, radius):
        """A* over cells with clearance above `radius`, preferring wide aisles."""
        s, g = self.cell(start), self.cell(goal)
        ok = self.clearance > radius
        if not ok[s] or not ok[g]:
            return None
        bonus = np.clip(0.9 - self.clearance, 0, None) * 4
        frontier = [(0.0, s)]
        cost = {s: 0.0}
        parent = {s: None}
        gx = np.array(g)
        while frontier:
            _, c = heapq.heappop(frontier)
            if c == g:
                break
            for dx, dy, step in STEPS:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < ok.shape[0] and 0 <= n[1] < ok.shape[1]) or not ok[n]:
                    continue
                new = cost[c] + step * (1 + bonus[n])
                if new < cost.get(n, np.inf):
                    cost[n] = new
                    parent[n] = c
                    heapq.heappush(frontier, (new + np.hypot(*(gx - n)), n))
        if g not in parent:
            return None
        cells = []
        c = g
        while c is not None:
            cells.append(c)
            c = parent[c]
        points = [self.point(c) for c in cells[::-1]]
        points[0], points[-1] = np.asarray(start, float), np.asarray(goal, float)
        # Keep only the waypoints needed for collision-free straight segments.
        out = [points[0]]
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not self.line_free(points[i], points[j], radius):
                j -= 1
            out.append(points[j])
            i = j
        return out

    # Oriented footprints: plan translation at a fixed heading, turn only where the
    # swept outline is clear.
    def footprint_cells(self, outline, angle=0.0):
        c, s = np.cos(angle), np.sin(angle)
        hull = _hull(np.asarray(outline) @ np.array([[c, s], [-s, c]]))
        lo = np.floor(hull.min(0) / RESOLUTION).astype(int) - 1
        hi = np.ceil(hull.max(0) / RESOLUTION).astype(int) + 1
        X, Y = np.meshgrid(np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), indexing="ij")
        P = np.stack([X, Y], -1).reshape(-1, 2)
        inside = np.ones(len(P), bool)
        for a, b in zip(hull, np.roll(hull, -1, axis=0)):
            edge = b - a
            n = np.hypot(*edge)
            if n > 1e-9:
                q = P * RESOLUTION
                inside &= (edge[0] * (q[:, 1] - a[1]) - edge[1] * (q[:, 0] - a[0])) / n >= -RESOLUTION
        return P[inside]

    def config_blocked(self, cells):
        out = np.zeros_like(self.blocked)
        nx, ny = self.blocked.shape
        for dx, dy in cells:
            # Base at x collides when x + offset is blocked.
            src = self.blocked[max(0, dx) : nx + min(0, dx), max(0, dy) : ny + min(0, dy)]
            out[max(0, -dx) : nx + min(0, -dx), max(0, -dy) : ny + min(0, -dy)] |= src
        return out

    def turn_clear(self, xy, outline, a0, a1):
        c = np.array(self.cell(xy))
        delta = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        for t in np.linspace(0, 1, max(2, int(abs(delta) / np.radians(5)) + 2)):
            cells = self.footprint_cells(outline, delta * t) + c
            if (cells < 0).any() or (cells >= self.blocked.shape).any() or self.blocked[cells[:, 0], cells[:, 1]].any():
                return False
        return True

    def _search(self, ok, s, goal=None):
        """Dijkstra from s over ok cells; returns cost and parent maps."""
        bonus = np.clip(0.6 - self.clearance, 0, None) * 4
        cost = {s: 0.0}
        parent = {s: None}
        frontier = [(0.0, s)]
        g = None if goal is None else np.array(goal)
        while frontier:
            f, c = heapq.heappop(frontier)
            if goal is not None and c == goal:
                break
            for dx, dy, step in STEPS:
                n = (c[0] + dx, c[1] + dy)
                if not (0 <= n[0] < ok.shape[0] and 0 <= n[1] < ok.shape[1]) or not ok[n]:
                    continue
                new = cost[c] + step * (1 + bonus[n])
                if new < cost.get(n, np.inf):
                    cost[n] = new
                    parent[n] = c
                    h = 0 if g is None else np.hypot(*(g - n))
                    heapq.heappush(frontier, (new + h, n))
        return cost, parent

    def _cells_path(self, parent, c):
        out = []
        while c is not None:
            out.append(c)
            c = parent[c]
        return out[::-1]

    def _shortcut(self, cells, ok):
        def clear(a, b):
            n = max(2, int(np.hypot(*np.subtract(b, a)) * 2))
            return all(ok[tuple(np.round(p).astype(int))] for p in np.linspace(a, b, n))

        out = [cells[0]]
        i = 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not clear(cells[i], cells[j]):
                j -= 1
            out.append(cells[j])
            i = j
        return out

    def oriented_route(self, start, goal, outline, a0, a1):
        """Translate at heading a0, turn once to a1 at a clear cell, translate at a1.

        `outline` holds planar robot/payload points relative to the base at heading a0.
        Returns [(xy, yaw), ...] or None.
        """
        free0 = ~self.config_blocked(self.footprint_cells(outline, 0.0))
        free1 = ~self.config_blocked(self.footprint_cells(outline, a1 - a0))
        s, g = self.cell(start), self.cell(goal)
        if not free0[s] or not free1[g]:
            return None
        cost0, parent0 = self._search(free0, s)
        cost1, parent1 = self._search(free1, g)
        both = sorted((cost0[c] + cost1[c], c) for c in cost0.keys() & cost1.keys())
        for _, c in both[:400]:
            if self.turn_clear(self.point(c), outline, 0.0, a1 - a0):
                first = self._shortcut(self._cells_path(parent0, c), free0)
                second = self._shortcut(self._cells_path(parent1, c)[::-1], free1)
                route = [(self.point(p), a0) for p in first[1:]] + [(self.point(c), a1)]
                route += [(self.point(p), a1) for p in second[1:]]
                route[-1] = (np.asarray(goal, float), a1)
                return route
        return self.multi_turn_route(start, goal, outline, a0, a1)

    def multi_turn_route(self, start, goal, outline, a0, a1, headings=8, samples=60):
        """Fallback when one turn is not enough (several doorways at different angles): translate at fixed
        headings and turn in place only where the swept outline is clear. Nodes are connected components of
        the clear floor per heading; fewest turns first."""
        angles = [a0, a1] + [a0 + 2 * np.pi * k / headings for k in range(1, headings)]
        free = [~self.config_blocked(self.footprint_cells(outline, h - a0)) for h in angles]
        labels = [ndimage.label(f, structure=np.ones((3, 3)))[0] for f in free]
        s, g = self.cell(start), self.cell(goal)
        if not free[0][s] or not free[1][g]:
            return None
        rng = np.random.default_rng(0)
        bridges = {}   # (i, comp_i, j, comp_j) -> clear turning cell

        def neighbours(i, ci):
            out = []
            cells = np.argwhere(labels[i] == ci)
            for j in range(len(angles)):
                if j == i:
                    continue
                both = cells[labels[j][cells[:, 0], cells[:, 1]] > 0]
                if not len(both):
                    continue
                comps = labels[j][both[:, 0], both[:, 1]]
                for cj in np.unique(comps):
                    key = (i, ci, j, int(cj))
                    if key not in bridges:
                        pool = both[comps == cj]
                        pick = pool[rng.choice(len(pool), min(samples, len(pool)), replace=False)]
                        # Prefer roomy cells for turning.
                        pick = pick[np.argsort(-self.clearance[pick[:, 0], pick[:, 1]])]
                        bridges[key] = next((tuple(c) for c in pick
                                             if self.turn_clear(self.point(tuple(c)), outline, angles[i] - a0, angles[j] - a0)), None)
                    if bridges[key] is not None:
                        out.append((j, int(cj), bridges[key]))
            return out

        startn, goaln = (0, int(labels[0][s])), (1, int(labels[1][g]))
        prev = {startn: None}
        queue = [startn]
        while queue and goaln not in prev:
            nxt = []
            for node in queue:
                for j, cj, cell in neighbours(*node):
                    if (j, cj) not in prev:
                        prev[(j, cj)] = (node, cell)
                        nxt.append((j, cj))
            queue = nxt
        if goaln not in prev:
            return None
        chain = []
        node = goaln
        while prev[node] is not None:
            parent, cell = prev[node]
            chain.append((parent, node, cell))
            node = parent
        chain.reverse()
        route, here = [], s
        for (i, _), (j, _), cell in chain:
            cost, parent = self._search(free[i], here, cell)
            cells = self._shortcut(self._cells_path(parent, cell), free[i])
            route += [(self.point(p), angles[i]) for p in cells[1:]] + [(self.point(cell), angles[j])]
            here = cell
        cost, parent = self._search(free[1], here, g)
        if g not in parent:
            return None
        cells = self._shortcut(self._cells_path(parent, g), free[1])
        route += [(self.point(p), a1) for p in cells[1:]]
        if not route:
            route = [(np.asarray(goal, float), a1)]
        route[-1] = (np.asarray(goal, float), a1)
        return route

    # Forward-facing travel (demo100, user 2026-12-13: the base must not drive sideways or backward between rooms).
    # LinearBot's front (nav camera) points along yaw - pi/2. Legs are straight drives along the heading; the base
    # turns in place only where the swept outline is clear.
    @staticmethod
    def forward_yaw(a, b):
        d = np.subtract(b, a)
        return float(np.arctan2(d[1], d[0]) + np.pi / 2)

    def _blocked_for(self, offsets):
        """Base cells whose footprint (cell offsets) hits an obstacle (FFT dilation; same result as config_blocked)."""
        from scipy.signal import fftconvolve

        offsets = np.unique(np.asarray(offsets), axis=0)
        lo = offsets.min(0)
        k = np.zeros(offsets.max(0) - lo + 1, np.float32)
        k[tuple((offsets - lo).T)] = 1
        pad = np.abs(offsets).max() + 1
        b = np.pad(self.blocked, pad, constant_values=True).astype(np.float32)
        # out[x] = OR_o b[x + o]: correlation of b with the footprint kernel.
        full = fftconvolve(b, k[::-1, ::-1], mode="full") > 0.5
        # full[i] = sum_m b[i - K + 1 + m] k[m] (K = kernel shape); out[x] needs b[x + pad + lo + m] -> i = x + pad + lo + K - 1.
        sx, sy = self.blocked.shape
        i0, j0 = pad + lo[0] + k.shape[0] - 1, pad + lo[1] + k.shape[1] - 1
        return full[i0:i0 + sx, j0:j0 + sy]

    def leg_clear(self, a, b, outline, rel):
        """Straight drive a->b with the outline rotated by rel stays clear."""
        cells = self.footprint_cells(outline, rel)
        n = max(2, int(np.linalg.norm(np.subtract(b, a)) / RESOLUTION) + 1)
        for p in np.linspace(a, b, n):
            q = cells + np.array(self.cell(p))
            if (q < 0).any() or (q >= self.blocked.shape).any() or self.blocked[q[:, 0], q[:, 1]].any():
                return False
        return True

    def forward_route(self, start, goal, outline, a0, a1, turn_cost=0.5, max_expand=4_000_000, slack=np.radians(23),
                      squeeze=np.radians(60), squeeze_cost=4.0, reverse_cost=25.0):
        """Lattice search over (cell, 16 headings): drive one cell in a grid direction within `slack` of straight
        ahead (squeezes past door frames may need a few degrees), or turn 22.5 deg in place where the swept outline
        is clear; then straight-ahead any-angle smoothing. Returns [(xy, yaw), ...] or None."""
        start, goal = np.asarray(start, float), np.asarray(goal, float)
        if np.linalg.norm(goal - start) < 0.06:
            return [(goal, a1)] if self.turn_clear(start, outline, 0.0, a1 - a0) else None
        # 16 global headings plus the fixed-heading planner's set (current yaw and goal yaw in 45 deg steps): some
        # doorway squeezes fit only in a narrow heading band (demo100 Archive Storage 0: ~39 deg, not 22.5/45).
        cand = [k * np.pi / 8 for k in range(16)] + [(a0 + k * np.pi / 4) for k in range(8)] + [(a1 + k * np.pi / 4) for k in range(8)]
        cand = sorted({round(float(y % (2 * np.pi)), 4) for y in cand})
        yaws = [y for i, y in enumerate(cand) if i == 0 or y - cand[i - 1] > np.radians(3)]
        H = len(yaws)
        rel = lambda y: (y - a0 + np.pi) % (2 * np.pi) - np.pi
        moves = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        allowed = []
        for y in yaws:
            f = np.array([np.sin(y), -np.cos(y)])          # forward = (sin yaw, -cos yaw)
            ok = []
            for dx, dy in moves:
                dev = np.arccos(np.clip((f @ np.array([dx, dy])) / np.hypot(dx, dy), -1, 1))
                if dev <= slack + 1e-6:
                    ok.append((dx, dy, np.hypot(dx, dy) * (1 + 0.6 * dev)))
                elif dev <= squeeze + 1e-6:      # angled drive, only where nothing straighter fits
                    ok.append((dx, dy, np.hypot(dx, dy) * squeeze_cost * (1 + dev)))
                elif dev >= np.pi - slack - 1e-6:   # short reverse (e.g. a start facing a wall), last resort
                    ok.append((dx, dy, np.hypot(dx, dy) * reverse_cost))
            allowed.append(ok)
        free = [~self._blocked_for(self.footprint_cells(outline, rel(y))) for y in yaws]
        sweep = []
        for k in range(H):
            span = (yaws[(k + 1) % H] - yaws[k]) % (2 * np.pi)
            cells = np.concatenate([self.footprint_cells(outline, rel(yaws[k]) + t)
                                    for t in np.linspace(0, span, max(2, int(span / np.radians(5)) + 2))])
            sweep.append(~self._blocked_for(cells))      # turn k -> k+1 clear
        bonus = np.clip(0.6 - self.clearance, 0, None) * 4
        s, g = self.cell(start), self.cell(goal)
        s, g = (int(s[0]), int(s[1])), (int(g[0]), int(g[1]))
        nx, ny = self.blocked.shape
        cost = np.full((nx, ny, H), np.inf)
        parent = {}
        frontier = []
        for k in range(H):
            if self.turn_clear(start, outline, 0.0, rel(yaws[k])):
                c0 = turn_cost * abs(rel(yaws[k])) / (np.pi / 8)
                cost[s][k] = c0
                parent[(s, k)] = None
                heapq.heappush(frontier, (c0 + np.hypot(g[0] - s[0], g[1] - s[1]), c0, s, k))
        ends = {k for k in range(H) if free[k][g] and self.turn_clear(goal, outline, rel(yaws[k]), rel(a1))}
        if not ends or not frontier:
            # v3 2026-12-16: nothing can start or finish -- the full search would only exhaust max_expand (minutes)
            self.forward_debug = dict(expanded=0, found=False, headings=H, start_headings=len(frontier), goal_headings=len(ends))
            return None
        done, n = None, 0
        while frontier and n < max_expand:
            f, c, cell, k = heapq.heappop(frontier)
            if c > cost[cell][k]:
                continue
            n += 1
            if cell == g and k in ends:
                done = (cell, k)
                break
            succ = []
            for dx, dy, step in allowed[k]:
                nb = (cell[0] + dx, cell[1] + dy)
                if 0 <= nb[0] < nx and 0 <= nb[1] < ny and free[k][nb]:
                    succ.append((nb, k, step * (1 + bonus[nb])))
            if sweep[k][cell]:
                succ.append((cell, (k + 1) % H, turn_cost))
            if sweep[(k - 1) % H][cell]:
                succ.append((cell, (k - 1) % H, turn_cost))
            for nc, nk, step in succ:
                new = c + step
                if new < cost[nc][nk]:
                    cost[nc][nk] = new
                    parent[(nc, nk)] = (cell, k)
                    heapq.heappush(frontier, (new + np.hypot(g[0] - nc[0], g[1] - nc[1]), new, nc, nk))
        self.forward_debug = dict(expanded=n, found=done is not None, headings=H)
        if done is None:
            return None
        chain = [done]
        while parent[chain[-1]] is not None:
            chain.append(parent[chain[-1]])
        chain.reverse()
        # Lattice legs: [point where the leg starts, yaw held, point where it ends]; a leg ends where the heading or
        # the move direction changes. The first leg starts at the exact start, the last ends at the exact goal.
        legs, here = [], start
        for i in range(1, len(chain)):
            (c_, k_), (c2, k2) = chain[i - 1], chain[i]
            if c2 == c_:
                continue                                   # turn in place: next leg carries the new yaw
            d = (c2[0] - c_[0], c2[1] - c_[1])
            if legs and legs[-1][1] == k2 and legs[-1][3] == d:
                legs[-1][2] = self.point(c2)
            else:
                legs.append([here if not legs else legs[-1][2], k2, self.point(c2), d])
        if not legs:
            return [(goal, a1)]
        legs[-1][2] = goal
        unwrap = lambda y, ref: ref + ((y - ref + np.pi) % (2 * np.pi) - np.pi)
        # Smoothing: from `here`, drive straight ahead to the farthest leg end whose leg and turn-in-place are clear;
        # otherwise take the next lattice leg as planned (its yaw is within `slack` of its direction).
        route, here, heading, i = [], start, a0, 0
        ends_pts = [l[2] for l in legs]
        while i < len(legs):
            step = None
            for j in range(len(legs) - 1, i - 1, -1):
                if np.linalg.norm(ends_pts[j] - here) < 0.03:
                    continue
                y = unwrap(self.forward_yaw(here, ends_pts[j]), heading)
                if not self.turn_clear(here, outline, rel(heading), rel(y)) or not self.leg_clear(here, ends_pts[j], outline, rel(y)):
                    continue
                if j == len(legs) - 1 and not self.turn_clear(goal, outline, rel(y), rel(a1)):
                    continue
                if j < len(legs) - 1 and not self.turn_clear(ends_pts[j], outline, rel(y), rel(unwrap(yaws[legs[j + 1][1]], y))):
                    continue      # keep the planned next leg reachable from where the shortcut ends
                step = (j, y)
                break
            if step is None:
                # The planned lattice leg: its turns were checked on the swept-outline maps and shortcuts only end
                # where the turn onto it is clear, so it is taken as planned (exact re-checks differ by a cell).
                step = (i, unwrap(yaws[legs[i][1]], heading))
            j, y = step
            route.append((here, y))
            route.append((ends_pts[j], y))
            here, heading, i = ends_pts[j], y, j + 1
        route.append((goal, unwrap(a1, heading)))
        return route

    def open_side(self, xy, radius, reach=1.2):
        """Axis direction from xy toward the nearest base-clear floor."""
        best = None
        for direction in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for t in np.arange(0.1, reach, RESOLUTION):
                if self.free(np.asarray(xy) + t * np.asarray(direction), radius):
                    if best is None or t < best[0]:
                        best = (t, np.asarray(direction, float))
                    break
        return None if best is None else best[1]
