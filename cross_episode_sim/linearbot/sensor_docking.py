"""LinearBot object approach (docking) from onboard views only.

Brings the base from a few metres away to the stand-off every LinearBot sensor pick succeeded from: the object 0.50 m
straight ahead of the base, the base square to the robot-side edge of the support (counter/table top).

Inputs: the pointer + FastSAM detections and depth of the base-fixed nav camera and the lift-borne head camera (base
frame), and the robot's own kinematics (collision geometry at its encoder posture). The holonomic base is moved by
relative steps from its own last command; the target is re-detected after every step, so command-tracking error never
accumulates into the dock. No simulator object, scene or world-pose truth is read.

Each step is checked against the observed 3-D points with the robot's own collision geometry (swept in 4 cm / 3 deg
samples, 3 cm margin). Unobserved space is not treated as free beyond what the current views show; the approach stops
('blocked') rather than drive through an obstacle it can see.
"""
import math
import re
import numpy as np
from scipy.spatial import cKDTree

from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET

NAV_FROM_BODY = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, .127], [0, 0, 0, 1]])   # sensors/linearbot_onboard.py


def _rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])



SMALL_TARGET_M = .3      # target extent: an object, not a support/receptacle
TRACK_JUMP_M = .15       # m: a small target 'moving' this far between looks is a different object
OBJECT_DOCK_YAW_TOL = math.radians(8)
FLOOR_ITEM_Z_M, FLOOR_ITEM_WIDTH_M = .25, .40   # a wider thing standing on the floor is furniture, not an object to pick
CUP_LABELS, CUP_MAX_WIDTH_M = ('cup', 'mug'), .145
FAR_EDGE_DEG = 40.   # up to this angle to the edge (at 20.6 deg, 0.81 m was docked at: two3r186_1 t10)
FAR_EDGE_M = .70   # a receptacle edge farther ahead than this is not docked at
# With one hand full: where the object must be for the free hand (ahead, to its side), the longest step taken blind of the
# floor to get it there (at 0.17 m to the side the held bowl was 2 cm from the cup and no grasp fitted, two3r181_1), and the bearing it is kept at while driving (straight ahead the full hand hides it).
FREE_HAND_X, FREE_HAND_Y, FREE_HAND_STEP_M, FREE_HAND_BEARING = (.44, .58), (.21, .33), .45, math.radians(25)
MAX_HEIGHT_M = dict(cup=.22, mug=.22, bowl=.22)   # an object to pick standing taller than this is something else
EXPECTED_PLACE_TOL_M = 1.5   # nearest seen point of a receptacle to its remembered position
EXPECTED_TOP_TOL_M = .08
ROOM_CELLS, ROOM_CELLS_OTHER, ROOM_STEP_CELLS = 15, 10, 40   # 2 cm cells of free top near the hand's spot that count as parked; worth a side step
BROAD_TOP_M, BROAD_TOP_WITHIN_M = .15, 2.   # a receptacle's top is at least this wide; judged up to this distance (sparse farther off)
TRACK_JUMP_PER_M = .25   # plus this fraction of the last base move (odometry prediction error)

class LinearBotApproach:
    # The LinearBot oracle's default sim base speeds (linearbot/house.py drive, user 2026-12-23): smoothstep mean
    # 0.52 m/s, 0.75 rad/s empty; holding 0.30 / 0.45, and 0.22 / 0.25 for a rim pinch (it holds one thin wall and
    # swings about it). Real-robot caps are not applied in simulation.
    HELD_LINEAR_SPEED, HELD_ANGULAR_SPEED = .30, .45
    # Turning, not driving, works a pad into a pinched vessel's thin wall (depth against time in the hand: +1.6-1.9 mm over a
    # 125-145 deg docking turn at .25 rad/s, 0-0.7 mm at .09, none while driving straight); past ~4 mm the vessel hangs on
    # the open hand at the place (soup-station t9, t13, 2026-12-24).
    RIM_LINEAR_SPEED, RIM_ANGULAR_SPEED = .22, .10

    def __init__(self, skills, standoff=.50, margin=.03, linear_speed=.52, angular_speed=.75):
        self.s, self.standoff, self.margin = skills, standoff, margin
        self.linear_speed, self.angular_speed = linear_speed, angular_speed
        self.events = []

    # ------------------------------------------------------------------ robot self-model
    def robot_points(self, spacing=.03):
        """Samples filling the robot's own collision geoms in the sensor base frame (x front, floor origin).

        Mesh geoms: the convex hull of the mesh (what the simulator collides with), filled on a `spacing` grid.
        A mesh's axis-aligned box can be far larger than the part (the chassis top plate's box reached 0.40 m forward,
        the plate itself 0.19 m), which kept docking ~20 cm short. Primitive geoms: their bounding-box surface.
        """
        from scipy.spatial import Delaunay
        m, d = self.s.m, self.s.d
        base = m.body('robot_0/base').id
        T_wb = np.eye(4); T_wb[:3, :3] = d.xmat[base].reshape(3, 3); T_wb[:3, 3] = d.xpos[base]
        T_sw = NAV_FROM_BODY @ np.linalg.inv(T_wb)
        cache = getattr(type(self), '_hull_fill', {}); type(self)._hull_fill = cache
        pts = []
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if not m.body(b).name.startswith('robot_0/') or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            if m.geom_type[g] == 7:   # mjGEOM_MESH
                mid = int(m.geom_dataid[g])
                if (mid, spacing) not in cache:
                    v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
                    lo, hi = v.min(0), v.max(0)
                    axes = [np.arange(lo[i], hi[i] + spacing, spacing) for i in range(3)]
                    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
                    try:
                        inside = grid[Delaunay(v[np.unique(np.round(v / .005).astype(int), axis=0, return_index=True)[1]]).find_simplex(grid) >= 0]
                    except Exception:
                        inside = grid
                    cache[(mid, spacing)] = np.r_[inside, v[::max(1, len(v) // 400)]]   # plus hull-surface vertices
                local = cache[(mid, spacing)]
            else:
                c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                axes = [np.linspace(-1, 1, max(2, int(np.ceil(2 * h[i] / spacing)) + 1)) for i in range(3)]
                grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
                local = c + grid[(np.abs(grid) == 1).any(1)] * h
            R = d.geom_xmat[g].reshape(3, 3)
            world = d.geom_xpos[g] + local @ R.T
            pts.append(world @ T_sw[:3, :3].T + T_sw[:3, 3])
        held = self.held_ball(T_sw)
        return np.concatenate(pts + ([held] if len(held) else []))

    def held_ball(self, T_sw):
        """An object held from a pick (skills._held): its own perceived surface from that pick, carried by the holding
        hand (grasp site from the encoders; the planner's grasp frame) and voxelised to 3 cm. Part of the robot for
        sweeps and for removing its own points from the views: the head view saw the held bowl and took it for an
        obstacle beside the hand, and every turn swinging the bowl through its own place was refused (set-table t80:
        the base never turned to face the dining table)."""
        got = [self._held_ball(T_sw, h) for h in self.s.held_all() if h.get('surface') is not None]
        return np.concatenate(got) if got else np.zeros((0, 3))

    def _held_ball(self, T_sw, held):
        S = str(held.get('side', 'left'))[0].upper()
        m, d = self.s.m, self.s.d
        sid = m.site(f'robot_0/grasp_site_{S}').id
        T = np.eye(4); T[:3, :3] = d.site_xmat[sid].reshape(3, 3); T[:3, 3] = d.site_xpos[sid]
        M = T_sw @ T @ np.linalg.inv(np.asarray(held['grasp_tcp'], float))
        P = np.asarray(held['surface'], float) @ M[:3, :3].T + M[:3, 3]
        return (np.unique(np.floor(P / .03).astype(np.int32), axis=0) + .5) * .03

    # ------------------------------------------------------------------ perception
    def look(self, label, keys):
        found, scene, packet = self.s.locate(label, keys=keys)
        import imageio
        self.looks = getattr(self, 'looks', 0) + 1
        for k in keys:
            imageio.imwrite(self.s.out / f'approach_look{self.looks}_{k}.png', packet.cameras[k].rgb)
        return found, scene

    @staticmethod
    def on_broad_top(pts, width=BROAD_TOP_M, cell=.03):
        """Mask of the level points `pts` lying on a surface at least `width` across both ways. The top edge of a dining
        chair's back is as high as the table's top but a few cm deep; the robot docked at one, with the table 0.3 m
        behind it, and found no free spot (two3r199c1 t6)."""
        from scipy.ndimage import binary_closing, binary_dilation, binary_opening
        if not len(pts):
            return np.zeros(0, bool)
        r_ = int(math.ceil((width / cell - 1) / 2)); pad = r_ + 2
        lo = pts[:, :2].min(0) - pad * cell; ij = np.floor((pts[:, :2] - lo) / cell).astype(int)
        G = np.zeros(tuple(ij.max(0) + pad + 1), bool); G[tuple(ij.T)] = True
        O = binary_opening(binary_closing(G, np.ones((3, 3))), np.hypot(*np.mgrid[-r_:r_ + 1, -r_:r_ + 1]) <= r_ + .01)
        return binary_dilation(O, np.ones((3, 3)))[tuple(ij.T)]

    @staticmethod
    def support_height(scene, c, expected=None):
        near = scene[(np.linalg.norm(scene[:, :2] - c[:2], axis=1) < .25) & (scene[:, 2] < c[2] + .01) & (scene[:, 2] > .3)]
        if expected is not None:
            # the receptacle's top as observed during exploration: a dining chair's seat (0.47 m) in front of the
            # table had more points under the tracked spot than the 0.81 m top, and the dock squared up to the seat
            # (set-table t9, chain on tree 137)
            near = near[np.abs(near[:, 2] - expected) <= EXPECTED_TOP_TOL_M]
        if len(near) < 20:
            return None
        levels, counts = np.unique(np.round(near[:, 2] / .01), return_counts=True)
        return float(levels[counts.argmax()] * .01)

    @staticmethod
    def support_sides(scene, c, z):
        """Sides of the observed support top under the target, nearest the target first: [(outward normal, depth)].

        The top is the connected region of points at the support height around the target; its sides are those of
        the minimum-area rectangle around it. depth = distance from the target to that side. Sides that are not
        really observed edges (occluded, or against a wall) are rejected later by the free-floor path check.
        """
        from scipy.ndimage import label
        from scipy.spatial import ConvexHull
        u = -c[:2] / max(np.linalg.norm(c[:2]), 1e-6)
        top = scene[(np.abs(scene[:, 2] - z) < .02) & (np.linalg.norm(scene[:, :2] - c[:2], axis=1) < 2.)][:, :2]
        if len(top) < 50:
            return [(u, None, True)]
        lo = top.min(0); ij = np.floor((top - lo) / .03).astype(int)
        G = np.zeros(tuple(ij.max(0) + 1), bool); G[tuple(ij.T)] = True
        L, _ = label(G, structure=np.ones((3, 3)))
        cij = np.clip(np.floor((c[:2] - lo) / .03).astype(int), 0, np.array(G.shape) - 1)
        lab = L[tuple(cij)]
        if lab == 0:   # the target hides the top right under it: nearest labelled cell
            cells = np.argwhere(L > 0); lab = L[tuple(cells[np.linalg.norm(cells - cij, axis=1).argmin()])]
        comp = L == lab
        pts = top[comp[tuple(ij.T)]]
        if len(pts) < 50:
            return [(u, None, True)]
        # Orientation from the robot-side edge (straight line fit of the top's nearest band; qualified on counters),
        # then the rectangle's four sides. A side counts as observed when space below the top is seen just past it
        # (floor or a lower surface), not when the top only ends at the edge of the camera view.
        proj = (pts - c[:2]) @ u
        e0 = float(np.percentile(proj, 99)); band = pts[proj > e0 - .04]
        n0 = u
        if len(band) >= 15:
            _, _, vt = np.linalg.svd(band - band.mean(0), full_matrices=False)
            m = np.array([-vt[0][1], vt[0][0]]); m = m if m @ u >= 0 else -m
            if m @ u >= math.cos(math.radians(50)):
                n0 = m
        below = scene[(scene[:, 2] < z - .1) & (np.linalg.norm(scene[:, :2] - c[:2], axis=1) < 2.3)][:, :2]
        Bset = set(map(tuple, np.floor(below / .03).astype(int)))
        Cset = set(map(tuple, np.floor(pts / .03).astype(int)))
        sides = []
        for k in range(4):
            nk = _rot(k * math.pi / 2) @ n0
            pr = (pts - c[:2]) @ nk; depth = float(np.percentile(pr, 99.5))
            edge = pts[pr > depth - .04]
            if len(edge) < 5:
                continue
            probe = np.floor((edge + .06 * nk) / .03).astype(int)
            seen = sum(tuple(q) in Bset and tuple(q) not in Cset for q in probe)
            sides.append((nk, depth, bool(seen >= max(5, .4 * len(edge)))))
        # observed edges first, then (to go and look) sides whose edge is not in view; nearest edge first, with a
        # 0.15 m preference for sides facing the robot (fewer detours)
        sides.sort(key=lambda t: (not t[2], t[1] + .075 * (1 - float(t[0] @ u))))
        return sides or [(n0, e0, True)]

    @staticmethod
    def standing_height(scene, f, support_z, band=.03):
        """How far the observed object rises without a gap above its support: the detection's own points and the scene
        points straight above its centre (a cabinet over the counter is separated from it by a gap)."""
        c = np.asarray(f['centre'], float)
        own = np.asarray(f.get('points', np.zeros((0, 3))), float).reshape(-1, 3)
        column = scene[np.linalg.norm(scene[:, :2] - c[:2], axis=1) < .04]
        z = np.r_[own[:, 2], column[:, 2]] - support_z; z = z[(z > .01) & (z < .8)]
        if len(z) < 10:
            return None
        n = np.bincount((z / band).astype(int), minlength=int(.8 / band) + 2); top = np.flatnonzero(n >= 3)
        if not len(top):
            return None
        k = top[0]
        while k + 1 < len(n) and (n[k + 1] >= 3 or (k + 2 < len(n) and n[k + 2] >= 3)):
            k += 1
        return float((k + 1) * band)

    def edge_first(self, found, scene, ev):
        """Several instances in view: the one nearest its support's observed robot-facing edge first (user rule
        2026-11-12, edge objects first), then the nearest. Chosen before docking, from this look only. A bowl at the back
        of a counter (0.5 m in) left only the wall-side edge within reach and the dock aimed behind the wall (set-table
        29, LinearBot transit -> pick, 2026-12-23)."""
        ranked = []
        for f in found:
            c = f['centre']; z = self.support_height(scene, c)
            edge = self.edge_toward_robot(scene, c, z, obj=f.get('points')) if z is not None else 9.
            ranked.append((round(edge / .05), float(np.hypot(c[0], 2 * c[1])), -f['score'], len(ranked)))
        k = min(ranked)[3]
        ev['edge_first'] = [dict(centre=np.round(f['centre'], 3).tolist(), edge_m=r[0] * .05 if r[0] < 180 else None)
                            for f, r in zip(found, ranked)]
        ev['edge_first_choice'] = k
        return found[k]

    @staticmethod
    def edge_toward_robot(scene, c, z, half=.05, gap=.06, obj=None):
        """How far the support top runs from the object toward the robot (straight line, 10 cm strip): the top at the
        support height, contiguous from under the object. Local, so an L-shaped counter (one rectangle fitted to the
        whole top put a front-edge bowl 0.8 m in) does not matter."""
        u = -c[:2] / max(np.linalg.norm(c[:2]), 1e-6); w = np.array([-u[1], u[0]])
        top = scene[np.abs(scene[:, 2] - z) < .02][:, :2] - c[:2]
        along, across = top @ u, top @ w
        # the object hides the top under it: walk from its robot-side extent (its own points), not from its centre
        r0 = float(np.percentile((np.asarray(obj)[:, :2] - c[:2]) @ u, 98)) if obj is not None and len(obj) > 10 else .05
        a = np.sort(along[(np.abs(across) < half) & (along > r0 - .02)])
        if not len(a) or a[0] > r0 + gap:
            return 9.
        edge = float(a[0])
        for v in a:
            if v - edge > gap:
                break
            edge = max(edge, float(v))
        return edge

    # ------------------------------------------------------------------ motion
    def swept_clear(self, robot, tree, dx, dy, dyaw):
        steps = max(1, int(math.ceil(max(math.hypot(dx, dy) / .04, abs(dyaw) / math.radians(3)))))
        low = robot[robot[:, 2] < .35, :2]                     # base footprint (chassis level)
        r = self.turn_radius(robot) + .05; k_ = int(np.ceil(r / .05))
        start = {(i, j) for i in range(-k_, k_ + 1) for j in range(-k_, k_ + 1) if math.hypot(i + .5, j + .5) * .05 <= r}
        swept = set()
        for k in range(1, steps + 1):
            f = k / steps
            R = _rot(f * dyaw); p = robot[:, :2] @ R.T + [f * dx, f * dy]
            q = np.c_[p, robot[:, 2]]
            dist, idx_ = tree.query(q, distance_upper_bound=self.margin)
            if np.isfinite(dist).any():
                hm = np.isfinite(dist); hit = q[hm]; ob = np.asarray(tree.data)[idx_[hm]]
                self._last_block = dict(kind='obstacle', at_fraction=round(f, 2), robot_point=np.round(hit[0], 3).tolist(),
                                        n_hits=int(hm.sum()), obstacle_points=np.round(np.unique(np.round(ob, 2), axis=0)[:12], 2).tolist())
                return False
            swept.update(map(tuple, np.floor((low @ R.T + [f * dx, f * dy]) / .05).astype(int)))
        # Unseen floor is not free: the footprint may only sweep floor observed in this look (or the cells it stands on).
        new = swept - start
        if new and sum(c in self.floor_seen for c in new) < self.floor_coverage * len(new):
            self._last_block = dict(kind='unseen floor', seen=sum(c in self.floor_seen for c in new), new=len(new))
            return False
        return True

    @staticmethod
    def turn_radius(robot):
        low = robot[robot[:, 2] < .35, :2]
        return float(np.linalg.norm(low, axis=1).max())

    floor_coverage = .85
    floor_seen = frozenset()

    def observe_floor(self, scene):
        floor = scene[np.abs(scene[:, 2]) < .03]
        cells = set(map(tuple, np.floor(floor[:, :2] / .05).astype(int)))
        # a cell between observed floor cells (depth stride gaps) counts as seen
        grow = set()
        for (i, j) in cells:
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    if (i + di, j + dj) not in cells and (i + 2 * di, j + 2 * dj) in cells:
                        grow.add((i + di, j + dj))
        self.floor_seen = frozenset(cells | grow)

    def obstacles(self, scene, robot):
        pts = scene[(scene[:, 2] > .05) & (scene[:, 2] < 2.15)]
        # the head and wrist views see the robot's own arms and grippers: drop points on the robot itself
        if len(pts):
            d, _ = cKDTree(robot).query(pts, distance_upper_bound=.06)
            pts = pts[~np.isfinite(d)]
        if not len(pts):
            return cKDTree(np.zeros((1, 3)) + 1e6)
        cells = np.unique(np.floor(pts / .03).astype(int), axis=0)
        return cKDTree((cells + .5) * .03)

    @staticmethod
    def front_edge(scene, z, half=.2, bin_w=.05):
        """Front edge of a support top at height z straight ahead (base frame): its distance and its angle to the
        robot's left-right axis, from the nearest top point in each 5 cm lateral bin over |y| <= `half`."""
        top = scene[(np.abs(scene[:, 2] - z) < .02) & (scene[:, 0] > .05) & (scene[:, 0] < 1.2) & (np.abs(scene[:, 1]) <= half)]
        if len(top) < 200:
            return None
        ys, xs = [], []
        for y0 in np.arange(-half, half - 1e-9, bin_w):
            b = top[(top[:, 1] >= y0) & (top[:, 1] < y0 + bin_w)]
            if len(b) >= 10:
                ys.append(y0 + bin_w / 2); xs.append(float(np.percentile(b[:, 0], 2)))
        if len(ys) < int(round(2 * half / bin_w)) - 1:
            return None          # the top does not span the robot's front
        k, x0 = np.polyfit(ys, xs, 1)
        if float(np.max(np.abs(np.array(xs) - (k * np.array(ys) + x0)))) > .05:
            return None          # not one straight edge (a corner, a chair back)
        return dict(edge_m=round(float(x0), 3), angle_deg=round(float(np.degrees(np.arctan(k))), 1))

    def room_to_place(self, world, z):
        """Free 2 cm cells of the top at height z within 0.2 m of each holding hand's preferred release spot, as the place
        itself finds them: {side: count}. 200 recorded placements: median 29 (LinearBotPlace takes spots 0.39-0.78 m ahead)."""
        from cross_episode_sim.linearbot.sensor_place import LinearBotPlace
        s = self.s; out = {}; held, also = s._held, s._also; self._room_cells = {}
        for mine, other in ((held, also), (also, held)):
            if mine is None:
                continue
            try:
                s._held, s._also = mine, other
                place = LinearBotPlace(s); local = place.held_local(); side = mine['side']
                group = 'arm' if side == 'right' else 'left_arm'
                tcp = s.tool_frame(side, s.group(group).joint_pos)[:3, 3]
                now = local @ np.asarray(mine['grasp_tcp'], float)[:3, :3].T + tcp
                seen = s.without_also(world)
                top = seen[np.abs(seen[:, 2] - z) < .03]
                if len(top) < 50:
                    out[side] = 0; continue
                r_xy = float(np.percentile(np.linalg.norm(local[:, :2] - np.median(local[:, :2], 0), axis=1), 95))
                cells = place.free_cells(seen, float(np.median(top[:, 2])), now, r_xy)
                spot = np.array([.50, -.18 if side == 'right' else .18]); self._room_cells[side] = (cells, spot)
                out[side] = int((np.linalg.norm(cells - spot, axis=1) < .2).sum()) if len(cells) else 0
            finally:
                s._held, s._also = held, also
        return out

    def room_ahead(self, robot, tree, room):
        """Shortest move, sideways then ahead (up to 0.8 and 0.5 m), that brings every holding hand enough free top, from the last
        `room_to_place`: (ahead, side) or None. Both legs are swept-checked against the observed points, as in `gap_beside`."""
        if len(self._room_cells) != len(room) or not all(len(cells) for cells, _ in self._room_cells.values()):
            return None
        cov, self.floor_coverage = self.floor_coverage, 0.
        try:
            for need in (ROOM_STEP_CELLS, ROOM_CELLS + 5):
                for dx, dy in sorted(((a / 10., b / 10.) for a in range(6) for b in range(-8, 9) if a or b), key=lambda m: (m[0] + abs(m[1]), abs(m[1]))):
                    if min(int((np.linalg.norm(cells - spot - [dx, dy], axis=1) < .2).sum()) for cells, spot in self._room_cells.values()) < need:
                        continue
                    if dy and not self.swept_clear(robot, tree, 0., dy, 0.):
                        continue
                    if dx and not self.swept_clear(np.c_[robot[:, :2] + [0., dy], robot[:, 2]], tree, dx, 0., 0.):
                        continue
                    return dx, dy
        finally:
            self.floor_coverage = cov
        return None

    def room_in_reach(self):
        """Whether some free top lies where an arm can place at all (up to 0.78 m ahead in 200 placements), for every holding hand."""
        return all(len(cells) and int(((cells[:, 0] < .8) & (np.abs(cells[:, 1] - spot[1]) < .5)).sum()) >= 8 for cells, spot in self._room_cells.values())

    def back_out(self, dist=.3, steps=(.3, .2, .1)):
        """After working at a receptacle: back straight away from it, swept-checked against the front and rear
        (nav_cam_2) views. A dock at a table corner (leg 28 cm ahead, a chair beside) left the base inside the transit
        undock's margin and no route out verified (set-table t10)."""
        from cross_episode_sim.sensors.linearbot_onboard import LinearBotSensorInterface, NS
        if getattr(self, '_rear', None) is None:
            class Rear(LinearBotSensorInterface):
                CAMERA_NAMES_V8 = dict(LinearBotSensorInterface.CAMERA_NAMES_V8, rear=NS + 'nav_cam_2')
            self._rear = Rear(self.s.m, self.s.d)
        robot = self.robot_points()
        keys = ('navigation', self.s.HEAD)
        pk = self.s.sensors.capture()
        clouds = [self.s.cloud(pk.cameras[k]) for k in keys]
        rear = self.s.cloud(self._rear.capture(camera_keys=('rear',)).cameras['rear'])
        scene = np.concatenate(clouds + [rear])
        on_robot = cKDTree(robot); dd, _ = on_robot.query(scene, distance_upper_bound=.06); world = scene[~np.isfinite(dd)]
        self.observe_floor(world); tree = self.obstacles(world, robot)
        # the floor right behind the base is below the rear camera's view; the base just drove in over it, so only
        # the 3-D points (front and rear views) are checked here (t87: the floor-coverage rule refused 10 cm)
        cov, self.floor_coverage = self.floor_coverage, 0.
        try:
            for dx in steps:
                if dx <= dist + 1e-9 and self.swept_clear(robot, tree, -dx, 0., 0.):
                    self.move(-dx, 0., 0.)
                    return dict(backed_m=dx)
        finally:
            self.floor_coverage = cov
        return dict(backed_m=0., reason='rear not clear')

    def side_step(self, dy):
        """Step sideways (base frame y) along a receptacle edge, swept-checked against the front, head and rear views
        (3-D points; the floor beside the base is not in view, the base stands beside the edge it docked at)."""
        from cross_episode_sim.sensors.linearbot_onboard import LinearBotSensorInterface, NS
        if getattr(self, '_rear', None) is None:
            class Rear(LinearBotSensorInterface):
                CAMERA_NAMES_V8 = dict(LinearBotSensorInterface.CAMERA_NAMES_V8, rear=NS + 'nav_cam_2')
            self._rear = Rear(self.s.m, self.s.d)
        robot = self.robot_points()
        pk = self.s.sensors.capture()
        clouds = [self.s.cloud(pk.cameras[k]) for k in ('navigation', self.s.HEAD)]
        scene = np.concatenate(clouds + [self.s.cloud(self._rear.capture(camera_keys=('rear',)).cameras['rear'])])
        on_robot = cKDTree(robot); dd, _ = on_robot.query(scene, distance_upper_bound=.06); world = scene[~np.isfinite(dd)]
        self.observe_floor(world); tree = self.obstacles(world, robot)
        cov, self.floor_coverage = self.floor_coverage, 0.
        try:
            if self.swept_clear(robot, tree, 0., float(dy), 0.):
                self.move(0., float(dy), 0.)
                return dict(stepped_m=round(float(dy), 3))
        finally:
            self.floor_coverage = cov
        return dict(stepped_m=0., reason='side not clear', block=getattr(self, '_last_block', None))

    def gap_beside(self, robot, tree, world, z, ahead):
        """Smallest sideways step along a receptacle edge (up to 1 m) after which the base can drive `ahead` to it with the top
        in front of both hands; None without one. A chair stood at the middle of a 1.7 m table side with room on both sides of
        it, and the base went round the whole table instead (two3r185_1 t6). Both legs are swept-checked against the observed
        points; the floor beside the base is below the views, as in `side_step`."""
        top = world[np.abs(world[:, 2] - z) < .025][:, :2]; cov, self.floor_coverage = self.floor_coverage, 0.
        try:
            for dy in sorted((s * k / 10. for k in range(2, 11) for s in (1, -1)), key=abs):
                q = top - [ahead, dy]; q = q[(q[:, 0] > .5) & (q[:, 0] < .8) & (np.abs(q[:, 1]) < .25)]
                if len(np.unique(np.floor(q / .05).astype(int), axis=0)) < 36:   # of 60 cells
                    continue
                if self.swept_clear(robot, tree, 0., dy, 0.) and self.swept_clear(np.c_[robot[:, :2] + [0., dy], robot[:, 2]], tree, ahead, 0., 0.):
                    return float(dy)
        finally:
            self.floor_coverage = cov
        return None

    def move(self, dx, dy, dyaw):
        """Relative holonomic base move (base frame) from the base's own last command, smoothstep-timed."""
        g = self.s.group('base'); self.s._blank = {}   # another view from here on
        start = np.asarray(g.target, float).copy()
        h = start[2] - LINEARBOT_FRONT_YAW_OFFSET
        goal = start + np.r_[_rot(h) @ [dx, dy], dyaw]
        # Holding something: gentler moves. A cup pinched at its rim lost 0.3 mm of pad squeeze per 0.6 rad/s docking
        # turn (peak ~0.9 rad/s) and fell out at the place (set-table t9, tree 88); the carry's slower turns cost little.
        held = bool(self.s.held_all())
        rim = any(h.get('source') == 'rim' for h in self.s.held_all())
        lin = min(self.linear_speed, self.RIM_LINEAR_SPEED if rim else self.HELD_LINEAR_SPEED) if held else self.linear_speed
        ang = min(self.angular_speed, self.RIM_ANGULAR_SPEED if rim else self.HELD_ANGULAR_SPEED) if held else self.angular_speed
        T = max(math.hypot(dx, dy) / lin, abs(dyaw) / ang, .4)
        n = max(2, round(T / .02))
        for u in np.linspace(0, 1, n)[1:]:
            s = u * u * (3 - 2 * u)
            self.s.tick(base=start + (goal - start) * s)
        still = 0
        for _ in range(100):   # readiness: the base has stopped (encoders), not a fixed hold
            self.s.tick()
            still = still + 1 if np.abs(g.joint_vel).max() < .01 else 0
            if still >= 5:
                break
        self._note_blocked(start, goal)

    BLOCKED_M, BLOCKED_RAD = .04, math.radians(4)

    def _note_blocked(self, start, goal):
        """The base stopped short of its command (encoders): an arm or the chassis is against something. Take where it is as the
        command from now on, and keep the difference for `approach` to correct what it remembers. In two3r181_1 t6 a -173 deg
        turn stopped 56 deg short at a chair; every remembered point was then wrong and the robot docked at bare floor."""
        def se2(p):
            T = np.eye(3); T[:2, :2] = _rot(p[2] - LINEARBOT_FRONT_YAW_OFFSET); T[:2, 2] = p[:2]
            return T
        now = np.asarray(self.s.group('base').joint_pos, float).copy()
        short = goal - now; short[2] = (short[2] + math.pi) % (2 * math.pi) - math.pi
        moved = np.linalg.inv(se2(start)) @ se2(goal)
        old = getattr(self, '_correction', None)
        fix = None if old is None else np.linalg.inv(moved) @ old @ moved
        if math.hypot(short[0], short[1]) > self.BLOCKED_M or abs(short[2]) > self.BLOCKED_RAD:
            self.s.tick(base=now)
            step = np.linalg.inv(se2(now)) @ se2(goal); fix = step if fix is None else step @ fix
            self.blocked_moves = getattr(self, 'blocked_moves', []) + [dict(short_m=np.round(short[:2], 3).tolist(), short_deg=round(math.degrees(short[2]), 1))]
        self._correction = fix

    # ------------------------------------------------------------------ local planner (current look only)
    CELL, HALF, BAND = .03, 3., .04

    def cspace(self, scene, robot, yaw, margin_cells=1, exclude=None):
        """Blocked base-centre cells at heading `yaw` (base frame of this look): 3 cm grid over +-3 m.

        3-D by height bands: a cell is blocked when a robot point (own collision geoms, encoder posture, turned to
        `yaw`) would come within one cell of an observed point in the same or a neighbouring 4 cm band, or when the
        base footprint (robot below 0.35 m) would cover floor not seen in this look. Arms over a counter top are
        therefore not blocked by the counter below them.
        """
        from scipy.ndimage import binary_dilation
        n = int(round(2 * self.HALF / self.CELL))
        def idx(xy):
            return np.floor((xy + self.HALF) / self.CELL).astype(int)
        def raster(xy):
            g = np.zeros((n, n), bool); ij = idx(xy); ok = ((ij >= 0) & (ij < n)).all(1); g[ij[ok, 0], ij[ok, 1]] = True
            return g
        pts = scene[(scene[:, 2] > .05) & (scene[:, 2] < 2.15)]
        if len(pts):
            d, _ = cKDTree(robot).query(pts, distance_upper_bound=.06); pts = pts[~np.isfinite(d)]
        if exclude is not None and len(pts):   # the target itself: the grippers end up next to it by design
            d, _ = cKDTree(exclude).query(pts, distance_upper_bound=.03); pts = pts[~np.isfinite(d)]
        R = _rot(yaw); rob = np.c_[robot[:, :2] @ R.T, robot[:, 2]]
        seen = binary_dilation(raster(scene[np.abs(scene[:, 2]) < .03][:, :2]), iterations=2)   # depth-stride gaps
        # the disk the base sweeps turning in place is taken as known floor: the cameras cannot see under or beside
        # the base, and the base got here (observed obstacles inside it still block)
        X, Y = np.meshgrid(*(2 * [(np.arange(n) + .5) * self.CELL - self.HALF]), indexing='ij')
        seen |= np.hypot(X, Y) <= self.turn_radius(robot) + self.CELL
        P = n
        def sweep(blocked, offs, cs):
            pad = np.pad(blocked, P, constant_values=False)
            for di, dj in offs:
                cs |= pad[P + di:P + di + n, P + dj:P + dj + n]
        cs = np.zeros((n, n), bool)
        nb = int(np.ceil(2.15 / self.BAND)) + 1
        pb = np.floor(pts[:, 2] / self.BAND).astype(int) if len(pts) else np.zeros(0, int)
        rb = np.floor(rob[:, 2] / self.BAND).astype(int)
        for k in range(nb):
            rk = rob[rb == k]
            if not len(rk):
                continue
            ok = np.abs(pb - k) <= 1
            if not ok.any():
                continue
            occ = raster(pts[ok, :2])
            if margin_cells:
                occ = binary_dilation(occ, iterations=margin_cells)
            offs = np.unique(np.round(rk[:, :2] / self.CELL).astype(int), axis=0)
            sweep(occ, offs, cs)
        # unseen floor under the footprint (outside the grid counts as unseen). The cameras' floor view is a cone that
        # starts narrower than the base, so a footprint may cover some unseen floor beside it: block when more than
        # `unseen_fraction` of the footprint (filled outline below 0.35 m) is unseen.
        from scipy.ndimage import binary_fill_holes, binary_closing
        fo = np.round(rob[rob[:, 2] < .35, :2] / self.CELL).astype(int); lo = fo.min(0)
        F = np.zeros(tuple(fo.max(0) - lo + 1), bool); F[tuple((fo - lo).T)] = True
        F = binary_fill_holes(binary_closing(np.pad(F, 2), iterations=2))[2:-2, 2:-2]
        foot = np.argwhere(F) + lo
        unseen = np.pad((~seen).astype(np.float32), P, constant_values=1.)
        cnt = np.zeros((n, n), np.float32)
        for di, dj in foot:
            cnt += unseen[P + di:P + di + n, P + dj:P + dj + n]
        cs |= cnt > self.unseen_fraction * len(foot)
        return cs, idx

    unseen_fraction = .2

    def reach(self, cs, start):
        """Dijkstra (8-connected) over free cells from `start`: cost-to-come and parents."""
        import heapq
        n = cs.shape[0]; cs = cs.copy(); cs[start] = False
        g = np.full((n, n), np.inf); g[start] = 0.; parent = {}; heap = [(0., start)]
        moves = [(di, dj, math.hypot(di, dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        while heap:
            c, cur = heapq.heappop(heap)
            if c > g[cur]:
                continue
            for di, dj, w in moves:
                nb = (cur[0] + di, cur[1] + dj)
                if 0 <= nb[0] < n and 0 <= nb[1] < n and not cs[nb] and c + w < g[nb]:
                    g[nb] = c + w; parent[nb] = cur; heapq.heappush(heap, (c + w, nb))
        return g, parent

    @staticmethod
    def los(cs, a, b):
        k = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
        for u in np.linspace(0, 1, k):
            i, j = int(round(a[0] + (b[0] - a[0]) * u)), int(round(a[1] + (b[1] - a[1]) * u))
            if cs[i, j]:
                return False
        return True

    def plan_path(self, cs, idx, g, parent, aim, final, keep_off=None, clearance=.55):
        """Waypoints (base frame) from the origin toward `aim`; `final` asks for the aim itself, otherwise the
        reachable cell nearest the aim is used. None when nothing gets at least 15 cm closer."""
        n = cs.shape[0]; cen = (np.arange(n) + .5) * self.CELL - self.HALF
        gi = tuple(idx(aim))
        if 0 <= gi[0] < n and 0 <= gi[1] < n and np.isfinite(g[gi]):
            cell = gi
        elif final:
            return None
        else:
            X, Y = np.meshgrid(cen, cen, indexing='ij'); dist = np.hypot(X - aim[0], Y - aim[1])
            dist[~np.isfinite(g)] = np.inf
            if keep_off is not None and len(keep_off):
                # a look-again move does not end against the support (it would park the base under the top's edge)
                ok_ = np.isfinite(dist)
                dk, _ = cKDTree(keep_off[:, :2]).query(np.c_[X[ok_], Y[ok_]])
                d2 = dist[ok_]; d2[dk < clearance] = np.inf; dist[ok_] = d2
            cell = np.unravel_index(dist.argmin(), dist.shape)
            if dist[cell] > np.linalg.norm(aim) - .15:
                return None
        path = [cell]
        while path[-1] in parent:
            path.append(parent[path[-1]])
        path = path[::-1]
        way, i = [], 0
        while i < len(path) - 1:          # line-of-sight shortcutting
            j = len(path) - 1
            while j > i + 1 and not self.los(cs, path[i], path[j]):
                j -= 1
            way.append(path[j]); i = j
        pts = [np.array([cen[a], cen[b]]) for a, b in way]
        if cell == gi:
            if pts:
                pts[-1] = np.asarray(aim, float)   # exact goal, not the cell centre
            else:
                pts = [np.asarray(aim, float)]     # the goal is in the start cell
        return pts

    # ------------------------------------------------------------------ skill
    def approach(self, label, max_steps=18, pos_tol=.04, yaw_tol=math.radians(4), near_m=1.7, centred=False, search_turns=0, fixed_target=False,
                 expected_top_z=None, expected_xy=None):
        """Dock in front of the nearest `label` on a support, from onboard views only.

        Far phase (target farther than `near_m`): head for a point 0.9 m out from the support's robot-side edge,
        travelling facing the target so it stays in view. Near phase: choose the support side (object nearest an
        observed edge, at most 0.45 m in), stand-off distance and offset along the edge; lock that choice and close
        in, re-detecting after every move. Planning uses the current look plus earlier looks of this approach carried
        into the current frame by the base's own commanded motion (short-term memory, no map/world pose).
        `centred`: object straight ahead only (two-arm grasps), no offset along the edge.
        """
        t0 = float(self.s.d.time)
        ev = dict(skill='approach', label=label, steps=[])
        # offsets along the edge; a positive one puts the object on the robot's left. With one hand full, in front of the other.
        lats = (0.,) if centred else (0., .15, -.15, .25, -.25); hand = 0   # +1/-1: only the left/right hand is free
        if not centred and not fixed_target and (free := self.s.free_side()):
            hand = 1 if free == 'left' else -1; max_steps += 10   # second looks at one view cost no motion
            lats = tuple(x if free == 'left' else -x for x in (.25, .15, .35, 0.)); ev['free_hand'] = free
        robot = self.robot_points()
        self._room_cells = {}
        prev = None; lateral = standoff = side = None; memory = np.zeros((0, 3)); turned_back = False; just_looked = looked_away = False; heading_for = None; stepped_aside = False
        alternates = []   # other detections of the first look, carried with the base's moves (see 'target vanished')
        blocked_sides = []   # receptacle sides with no reachable dock, as headings in the commanded-odometry frame
        at_edge = False   # driven up to a receptacle edge measured straight ahead
        stuck = 0; stuck_step = -5   # looks in a row after a base move that was stopped short
        blanked = 0; self.s._blank = {}   # wrong guesses greyed out in the present view
        was_near = False; forgotten = 0; settled = 0; settled_step = -1; looked = []; backed_for_search = 0
        # expected_xy: where this robot's own exploration map puts the receptacle, in the base frame at the start of this
        # call; carried along by the base's commanded motion.
        start_base = np.asarray(self.s.group('base').target, float).copy()
        def expected_now():
            now = np.asarray(self.s.group('base').target, float); off = LINEARBOT_FRONT_YAW_OFFSET
            moved = _rot(-(start_base[2] - off)) @ (now[:2] - start_base[:2])
            return _rot(-(now[2] - start_base[2])) @ (np.asarray(expected_xy, float) - moved)
        self._correction = None; self.blocked_moves = []
        for step in range(max_steps):
            if self._correction is not None:   # the base was stopped short: bring what is remembered to where it really is
                C = self._correction; self._correction = None; to = lambda p: C[:2, :2] @ p[:2] + C[:2, 2]   # noqa: E731
                if len(memory):
                    memory = np.c_[memory[:, :2] @ C[:2, :2].T + C[:2, 2], memory[:, 2:]]
                prev = None if prev is None else np.r_[to(prev), prev[2:]]
                alternates = [np.r_[to(a_), a_[2:]] for a_ in alternates]
                side = None if side is None else C[:2, :2] @ side
                heading_for = None if heading_for is None else C[:2, :2] @ heading_for
                ev['steps'].append(dict(step=step, base_blocked=self.blocked_moves[-1]))
                stuck = stuck + 1 if step == stuck_step + 1 else 1; stuck_step = step
                if fixed_target and stuck >= 2 and side is not None and len(blocked_sides) < 4:
                    # Against a chair: points this close to the robot are not in the sweeps, so it pushed the same 6 cm until out of
                    # steps (two3r190c2 t6). Go round to another side of the receptacle.
                    blocked_sides.append(math.atan2(side[1], side[0]) + float(self.s.group('base').target[2]))
                    ev['steps'].append(dict(step=step, side_blocked_by_contact=True)); side = heading_for = None; stuck = 0; at_edge = False
            # both views every look: the nav camera does not see a chair seat closer than ~1.3 m (clear_and_store
            # 000020: the chassis drove into one); the lift's head camera looks down at the near floor.
            keys = ('navigation', self.s.HEAD); edge_ahead = False
            found, scene = self.look(label, keys)
            # an object to pick stands on a support, not on the floor, and is not part of the robot (the head view sees
            # both grippers; their white pads were taken for a mug, clear_and_store 000020)
            on_robot = cKDTree(robot)
            found = [f for f in found if f['centre'][2] > .25 and not np.isfinite(on_robot.query(f['centre'], distance_upper_bound=.08)[0])]
            if not fixed_target and label in MAX_HEIGHT_M and found:
                # Soup-station t7: with the cup out of view, a paper-towel roll (32 cm tall) was pointed at as the cup, and
                # the robot docked at it and tried to grasp it.
                keep = []
                for f in found:
                    zf = self.support_height(scene, np.asarray(f['centre'], float))
                    tall = None if zf is None else self.standing_height(scene, f, zf)
                    if tall is not None and tall > MAX_HEIGHT_M[label]:
                        ev['steps'].append(dict(step=step, rejected_too_tall=round(tall, 3), centre=np.round(f['centre'], 3).tolist()))
                        continue
                    # A grey footstool (50 cm wide, on the floor) was docked at and grasped as the bowl while the bowls stood on
                    # the counter out of view (dinner5r173_1 t3). 219 looks at real bowls/cups: support 0.92 m, width <= 0.36 m.
                    try:
                        surf, base_z = self.s.object_surface(scene, np.asarray(f['centre'], float))
                        wide = 2 * float(np.percentile(np.linalg.norm(surf[:, :2] - np.median(surf[:, :2], 0), axis=1), 95))
                    except (RuntimeError, ValueError, IndexError):
                        surf = None
                    if surf is not None and base_z < FLOOR_ITEM_Z_M and wide > FLOOR_ITEM_WIDTH_M:
                        ev['steps'].append(dict(step=step, rejected_floor_furniture=round(wide, 3), centre=np.round(f['centre'], 3).tolist()))
                        continue
                    keep.append(f)
                found = keep
            if not fixed_target and prev is None and found:
                # first sighting only: later looks track it by position, and from straight above a bowl was called a 'knob'
                keep = []
                for f in found[:8]:
                    good, said = self.s.confirm(f, label)
                    # From above it answers 'cup, no' for real cups and for a paper-towel holder alike (dinner two-arm tests):
                    # when the name and the 'no' disagree the measured width decides (cups 10-12 cm, look-alikes 17-23 cm).
                    named = re.split(r'\b(?:yes|no)\b', said.lower())[0].strip(' .,:;\n"').split()
                    if not good and label in CUP_LABELS and named[-1:] == [label] and 'not' not in named:
                        try:
                            surf, _ = self.s.object_surface(scene, np.asarray(f['centre'], float))
                            wide = 2 * float(np.percentile(np.linalg.norm(surf[:, :2] - np.median(surf[:, :2], 0), axis=1), 95))
                            good = wide <= CUP_MAX_WIDTH_M; said = f'{said} (width {wide:.3f})'
                        except (RuntimeError, ValueError, IndexError):
                            pass
                    elif good and label in CUP_LABELS:
                        # It also answered 'cup, yes' for a bowl from above, and the robot carried two bowls to the table (two3r190c2)
                        try:
                            surf, _ = self.s.object_surface(scene, np.asarray(f['centre'], float))
                            wide = 2 * float(np.percentile(np.linalg.norm(surf[:, :2] - np.median(surf[:, :2], 0), axis=1), 95))
                            good = wide <= CUP_MAX_WIDTH_M; said = f'{said} (width {wide:.3f})'
                        except (RuntimeError, ValueError, IndexError):
                            pass
                    if good:
                        keep.append(f)
                    else:
                        ev['steps'].append(dict(step=step, rejected_by_vlm=said, centre=np.round(f['centre'], 3).tolist()))
                found = keep
            if hand and not fixed_target and prev is None and not found and blanked < 2:
                blanked += 1
                if self.s.blank_wrong_guess(label):   # look again at the same view without what was pointed at
                    ev['steps'].append(dict(step=step, blanked_wrong_guess=blanked)); continue
            if fixed_target and expected_top_z is not None and found:
                # A receptacle seen before (exploration's own semantic memory gives its observed top height): a
                # 'dining table' whose top is far from that height is something else. Set-table t13 (tree 120): after
                # a 44 cm SLAM overshoot the base faced a living-room armchair, its back (top 0.99 m) was taken for
                # the dining table (0.81 m), and the docking lost it and gave up instead of searching on.
                keep = []
                for f in found:
                    zf = self.support_height(scene, np.asarray(f['centre'], float))
                    # both the pointed spot and the top under it must be off (far away the spot sits ~8 cm above the top)
                    if zf is not None and abs(zf - expected_top_z) > EXPECTED_TOP_TOL_M and abs(float(f['centre'][2]) - expected_top_z) > EXPECTED_TOP_TOL_M:
                        ev['steps'].append(dict(step=step, rejected_height=round(float(zf), 3), expected=round(float(expected_top_z), 3),
                                                centre=np.round(f['centre'], 3).tolist()))
                        continue
                    if np.linalg.norm(f['centre'][:2]) < BROAD_TOP_WITHIN_M:
                        # No level surface under the spot at all: a blank wall was pointed at as the dining table and the base
                        # drove past the real one (two3r199c1 t6). Then look for the top at its remembered height.
                        c_ = np.asarray(f['centre'], float)
                        lv = zf if zf is not None and abs(zf - expected_top_z) <= EXPECTED_TOP_TOL_M else expected_top_z   # not a chair's seat
                        lvl = scene[(np.abs(scene[:, 2] - lv) < .03) & (np.linalg.norm(scene[:, :2] - c_[:2], axis=1) < 1.)]
                        wide = lvl[self.on_broad_top(lvl)]
                        own = np.r_[np.asarray(f.get('points', np.zeros((0, 3))), float).reshape(-1, 3)[:, :2], c_[None, :2]]
                        if not len(wide) or cKDTree(own).query(wide[:, :2])[0].min() > .15:
                            ev['steps'].append(dict(step=step, rejected_no_broad_top=np.round(c_, 3).tolist(), level=round(float(lv), 3), points=int(len(lvl)), broad=int(len(wide))))
                            continue
                    keep.append(f)
                found = keep
            if fixed_target and expected_xy is not None and prev is None and found:
                # soup-station t9: the drive ended facing a corner with the table 4 m behind; a floor lamp 1.2 m away was
                # taken for the dining table
                at = expected_now(); keep = []
                for f in found:
                    pts_ = np.asarray(f.get('points', np.zeros((0, 3))), float).reshape(-1, 3)[:, :2]
                    off_m = float(np.linalg.norm(np.r_[pts_, np.asarray(f['centre'], float)[None, :2]] - at, axis=1).min())
                    if off_m > EXPECTED_PLACE_TOL_M:
                        ev['steps'].append(dict(step=step, rejected_place=np.round(f['centre'], 3).tolist(), expected=np.round(at, 2).tolist(), off_m=round(off_m, 2)))
                    else:
                        keep.append(f)
                found = keep
            raw = [dict(centre=np.round(f['centre'], 3).tolist(), n=int(len(f.get('points', []))),
                        near=(round(float(np.linalg.norm(np.asarray(f['points'])[:, :2] - prev[:2], axis=1).min()), 3)
                              if prev is not None and len(f.get('points', [])) else None)) for f in found]
            ev.setdefault('raw', []).append(dict(step=step, prev=None if prev is None else np.round(prev, 3).tolist(), found=raw))
            if prev is not None:
                # same object: centre within 0.3 m of the prediction, or (a large target such as a dining table, whose
                # pointed spot moves between looks) one of its own points within 0.35 m of it (t75: 0.20 m after a 0.4 m move)
                def same(f):  # noqa: E306
                    if np.linalg.norm(f['centre'][:2] - prev[:2]) < .3:
                        return True
                    pts = np.asarray(f.get('points', np.zeros((0, 3))))
                    return len(pts) > 0 and float(np.linalg.norm(pts[:, :2] - prev[:2], axis=1).min()) < .35
                found = [f for f in found if same(f)]
            if found:
                looked_away = False
            if not found and fixed_target and expected_top_z is not None and (prev is not None or expected_xy is not None):
                # The detector missed a receptacle this robot has already seen (soup-station t9: the dining table in full
                # view, no answer for one frame, and the call gave up). Its top height and place are known: take the
                # observed surface at that height there.
                at = np.asarray(prev[:2] if prev is not None else expected_now(), float)
                # After a turn to look along the path (look_turn) the table is out of view by choice: use the points seen
                # before that turn too (dinner3r173_1 t5 turned 65 deg off a table in full view and gave it up as lost).
                seen_ = np.r_[scene, memory] if looked_away and len(memory) else scene
                top = seen_[(np.abs(seen_[:, 2] - expected_top_z) < .03) & (np.linalg.norm(seen_[:, :2] - at, axis=1) < 1.)]
                broad = self.on_broad_top(top)
                if len(top) and not broad.all():
                    ev['steps'].append(dict(step=step, narrow_top_points_dropped=int((~broad).sum()), of=int(len(top))))
                top = top[broad]
                if len(top) >= 300:
                    centre = top[np.argmin(np.linalg.norm(top[:, :2] - at, axis=1))]
                    found = [dict(centre=np.asarray(centre, float), points=top, score=0.)]
                    ev['steps'].append(dict(step=step, from_remembered_top=np.round(centre, 3).tolist(), points=int(len(top))))
            if not found and prev is None and search_turns > 0:
                # nothing in view before the first sighting (e.g. a transit waypoint facing away from the table): turn
                # in place 60 deg, swept-checked against this look, and look again (off by default)
                world0 = scene; d0, _ = on_robot.query(world0, distance_upper_bound=.06); world0 = world0[~np.isfinite(d0)]
                tree0 = self.obstacles(world0, robot)
                turn_blocks = []
                turns = (60, -60, 30, -30)
                if expected_xy is not None:
                    b_ = math.degrees(math.atan2(*expected_now()[::-1]))
                    if abs(b_) > 20:   # face its remembered place first (the other way round when that turn is not clear)
                        turns = (b_, b_ - math.copysign(360, b_), .66 * b_, .33 * b_) + turns
                here = math.degrees(float(self.s.group('base').target[2])); looked.append(here)
                new = lambda y: min(abs((here + y - h + 180) % 360 - 180) for h in looked) >= 40   # noqa: E731
                if expected_xy is None:
                    # directions not looked at yet first. Always taking the first clear turn went +30, -30, +30 ... between
                    # the same two views while the bowls stood 75 deg to the side (soup-station t3).
                    # 45 deg steps: the navigation view is narrower than 60 deg, and the cup stood in the gap
                    # between two looks of a full circle (soup-station t7)
                    # One hand full: that outstretched arm hides the counter on its side from the head camera, so turn that way
                    # first, which brings the hidden part in front of the free hand (dinner3r180: the cup stood behind the arm).
                    first = -1 if self.s.free_side() == 'left' else 1
                    turns = tuple(first * y for y in (45, -45, 90, -90, 135, -135, 180) if new(first * y))
                    clear_turn = next((y for y in turns if self.swept_clear(robot, tree0, 0, 0, math.radians(y))), None)
                    if clear_turn is None and backed_for_search < 2:
                        backed_for_search += 1; out = self.back_out()
                        ev['steps'].append(dict(step=step, recovery='back out for room to search', **out))
                        if out.get('backed_m', 0.) > 0:
                            memory = np.c_[memory[:, 0] + out['backed_m'], memory[:, 1:]] if len(memory) else memory
                            looked.pop(); continue
                    turns = ((clear_turn,) if clear_turn is not None else ()) + (60, -60, 30, -30)
                for y in turns:
                    if self.swept_clear(robot, tree0, 0, 0, math.radians(y)):
                        yaw = math.radians(y); break
                    turn_blocks.append(dict(yaw=y, block=getattr(self, '_last_block', None)))
                else:
                    yaw = None
                if turn_blocks:
                    ev['steps'].append(dict(step=step, search_turn_blocks=turn_blocks))
                if yaw is None and not stepped_aside:
                    # No turn is clear: SLAM under-counted the last metres of the carry by 44 cm and the base stopped with
                    # the wrist 7 cm from a wall (set-table t13, tree 119). Back straight out once, checked against the
                    # front and rear views as after working at a receptacle, then search again.
                    out = self.back_out()
                    ev['steps'].append(dict(step=step, recovery='back out before search turn', **out))
                    if out.get('backed_m', 0.) > 0:
                        stepped_aside = True
                        continue
                if yaw is None:
                    ev.update(success=False, reason=f'no {label} in view and no clear turn to search'); break
                stepped_aside = False
                self.move(0, 0, yaw); search_turns -= 1
                if len(memory):   # looks remembered from before a forgotten target turn with the base
                    memory = np.c_[memory[:, :2] @ _rot(-yaw).T, memory[:, 2]]
                ev['steps'].append(dict(step=step, search='turn to look for the target', yaw=round(math.degrees(yaw), 1)))
                blanked = 0; self.s._blank = {}
                continue
            if not found and fixed_target and prev is not None and side is not None and standoff is not None:
                # Receptacle docking: the final move put the base on the stand-off and the near edge it docks to is
                # now below the head view. Re-looking found nothing, stepped back, saw it, drove in again: a loop
                # until the budget ran out (set-table t9, tree 117). The base's own move says it is there: docked.
                gxy = prev[:2] + standoff * side + (lateral or 0.) * np.array([-side[1], side[0]])
                dock_yaw = math.atan2(-side[1], -side[0])
                if np.linalg.norm(gxy) < pos_tol and abs(dock_yaw) < yaw_tol:
                    ev['steps'].append(dict(step=step, docked='on the predicted stand-off (target below the view)',
                                            offset=np.round(gxy, 3).tolist(), yaw_deg=round(math.degrees(dock_yaw), 1)))
                    ev.update(success=True, lateral=lateral, standoff=standoff); break
            if (not found and prev is not None and alternates and not fixed_target
                    and abs(math.atan2(prev[1], prev[0])) < math.radians(25) and np.linalg.norm(prev[:2]) < 1.2):
                # The target should be right ahead and is not there: it was a false detection (set-table t15: a 'cup'
                # at 0.89 m height with nothing there, chosen edge-first over the real cup 0.75 m behind it). Go for
                # the nearest other object of the first look instead of giving up.
                k = int(np.argmin([np.linalg.norm(a[:2]) for a in alternates]))
                ev['steps'].append(dict(step=step, target_vanished=np.round(prev, 3).tolist(), switched_to=np.round(alternates[k], 3).tolist()))
                prev = alternates.pop(k); turned_back = False; side = None; heading_for = None
                continue
            if not found and prev is not None and not turned_back:
                # out of view after a move that could not face it: turn toward where it should be and look again
                full = math.atan2(prev[1], prev[0])
                world0 = np.r_[scene, memory]
                d0, _ = on_robot.query(world0, distance_upper_bound=.06); world0 = world0[~np.isfinite(d0)]   # not the robot
                # the whole turn, else part of it: 20-30 deg already brings the target back into the cameras' view
                # (set-table t9, tree 93: the full -45 deg turn beside the table was not clear)
                yaw = next((y for y in (full, .66 * full, .4 * full) if abs(y) > math.radians(10)
                            and self.swept_clear(robot, self.obstacles(world0, robot), 0, 0, y)), None)
                if yaw is not None:
                    self.move(0, 0, yaw); R = _rot(-yaw)
                    memory = np.c_[world0[:, :2] @ R.T, world0[:, 2]]
                    memory = (np.unique(np.floor(memory / .02).astype(np.int32), axis=0) + .5) * .02
                    prev = np.r_[R @ prev[:2], prev[2]]; alternates = [np.r_[R @ a[:2], a[2]] for a in alternates]
                    if side is not None:
                        side = R @ side
                    if heading_for is not None:
                        heading_for = R @ heading_for
                    ev['steps'].append(dict(step=step, recovery='turn toward predicted target', yaw=round(math.degrees(yaw), 1),
                                            of_deg=round(math.degrees(full), 1)))
                    turned_back = True
                    continue
                if not stepped_aside:
                    # no turn is clear: a low obstacle beside the base (t9, tree 94: a table leg 8 cm from the base
                    # corner). Step straight away from the nearest one, then try the turn again (once per sighting).
                    tree0 = self.obstacles(world0, robot); pts = np.asarray(tree0.data)
                    rad = self.turn_radius(robot) + .15
                    near = pts[(np.linalg.norm(pts[:, :2], axis=1) < rad) & (pts[:, 2] < 1.2)] if len(pts) else pts
                    if len(near):
                        o = near[np.argmin(np.linalg.norm(near[:, :2], axis=1)), :2]; away = -o / max(np.linalg.norm(o), 1e-6)
                        for dist in (.1, .2):
                            t = away * dist
                            if self.swept_clear(robot, tree0, float(t[0]), float(t[1]), 0.):
                                self.move(float(t[0]), float(t[1]), 0.)
                                memory = np.c_[world0[:, :2] - t, world0[:, 2]]
                                memory = (np.unique(np.floor(memory / .02).astype(np.int32), axis=0) + .5) * .02
                                prev = np.r_[prev[:2] - t, prev[2]]; alternates = [np.r_[a[:2] - t, a[2]] for a in alternates]
                                ev['steps'].append(dict(step=step, recovery='step away from obstacle before turning',
                                                        move=np.round(t, 3).tolist(), obstacle=np.round(o, 3).tolist()))
                                stepped_aside = True
                                break
                        if stepped_aside:
                            continue
            if not found and prev is not None and not fixed_target and search_turns > 0 and forgotten < 2:
                # A closer look says there is no such object where the first look put it, and there is no other candidate:
                # it was something else (soup-station t7: a paper-towel roll 1.7 m away taken for the cup, the cup itself
                # outside the view). Forget it and search on instead of giving up.
                ev['steps'].append(dict(step=step, forgot_target=np.round(prev, 3).tolist()))
                prev = None; lateral = standoff = side = None; heading_for = None; turned_back = False; was_near = False; forgotten += 1
                continue
            if not found:
                ev.update(success=False, reason=f'no {label} in view (step {step})'); break
            turned_back = False; stepped_aside = False
            if prev is None and len(found) > 1:
                target = self.edge_first(found, scene, ev)
                alternates = [np.asarray(f['centre'], float) for f in found if f is not target]
            else:
                target = (min(found, key=lambda f: (np.hypot(f['centre'][0], 2 * f['centre'][1]), -f['score'])) if prev is None
                          else min(found, key=lambda f: np.linalg.norm(f['centre'][:2] - prev[:2])))
            small = len(target.get('points', [])) and float(np.ptp(np.asarray(target['points'])[:, :2], axis=0).max()) <= SMALL_TARGET_M
            # the prediction comes from the commanded move: after a 1.1 m move it was 27 cm off for the same cup
            # (tree 113), so the allowed jump grows with the last move's length
            last_move = next((float(np.linalg.norm(st['moved'][:2])) for st in reversed(ev['steps']) if st.get('moved')), 0.)
            if (prev is not None and not fixed_target and small
                    and np.linalg.norm(np.asarray(target['centre'])[:2] - prev[:2]) > TRACK_JUMP_M + TRACK_JUMP_PER_M * last_move):
                # The tracked object left the view and the nearest detection is another one: set-table t7, the edge
                # cup at 0.46 m dropped out of the head view and the cup 22 cm behind it (0.84 m) became the target,
                # so the pick reached over the edge cup and the departure swept it off the counter (tree 104).
                # Keep docking on the prediction from the base's own motion.
                ev['steps'].append(dict(step=step, kept_prediction=np.round(prev, 3).tolist(), last_move_m=round(last_move, 3),
                                        nearest_detection=np.round(target['centre'], 3).tolist()))
                target = dict(target, centre=np.asarray(prev, float), points=np.zeros((0, 3)))
            c = target['centre']
            if prev is not None and np.linalg.norm(c[:2] - prev[:2]) >= .3 and len(target.get('points', [])):
                # matched by its points (a large support whose pointed spot hopped along it, t77 dining table: near at
                # 1.1 m, then the far end at 1.9 m sent it back to the far phase): keep the tracked spot on it
                # once near (t78: keeping it while far left no reachable far stand-off; far keeps the pointed centre)
                P = np.asarray(target['points'])
                kept = np.r_[P[int(np.argmin(np.linalg.norm(P[:, :2] - prev[:2], axis=1))), :2], c[2]]
                if np.linalg.norm(kept[:2]) < near_m:
                    c = kept
                ev['steps'].append(dict(step=step, kept_spot=np.round(kept, 3).tolist(), pointed=np.round(target['centre'], 3).tolist(),
                                        used='kept' if c is kept else 'pointed'))
            ext = float(np.ptp(np.asarray(target['points'])[:, :2], axis=0).max()) if len(target.get('points', [])) else 0.
            # fixed_target: the caller docks at a receptacle (t82: the table's mask spans < 0.5 m, the size test missed)
            if (fixed_target or ext > .5) and side is not None and prev is not None:
                # a large support (dining table) does not move: once the final docking side is chosen, dock at the
                # tracked spot (commanded motion); the pointed spot moving ~0.2 m per look kept a 4 cm dock from ever
                # closing (t81: 20 steps of dithering at the right place). Placement perceives the top afresh.
                c = np.r_[prev[:2], c[2]]
                ev['steps'].append(dict(step=step, frozen_spot=np.round(c, 3).tolist()))
            z = self.support_height(scene, c, expected_top_z if fixed_target else None)
            world = np.r_[scene, memory]
            world = (np.unique(np.floor(world / .02).astype(np.int32), axis=0) + .5) * .02   # 2 cm voxels
            d_, _ = on_robot.query(world, distance_upper_bound=.06); world = world[~np.isfinite(d_)]   # not the robot
            self.s._docking_view = (world, np.asarray(self.s.group('base').target, float).copy())   # for the place that follows
            tree = self.obstacles(world, robot); self.observe_floor(world)
            # hysteresis: once near, a pointed spot hopping to the far end of a big table (t79: 1.86 m) keeps it near
            near = np.linalg.norm(c[:2]) < (near_m + .5 if was_near else near_m)
            was_near = was_near or near
            if fixed_target and near and z is not None:
                # docking at a receptacle: done when its observed top's front edge is square ahead within reach
                # (t83: the right place was reached, then 10 more looks chased the pointed spot round the table)
                ed = self.front_edge(scene, z)
                if ed is not None:
                    ev.setdefault('front_edge', []).append(dict(step=step, **ed))
                    if .25 <= ed['edge_m'] <= .6 and abs(ed['angle_deg']) < 12.:
                        ev['steps'].append(dict(step=step, docked='receptacle top square ahead', **ed))
                        ev.update(success=True, lateral=0., standoff=ed['edge_m']); break
            if fixed_target and near and z is not None and getattr(self.s, '_held', None) is not None:
                # Placing needs free top in front of the holding hand, not a base square to an edge: among four dining chairs the
                # base stood over a free part of the table, left to line up, and ran out of steps (two3r199c1 t10).
                room = self.room_to_place(world, z)
                ev.setdefault('room', []).append(dict(step=step, **room))
                if all(n >= (ROOM_CELLS if k == self.s._held['side'] else ROOM_CELLS_OTHER) for k, n in room.items()):
                    ev['steps'].append(dict(step=step, docked='free top in front of the holding hand', **room))
                    ev.update(success=True, lateral=0., standoff=float(np.linalg.norm(c[:2]))); break
                go = self.room_ahead(robot, tree, room) if len(ev.get('room_step', [])) < 3 else None
                if go is not None:
                    # free top a little to the side and further in: 277 cells just to the right (two3r199c1 t10), or 0.5 m to the
                    # right and 0.35 m ahead (two3r201c1 t10), and the base went elsewhere
                    dx, dy = go; ev.setdefault('room_step', []).append(dict(step=step, ahead_m=dx, side_m=dy))
                    if dy:
                        self.move(0., dy, 0.)
                    if dx:
                        self.move(dx, 0., 0.)
                    memory = world - [dx, dy, 0.]; prev = np.r_[c[:2] - [dx, dy], c[2]]
                    alternates = [np.r_[a_[:2] - [dx, dy], a_[2]] for a_ in alternates]; side = heading_for = None; just_looked = False
                    ev['steps'].append(dict(step=step, moved_to_room=[dx, dy])); continue
            if hand and not fixed_target:
                # One hand full: the object only has to come in front of the free hand, square to the counter or not. Facing it
                # put it behind the arm that holds the other object, out of view, and the search went round the room
                # (two5r180_1: the cup had been 0.50 m ahead and 0.23 m to the free side after the first turn).
                if FREE_HAND_X[0] <= c[0] <= FREE_HAND_X[1] and FREE_HAND_Y[0] <= hand * c[1] <= FREE_HAND_Y[1]:
                    ev['steps'].append(dict(step=step, docked='in front of the free hand', target=np.round(c, 3).tolist()))
                    ev.update(success=True, lateral=float(c[1]), standoff=float(c[0])); break
                spot = np.array([np.mean(FREE_HAND_X), hand * np.mean(FREE_HAND_Y)]); go = None
                cov, self.floor_coverage = self.floor_coverage, 0.   # short steps along the counter: its floor is below the views
                try:
                    for y in np.radians((0., 15., -15., 30., -30., 45., -45.)):
                        d_ = c[:2] - _rot(y) @ spot
                        if np.linalg.norm(d_) <= FREE_HAND_STEP_M and self.swept_clear(robot, tree, float(d_[0]), float(d_[1]), float(y)):
                            go = (d_, float(y)); break
                finally:
                    self.floor_coverage = cov
                if go is not None:
                    d_, y = go; self.move(float(d_[0]), float(d_[1]), y); R = _rot(-y)
                    memory = np.c_[(world[:, :2] - d_) @ R.T, world[:, 2]]
                    prev = np.r_[R @ (c[:2] - d_), c[2]]; alternates = [np.r_[R @ (a_[:2] - d_), a_[2]] for a_ in alternates]
                    side = heading_for = None; just_looked = False
                    ev['steps'].append(dict(step=step, to_free_hand=np.round(np.r_[d_, math.degrees(y)], 3).tolist(), target=np.round(c, 3).tolist()))
                    continue
            u = -c[:2] / max(np.linalg.norm(c[:2]), 1e-6)
            if not near:
                sides = self.support_sides(scene, c, z) if z is not None else [(u, None, True)]
                n, depth, _ = max(sides, key=lambda t: float(t[0] @ u))          # the robot-side edge
                if n @ u < math.cos(math.radians(60)):
                    n, depth = u, None
                # 0.9 m out from that edge (the object may sit deep in a dining table), 1.0-1.6 m from the object
                # (normal, stand-off, offset, final). Edges actually seen first, the one facing the robot most in front: beside a
                # counter its unseen far end faced the robot 'best' and the goal lay on the counter itself (soup-station t7).
                seen_ = sorted((t for t in sides if t[2] and t[1] is not None and float(t[0] @ u) > -.2), key=lambda t: -float(t[0] @ u))
                cands = [(t[0], float(np.clip(t[1] + .9, 1., 1.6)), 0., False) for t in seen_]
                cands += [(n, float(np.clip((depth or 0.) + .9, 1., 1.6)), 0., False), (u, 1.6, 0., False), (u, 1.2, 0., False)]
            else:
                sides = self.support_sides(scene, c, z) if z is not None else [(u, None, True)]
                ok = [t for t in sides if t[1] is None or t[1] <= .45] or [t for t in sides if t[2]][:1] or sides[:1]
                cands = [(t[0], so, lat, bool(t[2])) for t in ok for so in (self.standoff, self.standoff + .1, self.standoff + .2)
                         for lat in lats]
                # no stand-off reachable on floor seen so far: move as far as the seen floor allows toward a point 0.3 m
                # outside one and look again (going round a table to a side whose edge is not yet in view)
                cands += [(t[0], (t[1] or 0.) + .9, 0., False) for t in ok]   # 0.9 m beyond that side's edge
                if fixed_target:
                    # a receptacle: any edge will do (the place picks its spot afterwards). Stand 0.35-0.55 m off the
                    # edge facing the robot first, square to it; the pick rule (target within 0.45 m of the edge) left
                    # only side faces of a deep dining table and the dock flipped between them (t85)
                    by_facing = sorted(sides, key=lambda t: -float(t[0] @ u))
                    cands = [(t[0], (t[1] or 0.) + so_e, 0., True) for t in by_facing for so_e in (.35, .45, .55)] + \
                            [(t[0], (t[1] or 0.) + .9, 0., False) for t in by_facing]
                if blocked_sides:
                    yaw_b = float(self.s.group('base').target[2])
                    open_ = [t for t in cands if all(math.cos(math.atan2(t[0][1], t[0][0]) + yaw_b - b) < math.cos(math.radians(35)) for b in blocked_sides)]
                    cands = open_ or cands
                if heading_for is not None:
                    # keep going to the side chosen on the previous look (views change as the base moves round a
                    # table; re-ranking each look made it dither between two sides, clear_and_store 000020)
                    cands.sort(key=lambda t: float(t[0] @ heading_for) < math.cos(math.radians(35)))
                if side is not None:
                    # keep the side, stand-off and offset chosen; when it became blocked (e.g. the cabinet face under a
                    # counter came into view), the same side at a larger stand-off, then any other candidate
                    same = [t for t in cands if t[0] @ side > math.cos(math.radians(35))]
                    n_ = max(same, key=lambda t: float(t[0] @ side))[0] if same else side
                    if same and fixed_target:
                        # The stand-off kept was measured to the edge of another side: going round a table it left the base 0.95 m
                        # from the edge behind a chair, 'docked' (two3r183_1 t6). Hold it to 0.35-0.55 m off this side's edge.
                        deep = max(same, key=lambda t: float(t[0] @ side))[1]
                        # The edge seen straight ahead is the better measure: the side's depth, from the whole top, was 0.35 m off beside a
                        # corner and backed the base out again after every move in (two3r186_1 t10). Seen too far, the check at 'docked' acts.
                        ahead_ = self.front_edge(scene, z) if z is not None and side[0] < -math.cos(math.radians(35)) else None
                        if ahead_ is not None and abs(ahead_['angle_deg']) < FAR_EDGE_DEG:
                            deep = None if ahead_['edge_m'] > FAR_EDGE_M else float(c[0]) - ahead_['edge_m']
                            edge_ahead = deep is not None and abs(ahead_['angle_deg']) < 15.
                        if at_edge:   # from 0.5 m the arms hide the edge; judged anew it backed out after every move in (two3r182c1 t6)
                            deep = None
                        if deep is not None and not deep + .33 <= standoff <= deep + .60:
                            ev['steps'].append(dict(step=step, standoff_was=round(float(standoff), 3), edge_now=round(float(deep), 3)))
                            standoff = float(np.clip(standoff, deep + .35, deep + .55))
                    if same and not fixed_target:
                        # The counter edge direction from one look varied +-11 deg (bowl near cups, set-table t11,
                        # tree 114): each look turned the base by that noise and it never came within the yaw
                        # tolerance. Average the remembered side (turned with the base) with the new estimate.
                        n_ = side + n_; n_ = n_ / max(np.linalg.norm(n_), 1e-9)
                    cands = ([(n_, standoff, lateral, True)] + [(n_, so, lat, True) for so in (standoff + .1, standoff + .2)
                                                                for lat in ((0.,) if centred else (lateral, *lats))] + cands)
            if getattr(self, 'debug_dump', False):
                np.savez_compressed(self.s.out / f'approach_debug{step}.npz', scene=scene, memory=memory, robot=robot, c=c,
                                    cands=np.array([np.r_[t[0], t[1], t[2], t[3]] for t in cands]))
            plan, cache, choice = None, {}, None
            for n, so, lat, fin in cands:
                dock_yaw = math.atan2(-n[1], -n[0])
                gxy = c[:2] + so * n + lat * np.array([-n[1], n[0]])
                # object docking (pick): within 8 deg is enough for the arm; small in-place turns of 4-9 deg did not
                # bring the noisy edge estimate under 4 deg and the budget ran out (set-table t11/t15, trees 114/116)
                if near and fin and np.linalg.norm(gxy) < pos_tol and abs(dock_yaw) < (yaw_tol if fixed_target else max(yaw_tol, OBJECT_DOCK_YAW_TOL)):
                    plan, choice = 'docked', (n, so, lat, gxy, dock_yaw, fin); break
                if near and fin and not fixed_target and side is not None and np.linalg.norm(gxy) < .10 and abs(dock_yaw) < OBJECT_DOCK_YAW_TOL:
                    # In front of the object already, and only the noise of the edge estimate (+-5 deg, i.e. 5-8 cm at the
                    # stand-off) is being chased: five looks in a row, then out of steps (soup-station t7). The arm
                    # reaches from here; the second such look in a row is good enough.
                    settled += int(settled_step != step); settled_step = step
                    if settled >= 2:
                        plan, choice = 'docked', (n, so, lat, gxy, dock_yaw, fin); break
                elif not (near and fin):
                    settled = 0
                # travel facing the target (it stays in view); turn to the docking heading only for the final dock
                goal_yaw = dock_yaw if near and fin else math.atan2(c[1], c[0]) - hand * FREE_HAND_BEARING
                key = round(goal_yaw, 2)
                if key not in cache:
                    turn_ok = self.swept_clear(robot, tree, 0, 0, goal_yaw) if abs(goal_yaw) > yaw_tol else True
                    y_ = goal_yaw if turn_ok else 0.
                    self.unseen_fraction = .35 if near else .2
                    cs, idx = self.cspace(world, robot, y_, exclude=target['points'])
                    g, parent = self.reach(cs, tuple(idx(np.zeros(2))))
                    if np.isfinite(g).sum() < 50:
                        # The base is already within the margin of something it is not touching (arms over a table,
                        # a chair beside the chassis): plan with the points that close to the robot now left out.
                        pts_ = world[(world[:, 2] > .05) & (world[:, 2] < 2.15)]
                        dd, _ = on_robot.query(pts_, distance_upper_bound=.09)
                        cs, idx = self.cspace(world, robot, y_, exclude=np.r_[target['points'], pts_[np.isfinite(dd)]])
                        g, parent = self.reach(cs, tuple(idx(np.zeros(2))))
                    cache[key] = (turn_ok, cs, idx, g, parent)
                turn_ok, cs, idx, g, parent = cache[key]
                top_ = None if fin or z is None else world[np.abs(world[:, 2] - z) < .02]
                plan = self.plan_path(cs, idx, g, parent, gxy, final=fin, keep_off=top_)
                if plan is None and fin and turn_ok and np.linalg.norm(gxy) < .3 and \
                        self.swept_clear(np.c_[robot[:, :2] @ _rot(goal_yaw).T, robot[:, 2]], tree, gxy[0], gxy[1], 0.):
                    plan = [gxy]      # last few cm: the exact 3-D swept check (3 cm margin) instead of the grid
                if plan is not None:
                    choice = (n, so, lat, gxy, goal_yaw, fin); break
            log = dict(step=step, phase='near' if near else 'far', views=list(keys), target=np.round(c, 3).tolist(),
                       support_z=z, candidates=len(cands), memory_pts=len(memory))
            if choice is not None:
                n, so, lat, gxy, goal_yaw, fin = choice
                log.update(normal=np.round(n, 3).tolist(), standoff=so, lateral=lat,
                           goal=[round(float(gxy[0]), 3), round(float(gxy[1]), 3), round(math.degrees(goal_yaw), 1)],
                           turn_first=bool(turn_ok), final=fin)
                if near and fin:
                    side, standoff, lateral = n, so, lat
                if near:
                    heading_for = n
            ev['steps'].append(log)
            if plan == 'docked' and fixed_target and z is not None and len(blocked_sides) < 4:
                ed_ = self.front_edge(scene, z)
                if ed_ is not None and ed_['edge_m'] > FAR_EDGE_M and abs(ed_['angle_deg']) < FAR_EDGE_DEG:
                    # This look sees the edge out of the arms' reach, whatever the kept stand-off says (two3r184_1 t6: 0.94 m, a chair
                    # in between). Go closer when that is clear, else leave this side out and go round to another.
                    self.observe_floor(world); ahead = ed_['edge_m'] - .5
                    dy_ = 0. if self.swept_clear(robot, tree, ahead, 0., 0.) else self.gap_beside(robot, tree, world, z, ahead)
                    if dy_ is not None:
                        if dy_:   # along the edge past the chair first, then in
                            self.move(0., dy_, 0.); log['slid_past_m'] = dy_
                        self.move(ahead, 0., 0.); shift = np.array([ahead, dy_])
                        memory = np.c_[world[:, :2] - shift, world[:, 2]]; prev = np.r_[c[:2] - shift, c[2]]
                        alternates = [np.r_[a_[:2] - shift, a_[2]] for a_ in alternates]; standoff = max(standoff - ahead, .3)
                        log['edge_far_moved_in'] = round(ahead, 3); at_edge = True
                    else:
                        blocked_sides.append(math.atan2(n[1], n[0]) + float(self.s.group('base').target[2]))
                        heading_for = None; side = None; prev = np.asarray(c, float); memory = world
                        log['edge_far_side_blocked'] = ed_; at_edge = False
                    just_looked = False
                    continue
            if plan == 'docked' and fixed_target and near and getattr(self, '_room_cells', None) and not self.room_in_reach() and len(blocked_sides) < 4:
                # At this side's stand-off, but nothing free in reach: the table's edge was 0.76 m ahead with a bowl and a cup on
                # the corner, it counted as docked and no release pose could be reached (two3r201c1 t10). Another side.
                blocked_sides.append(math.atan2(n[1], n[0]) + float(self.s.group('base').target[2]))
                heading_for = None; side = None; prev = np.asarray(c, float); memory = world
                log['no_room_here'] = True; just_looked = False; at_edge = False
                continue
            if plan == 'docked':
                ev.update(success=True, lateral=lateral, standoff=standoff); break
            if plan is None:
                ev.update(success=False, reason=f'blocked ({log["phase"]}): no path to a stand-off on observed free floor'); break
            if fixed_target and near and fin and not turn_ok and np.linalg.norm(plan[-1]) < .1:
                # At the stand-off but facing the wrong way, with no room to turn beside the receptacle: the same blocked
                # turn was asked for 13 looks in a row (dinner3r175iso place). Step straight out from the edge until the
                # turn is clear one way round, turn there, and come in facing it.
                done = None
                for back in (0., .2, .35, .5, .65):
                    t = back * np.asarray(n, float)
                    self.observe_floor(world)
                    if back and not self.swept_clear(robot, tree, float(t[0]), float(t[1]), 0.):
                        break
                    out_ = np.c_[world[:, :2] - t, world[:, 2]]
                    tree_ = self.obstacles(out_, robot); self.observe_floor(out_)
                    y = next((y for y in (goal_yaw, goal_yaw - math.copysign(2 * math.pi, goal_yaw))
                              if self.swept_clear(robot, tree_, 0, 0, y)), None)
                    if y is not None:
                        done = (back, t, y); break
                if done is not None:
                    back, t, y = done
                    if back:
                        self.move(float(t[0]), float(t[1]), 0.)
                    self.move(0, 0, y); R = _rot(-y)
                    memory = np.c_[(world[:, :2] - t) @ R.T, world[:, 2]]
                    prev = np.r_[R @ (c[:2] - t), c[2]]; alternates = [np.r_[R @ (a_[:2] - t), a_[2]] for a_ in alternates]
                    side = R @ side; heading_for = R @ heading_for
                    log['turned_clear_of_edge'] = dict(back_m=back, yaw=round(math.degrees(y), 1)); just_looked = False
                    continue
                log['turn_blocked'] = getattr(self, '_last_block', None)
            if fixed_target and near and not fin and np.linalg.norm(gxy) < .08 and abs(goal_yaw) < math.radians(10):
                # Standing at the waiting point 0.9 m off this edge with no dock reachable on it: the same point was chosen
                # 14 looks in a row (dinner3r176_1 t5). Leave this side out and go round to another one.
                blocked_sides.append(math.atan2(n[1], n[0]) + float(self.s.group('base').target[2]))
                heading_for = None; side = None; prev = np.asarray(c, float); memory = world
                log['side_blocked'] = np.round(n, 3).tolist(); just_looked = False
                if len(blocked_sides) <= 4:
                    continue
            # follow at most 1.2 m of path before looking again
            yaw0 = goal_yaw if turn_ok else 0.
            first = plan[0]; rel = _rot(-yaw0) @ first
            if np.linalg.norm(first) > .4 and abs(math.atan2(rel[1], rel[0])) > math.radians(50) and not just_looked:
                # A long move sideways or backwards goes where the cameras have not looked (dining chairs: the lift hit
                # one, clear_and_store 000020): turn to look along it first, then plan again with that view.
                yaw = math.atan2(first[1], first[0])
                if self.swept_clear(robot, tree, 0, 0, yaw):
                    self.move(0, 0, yaw); R = _rot(-yaw)
                    memory = np.c_[world[:, :2] @ R.T, world[:, 2]]
                    prev = np.r_[R @ c[:2], c[2]]; alternates = [np.r_[R @ a[:2], a[2]] for a in alternates]
                    if side is not None:
                        side = R @ side
                    if heading_for is not None:
                        heading_for = R @ heading_for
                    log['look_turn'] = round(math.degrees(yaw), 1); just_looked = looked_away = True
                    continue
            just_looked = False
            if turn_ok and abs(goal_yaw) > 1e-3:
                self.move(0, 0, goal_yaw)
            here, budget = np.zeros(2), 1.2
            for w in plan:
                seg = w - here; L = float(np.linalg.norm(seg))
                if L > budget:
                    w = here + seg * budget / L; seg = w - here; L = budget
                d_ = _rot(-yaw0) @ seg
                self.move(d_[0], d_[1], 0); here = w; budget -= L
                if budget <= 1e-3:
                    break
            dxy, dyaw = here, yaw0
            log['moved'] = [round(float(dxy[0]), 3), round(float(dxy[1]), 3), round(math.degrees(dyaw), 1)]
            log['waypoints'] = [np.round(w, 3).tolist() for w in plan]
            if fixed_target and near and fin and edge_ahead and np.linalg.norm(dxy) < .3 and abs(dyaw) < math.radians(15):
                # The last short move was set by the edge measured straight ahead. At 0.55 m the arms hide that edge, and the side's
                # depth then read 0.35 m too near: out 25 cm, in 15, in 10, until out of steps (two3r199c1 t6).
                at_edge = True; log['at_edge'] = True
            # carry this look and the target into the new base frame (commanded motion; re-detected next step)
            R = _rot(-dyaw)
            memory = np.c_[(world[:, :2] - dxy) @ R.T, world[:, 2]]
            prev = np.r_[R @ (c[:2] - dxy), c[2]]; alternates = [np.r_[R @ (a[:2] - dxy), a[2]] for a in alternates]
            if side is not None:
                side = R @ side
            if heading_for is not None:
                heading_for = R @ heading_for
            aim = math.atan2(prev[1], prev[0]) - hand * FREE_HAND_BEARING
            if not fin and not fixed_target and abs(aim) > math.radians(20):
                # The base drives sideways, so a move to an intermediate point leaves the object off to the side; the next
                # look then missed it (or took something else there for it) and the approach went back and forth
                # (soup-station t7: cup near the end of the counter). Face it before looking again.
                tree1 = self.obstacles(memory, robot)
                yaw = next((y for y in (aim, .66 * aim) if self.swept_clear(robot, tree1, 0, 0, y)), None)
                if yaw is not None:
                    self.move(0, 0, yaw); R = _rot(-yaw); log['faced_target'] = round(math.degrees(yaw), 1)
                    memory = np.c_[memory[:, :2] @ R.T, memory[:, 2]]
                    prev = np.r_[R @ prev[:2], prev[2]]; alternates = [np.r_[R @ a[:2], a[2]] for a in alternates]
                    if side is not None:
                        side = R @ side
                    if heading_for is not None:
                        heading_for = R @ heading_for
        else:
            ev.update(success=False, reason='step budget exhausted')
        ev['seconds'] = float(self.s.d.time - t0)
        self.s.events.append(ev)
        return ev
