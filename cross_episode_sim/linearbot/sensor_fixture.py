"""LinearBot drawer open/close from onboard views only (2026-12-23).

Handle: the pointer (Qwen pointing for handles, via MolmoPointer) marks the handle in the head view; the observed depth
around that pixel separates the protruding bar from its vertical panel (perception.handle_surface). The panel normal
(toward the robot) is the drawer's pull direction; the bar's main axis sets the jaw-closing axis.

Lift search: the shoulder is set ~10 cm above the handle (a level approach), below what the head sees above the tucked
arms; other lift heights are tried when no grasp plans.

Grasp: cuRobo to a pre-pose 12 cm out along the panel normal against boxes of the observed depth, then a straight insert
with the hand exempt; fingertips stop 1.2 cm short of the panel. Holding = finger gap above the empty-close reading.

Slide: the arm holds its joints and the holonomic base moves along the pull (open) or push (close) direction in 2 cm
steps. Every step is checked against the head/nav/rear views (the drawer body in front of the panel, which moves with
the hand, is not an obstacle). The slide stops at resistance, measured on the robot's own encoders: the held hand lags
behind the base (arm deflects) or the base lags behind its command. No fixture joint, limit or pose is read.
"""
import math
import numpy as np
from PIL import Image

from cross_episode_sim.linearbot.sensor_skills import (DT, GRIP_OPEN, GRIP_CLOSED, HOLD_GAP_M, FLOOR_CLEARANCE_M,
                                                      _frame, _side_groups)
from cross_episode_sim.linearbot.sensor_docking import LinearBotApproach

UP = np.array([0., 0., 1.])


def _rot2(t):
    c, s_ = math.cos(t), math.sin(t)
    return np.array([[c, -s_], [s_, c]])


def _unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)


class LinearBotFixture:
    def __init__(self, skills, speed=.12, accel=.3, stall_m=.015, open_target=.42, tip_gap=.012):
        self.s, self.speed, self.accel, self.stall, self.open_target, self.tip_gap = skills, speed, accel, stall_m, open_target, tip_gap
        self.dock = LinearBotApproach(skills)
        self.events = []
        self._pointer = self._rear = None
        self.memory = {}    # what an opening measured (base frame at the time it ended + the base command then)

    # ------------------------------------------------------------------ perception
    def pointer(self):
        if self._pointer is None:
            from cross_episode_sim.perception.molmo_pointing import MolmoPointer
            self._pointer = MolmoPointer()
        return self._pointer

    def rear_cloud(self):
        """Base-fixed rear D435 (nav_cam_2): what is behind the robot before it backs up."""
        if self._rear is None:
            from cross_episode_sim.sensors.linearbot_onboard import LinearBotSensorInterface, NS

            class Rear(LinearBotSensorInterface):
                CAMERA_NAMES_V8 = dict(LinearBotSensorInterface.CAMERA_NAMES_V8, rear=NS + 'nav_cam_2')
            self._rear = Rear(self.s.m, self.s.d)
        cam = self._rear.capture(camera_keys=('rear',)).cameras['rear']
        return self.s.cloud(cam)

    @staticmethod
    def pixel_point(cam, u, v, window=4):
        """Base-frame point at an image pixel: median valid depth in a small window (robot pixels excluded)."""
        H, W = cam.depth_m.shape
        u, v = int(round(u)), int(round(v))
        v0, v1, u0, u1 = max(0, v - window), min(H, v + window + 1), max(0, u - window), min(W, u + window + 1)
        valid = cam.valid_depth[v0:v1, u0:u1].copy()
        if cam.robot_mask is not None:
            valid &= ~cam.robot_mask[v0:v1, u0:u1]
        if not valid.any():
            return None
        z = float(np.median(cam.depth_m[v0:v1, u0:u1][valid]))
        K = cam.K
        p = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
        return cam.T_base_optical[:3, :3] @ p + cam.T_base_optical[:3, 3]

    def look(self, keys=None):
        keys = keys or (self.s.HEAD, 'navigation')
        packet = self.s.sensors.capture()
        clouds = {k: self.s.cloud(packet.cameras[k]) for k in keys}
        self.remember_floor(np.concatenate(list(clouds.values())))
        self.remember_obstacles(np.concatenate(list(clouds.values())))
        return packet, clouds

    # Short-term floor memory (odometry frame = the base's own command, as docking): floor seen in earlier looks stays
    # seen. The nav camera sees no floor closer than ~0.5 m ahead and the rear camera none within ~2.9 m behind, so a
    # pull that backs the robot up relies on the floor it saw while driving in.
    def odom_ref(self):
        from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET
        b = np.asarray(self.s.group('base').target, float)
        return b[:2].copy(), float(b[2] - LINEARBOT_FRONT_YAW_OFFSET)

    def remember_obstacles(self, scene):
        """Obstacle memory (odometry frame, 3 cm voxels): what earlier looks saw stays an obstacle when the robot no
        longer sees it (walls beside/behind the chassis during a door swing: meal21 fridge chassis hit two walls)."""
        pts = scene[(scene[:, 2] > .05) & (scene[:, 2] < 2.15) & (np.linalg.norm(scene[:, :2], axis=1) < 3.)]
        if not len(pts):
            return
        o, yaw = self.odom_ref()
        w = np.c_[pts[:, :2] @ _rot2(yaw).T + o, pts[:, 2]]
        old = getattr(self, '_obst_odom', np.zeros((0, 3)))
        allp = np.r_[old, w]
        self._obst_odom = (np.unique(np.floor(allp / .03).astype(np.int32), axis=0) + .5) * .03

    def memory_obstacles(self):
        """Remembered obstacles in the current base frame."""
        mem = getattr(self, '_obst_odom', np.zeros((0, 3)))
        if not len(mem):
            return mem
        o, yaw = self.odom_ref()
        return np.c_[(mem[:, :2] - o) @ _rot2(yaw), mem[:, 2]]

    def remember_floor(self, scene):
        floor = scene[np.abs(scene[:, 2]) < .03, :2]
        # the floor the base stands on is free floor too (its own low collision geometry, encoder posture)
        if not hasattr(self, '_footprint'):
            low = self.dock.robot_points()
            low = low[low[:, 2] < .35, :2]
            (x0, y0), (x1, y1) = low.min(0), low.max(0)
            fx, fy = np.meshgrid(np.linspace(x0, x1, int((x1 - x0) / .03) + 2), np.linspace(y0, y1, int((y1 - y0) / .03) + 2))
            self._footprint = np.c_[fx.ravel(), fy.ravel()]
        floor = np.r_[floor, self._footprint]
        o, yaw = self.odom_ref()
        c, s_ = math.cos(yaw), math.sin(yaw)
        w = floor @ np.array([[c, s_], [-s_, c]]) + o
        cells = set(map(tuple, np.floor(w / .05).astype(int)))
        self._floor_odom = getattr(self, '_floor_odom', set()) | cells

    def floor_now(self, scene):
        """dock.floor_seen for the current base frame: this look plus the odometry floor memory."""
        self.dock.observe_floor(scene)
        mem = getattr(self, '_floor_odom', set())
        if not mem:
            return
        o, yaw = self.odom_ref()
        c, s_ = math.cos(yaw), math.sin(yaw)
        w = (np.array(sorted(mem)) + .5) * .05 - o
        b = w @ np.array([[c, -s_], [s_, c]])
        seen = self.dock.floor_seen | set(map(tuple, np.floor(b / .05).astype(int)))
        # single-cell holes between seen floor (depth stride, small occlusions): a cell with >= 6 of its 8 neighbours
        # seen counts as seen
        cand = {(i + di, j + dj) for (i, j) in seen for di in (-1, 0, 1) for dj in (-1, 0, 1)} - seen
        fill = {(i, j) for (i, j) in cand
                if sum((i + di, j + dj) in seen for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj) >= 6}
        self.dock.floor_seen = frozenset(seen | fill)

    def remember_path(self, o0, y0, o1, y1, spacing=.05):
        """Floor the base footprint swept between two odometry poses (it drove there, so it is free floor)."""
        if not hasattr(self, '_footprint'):
            self.remember_floor(np.zeros((0, 3)))
        k = max(2, int(np.ceil(np.linalg.norm(np.subtract(o1, o0)) / spacing)) + 1)
        cells = set()
        for f in np.linspace(0, 1, k):
            o = np.asarray(o0) + f * (np.asarray(o1) - np.asarray(o0)); yaw = y0 + f * (y1 - y0)
            w = self._footprint @ _rot2(yaw).T + o
            cells |= set(map(tuple, np.floor(w / .05).astype(int)))
        self._floor_odom = getattr(self, '_floor_odom', set()) | cells

    def approach_handle(self, description, standoff=.62, ev=None, max_steps=8, tol=.03, lead=.45):
        """Drive to `standoff` in front of the pointed handle, square to its panel (straight segments, re-looked).

        Each segment is swept against the current views with the robot's own geometry (docking's checks)."""
        ev = ev if ev is not None else {}
        log = ev.setdefault('approach', [])
        track = None       # the handle's predicted base-frame position after each commanded move
        for step in range(max_steps):
            h, scene = self.find_handle(description, near=track, ev=ev)
            if h is None and step == 0 and not ev.get('backed_up'):
                # too close for the pointer to see the fixture whole (microwave from 1.12 m): back up and look again
                robot = self.dock.robot_points(); self.floor_now(scene)
                tree = self.dock.obstacles(np.r_[scene, self.memory_obstacles(), self.rear_cloud()], robot)
                for back in (.40, .25):
                    if self.dock.swept_clear(robot, tree, -back, 0., 0.):
                        self.dock.move(-back, 0., 0.); ev['backed_up'] = back
                        break
                if ev.get('backed_up'):
                    h, scene = self.find_handle(description, near=track, ev=ev)
            if h is None:
                log.append(dict(step=step, found=False, tracked=None if track is None else np.round(track, 3).tolist()))
                return False
            g = self.handle_geometry(h['surface'], h['info'])
            self.tracked = g['centre'].copy()
            dyaw = math.atan2(-g['normal'][1], -g['normal'][0])
            # where the handle should end up in the base frame: drawers (level bars) straight ahead at the stand-off;
            # vertical bars only have level grasps in front of the grasping arm's own shoulder (reach sweep 12-23:
            # none with the bar centred between the arms), 0.55 m ahead, 0.22 m to that arm's side
            want = self.stand_target(g, standoff)
            goal = g['centre'][:2] - _rot2(dyaw) @ want
            # come in straight along the handle's line over the last `lead` metres: the floor behind the stand pose
            # (where a pull or probe backs the robot) is then floor the base itself has driven over
            on_line = abs((_rot2(dyaw).T @ goal)[1]) < .03 and abs(dyaw) < math.radians(4)
            robot = self.dock.robot_points()
            self.floor_now(scene)
            tree = self.dock.obstacles(np.r_[scene, self.memory_obstacles()], robot)
            aim = goal
            if not on_line:
                # the longest lead-in whose first move is clear (sideways floor near the robot is often unseen)
                for ld in (lead, .30, .15):
                    pre = g['centre'][:2] - _rot2(dyaw) @ (want + np.array([ld, 0.]))
                    if (_rot2(dyaw).T @ pre)[0] < .05:
                        continue
                    d_ = pre if np.linalg.norm(pre) <= .4 else pre / np.linalg.norm(pre) * .4
                    if self.dock.swept_clear(robot, tree, d_[0], d_[1], dyaw if np.linalg.norm(pre) <= .4 else 0.):
                        aim = pre; break
            log.append(dict(step=step, handle=np.round(g['centre'], 3).tolist(), goal=np.round(goal, 3).tolist(),
                            aim='goal' if aim is goal else 'lead-in', dyaw_deg=round(math.degrees(dyaw), 1)))
            if np.linalg.norm(goal) < tol and abs(dyaw) < math.radians(3):
                return True
            if step == max_steps - 1 and np.linalg.norm(goal) < 2 * tol and abs(dyaw) < math.radians(5):
                return True     # close enough: the grasp is planned from wherever the base stands
            # translate at most 0.4 m, then turn (the handle stays in view while it is ahead)
            dxy = aim if np.linalg.norm(aim) <= .4 else aim / np.linalg.norm(aim) * .4
            turn = dyaw if np.linalg.norm(aim) <= .4 else 0.
            if not self.dock.swept_clear(robot, tree, dxy[0], dxy[1], turn):
                log[-1]['blocked'] = True; return False
            o0, y0 = self.odom_ref()
            self.dock.move(dxy[0], dxy[1], turn)
            o1, y1 = self.odom_ref()
            self.remember_path(o0, y0, o1, y1)
            c_, s_ = math.cos(-turn), math.sin(-turn)
            p = g['centre'][:2] - dxy
            track = np.r_[np.array([[c_, -s_], [s_, c_]]) @ p, g['centre'][2]]
        return False

    def find_handle(self, description, near=None, keys=None, ev=None):
        """Pointed handle -> (surface points, info) in the base frame; nearest straight-ahead one, or nearest `near`."""
        from cross_episode_sim.perception.handle_surface import observed_handle_surface
        packet, clouds = self.look(keys)
        scene = np.concatenate(list(clouds.values()))
        found = []
        for key in clouds:
            cam = packet.cameras[key]
            ans = self.pointer().point(Image.fromarray(cam.rgb), description)
            for (u, v) in ans.get('points', []):
                p = self.pixel_point(cam, u, v)
                if p is None:
                    continue
                try:
                    surface, info = observed_handle_surface(scene, p)
                except ValueError as exc:
                    # the pointer often marks the door, not its slim bar (microwave: 14 cm off on the window): the
                    # nearest bar-shaped protrusion on the same observed panel
                    surface, info = self.panel_bar_near(scene, p)
                    if ev is not None:
                        ev.setdefault('handle_rejected', []).append(dict(view=key, point=np.round(p, 3).tolist(), why=str(exc),
                                                                         panel_bar=None if surface is None else np.round(np.median(surface, 0), 3).tolist()))
                    if surface is None:
                        continue
                    found.append(dict(view=key, pixel=[float(u), float(v)], point=p, surface=surface, info=info, fallback=True))
                    continue
                found.append(dict(view=key, pixel=[float(u), float(v)], point=p, surface=surface, info=info))
            direct = [f for f in found if not f.get('fallback')]
            if (direct if self.PREFER_DIRECT else found) and near is None:
                break     # the head view found it; the nav view is only a fallback
        if self.PREFER_DIRECT and any(not f.get('fallback') for f in found):
            # a handle the pointer hit beats a bar guessed beside a miss (meal22/23 fridge s1: the head-view point
            # fell on the freezer front and the nearest bar there was the freezer handle)
            found = [f for f in found if not f.get('fallback')]
        if near is not None:
            # a remembered handle (this robot opened it): only a pointed handle close to it, else the protruding bar
            # measured in depth at the remembered point itself
            # tight gate: a stacked column has other bars ~10-20 cm away (set_table_000030 s1 jumped to one 9 cm lower)
            found = [f for f in found if np.linalg.norm(np.median(f['surface'], 0)[:2] - near[:2]) < .06
                     and abs(np.median(f['surface'], 0)[2] - near[2]) < .04]
            if not found:
                try:
                    surface, info = observed_handle_surface(scene, np.asarray(near, float), max_point_distance=.05)
                    found = [dict(view='remembered', pixel=None, point=np.asarray(near, float), surface=surface, info=info)]
                except ValueError as exc:
                    if ev is not None:
                        ev.setdefault('handle_rejected', []).append(dict(view='remembered', why=str(exc)))
        if not found:
            return None, scene
        k = self.ordinal(description) if near is None else None
        if k is not None:
            # the description names which handle of a stacked column: count the handles measured in depth
            g0 = self.handle_geometry(found[0]['surface'], found[0]['info'])
            col = self.column_handles(scene, g0)
            if ev is not None:
                ev.setdefault('column', []).append(dict(ordinal=k, handles_z=[round(float(c[2]), 3) for c in col]))
            if col:
                pick = col[len(col) // 2] if k == 'mid' else col[k] if -len(col) <= k < len(col) else None
                if pick is not None:
                    try:
                        surface, info = observed_handle_surface(scene, pick, max_point_distance=.08)
                        return dict(view='column', pixel=None, point=pick, surface=surface, info=info), scene
                    except ValueError as exc:
                        if ev is not None:
                            ev['column'][-1]['why'] = str(exc)
        if near is not None:
            best = min(found, key=lambda f: np.linalg.norm(f['surface'].mean(0) - near))
        else:
            # the pointer's own first answer among candidates roughly ahead (a drawer column has several handles
            # straight ahead; geometry cannot tell which one the description names)
            ahead = [f for f in found if abs(f['point'][1]) < .35 + .3 * abs(f['point'][0])]
            best = ahead[0] if ahead else min(found, key=lambda f: (abs(f['point'][1]) + .3 * f['point'][0]))
        return best, scene

    ORDINALS = (('second from the top', 1), ('second from top', 1), ('second from the bottom', -2), ('second from bottom', -2),
                ('top', 0), ('upper', 0), ('bottom', -1), ('lowest', -1), ('lower', -1), ('middle', 'mid'))

    def panel_bar_near(self, scene, p, radius=.25, seed=0):
        """Nearest bar-shaped protrusion (1.2-8 cm off a vertical panel, thin, 6-45 cm long) within `radius` of a
        pointed panel point, measured in depth. Returns (surface, info) like observed_handle_surface, or (None, None)."""
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        local = scene[np.linalg.norm(scene - p, axis=1) < radius + .05]
        if len(local) < 80:
            return None, None
        rng = np.random.default_rng(seed); best = None
        near = local[np.linalg.norm(local - p, axis=1) < .12]
        if len(near) < 20:
            return None, None
        for _ in range(150):
            a, b, c = near[rng.choice(len(near), 3, replace=False)]
            nrm = np.cross(b - a, c - a); sz = np.linalg.norm(nrm)
            if sz < 1e-8:
                continue
            nrm /= sz
            if abs(nrm[2]) > .35:
                continue
            score = int((np.abs((local - a) @ nrm) < .006).sum())
            if best is None or score > best[0]:
                best = (score, a, nrm)
        if best is None or best[0] < 80:
            return None, None
        _, anchor, nrm = best
        if np.dot(nrm, -anchor) < 0:
            nrm = -nrm
        off = (local - anchor) @ nrm
        fg = local[(off > .012) & (off < .08)]
        if len(fg) < 12:
            return None, None
        vox, inv = np.unique(np.floor(fg / .005).astype(int), axis=0, return_inverse=True)
        pairs = cKDTree((vox + .5) * .005).query_pairs(.011, output_type='ndarray')
        _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(vox), len(vox))),
                                      directed=False)
        lab = lab[inv.ravel()]
        bars = []
        for k in np.unique(lab):
            cpt = fg[lab == k]
            if len(cpt) < 15:
                continue
            q = cpt - cpt.mean(0)
            depth = float(np.ptp(q @ nrm))
            u, sv, vt = np.linalg.svd(q - np.outer(q @ nrm, nrm), full_matrices=False)
            ext = np.ptp(q @ vt.T, axis=0)
            if depth < .05 and .06 < ext[0] < .45 and ext[1] < .05:
                bars.append((float(np.linalg.norm(cpt - p, axis=1).min()), cpt))
        bars = [b for b in bars if b[0] < radius]
        if not bars:
            return None, None
        d, surf = min(bars, key=lambda b: b[0])
        return surf, dict(panel_normal=nrm.tolist(), panel_anchor=anchor.tolist(), panel_inliers=best[0],
                          surface_points=len(surf), panel_bar_dist=round(d, 3))

    def column_handles(self, scene, g):
        """Handles stacked in the pointed handle's panel column (depth only): bars protruding 1.2-8 cm from the panel
        plane within 8 cm sideways of it, grouped by height. Returns their centres, highest first."""
        rel = scene - g['anchor']
        off = rel @ g['normal']; lat = (scene - g['centre']) @ g['bar']
        pts = scene[(off > .012) & (off < .08) & (np.abs(lat) < .08) & (scene[:, 2] > .08) & (scene[:, 2] < 1.9)]
        if not len(pts):
            return []
        z = np.sort(pts[:, 2]); groups, start = [], 0
        for i in range(1, len(z) + 1):
            if i == len(z) or z[i] - z[i - 1] > .04:
                if i - start >= 15:
                    groups.append(z[start:i])
                start = i
        from cross_episode_sim.perception.handle_surface import observed_handle_surface
        out = []
        for gz in groups:
            sel = pts[(pts[:, 2] >= gz[0]) & (pts[:, 2] <= gz[-1])]
            c = np.median(sel, 0)
            # a handle is a short thin bar standing off the panel; counter edges and drawer-front lips run the
            # whole width
            try:
                surf, _ = observed_handle_surface(scene, c, max_point_distance=.05)
            except ValueError:
                continue
            length = float(np.ptp((surf - surf.mean(0)) @ g['bar']))
            if not (np.ptp(surf[:, 2]) < .035 and .06 < length < .45):
                continue
            # a counter's front edge has the counter top right above it, receding behind the panel plane (st36
            # seed 1: the edge at 0.913 counted as a handle); a drawer handle has drawer face above or below it
            m = np.median(surf, 0)
            top = int(np.sum((scene[:, 2] > m[2] + .005) & (scene[:, 2] < m[2] + .05) & (off < -.02) & (off > -.40)
                             & (np.abs(lat) < .08)))
            face = scene[(np.abs(off) < .008) & (np.abs(lat) < .08)]
            above = int(np.sum((face[:, 2] > m[2] + .03) & (face[:, 2] < m[2] + .08)))
            below = int(np.sum((face[:, 2] < m[2] - .03) & (face[:, 2] > m[2] - .08)))
            if top <= 30 and max(above, below) >= 10:
                out.append(m)
        return sorted(out, key=lambda c: -c[2])

    def ordinal(self, description):
        d = description.lower()
        for word, k in self.ORDINALS:
            if word in d:
                return k
        return None

    def stand_target(self, g, standoff):
        if abs(g['bar'][2]) > .7:            # vertical bar
            return np.array([.55, -.22 if self.door_side == 'right' else .22])
        return np.array([standoff, 0.])

    door_side = 'right'

    @staticmethod
    def handle_geometry(surface, info):
        n = np.asarray(info['panel_normal'], float); n[2] = 0.; n = _unit(n)          # outward (toward the robot)
        anchor = np.asarray(info['panel_anchor'], float)
        c = np.median(surface, 0)
        X = surface - surface.mean(0)
        bar = np.linalg.svd(X - np.outer(X @ n, n), full_matrices=False)[2][0]          # main axis within the panel
        length = float(np.ptp(X @ bar))
        front = float(np.max((surface - anchor) @ n))                                     # bar front off the panel
        mid = float(np.median((surface - anchor) @ n))
        c = c - ((c - anchor) @ n - mid) * n
        return dict(centre=c, normal=n, bar=_unit(bar), length=length, front=front, mid=mid, anchor=anchor)

    # ------------------------------------------------------------------ arm
    def hand_links(self, side):
        s_ = side[0].upper()
        return [f'gripper_{s_}', f'tip_left_{s_}', f'tip_right_{s_}']

    def obstacles(self, scene, exclude_centre=None, exclude_r=0.):
        from scipy.spatial import cKDTree  # noqa: F401
        lo, hi = self.s.geo['base_column']
        pts = scene[(scene[:, 2] > FLOOR_CLEARANCE_M) & (np.linalg.norm(scene[:, :2], axis=1) < 1.6)]
        pts = pts[~np.all((pts >= lo) & (pts <= hi), axis=1)]
        if exclude_centre is not None:
            pts = pts[np.linalg.norm(pts - exclude_centre, axis=1) > exclude_r]
        return pts

    def grasp_candidates(self, g):
        """Handle grasps: approach into the panel (level, then pitched), closing across the bar; tips short of it."""
        out = []
        for pitch in (0, 20, -20, 40, -40, 60):
            t = math.radians(pitch)
            a = _unit(-math.cos(t) * g['normal'] - math.sin(t) * UP)
            jaw = np.cross(g['bar'], a)
            if np.linalg.norm(jaw) < .3:
                continue
            # TCP (fingertips) at the bar middle, but never closer than tip_gap to the panel along the approach
            mid = max(g['mid'], g['front'] - .03) if self.DEPTH_FROM_FRONT else g['mid']
            room = (mid - self.tip_gap) / max(math.cos(t), .3)
            tcp = g['centre'] + min(.005, room) * a
            for flip in (1., -1.):
                T = _frame(a, flip * jaw); T[:3, 3] = tcp
                out.append(dict(T=T, pitch=pitch))
        return out

    def plan_to(self, side, arm, T, world=None, exempt=False, q0=None):
        from scipy.spatial.transform import Rotation
        from curobo._src.geom.types import SceneCfg
        if world is not None:
            arm.planner.update_world(SceneCfg(cuboid=world))
        q0 = self.s.group(_side_groups(side)[0]).joint_pos.copy() if q0 is None else np.asarray(q0, float)
        if exempt:
            arm.planner.disable_link_collision(self.hand_links(side))
        try:
            path = arm.plan(q0, np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat(scalar_first=True)].tolist())
        except ValueError as exc:       # e.g. world larger than the planner's collision cache
            raise RuntimeError(f'planner: {exc}') from exc
        finally:
            if exempt:
                arm.planner.enable_link_collision(self.hand_links(side))
        return np.column_stack([np.interp(np.arange(0, (len(path) - 1) * arm.dt + DT - 1e-9, DT),
                                          np.arange(len(path)) * arm.dt, path[:, j]) for j in range(path.shape[1])])

    def grasp_handle(self, description, side='auto', near=None, ev=None, hold_at=None):
        """Find, lift-search and grasp a handle. Returns (side, arm, geometry, grasp T) or raises RuntimeError."""
        s = self.s
        ev = ev if ev is not None else {}
        h, scene = self.find_handle(description, near=near, ev=ev)
        if h is None:
            raise RuntimeError(f'no handle found for {description!r}')
        g = self.handle_geometry(h['surface'], h['info'])
        ev['handle'] = dict(view=h['view'], centre=np.round(g['centre'], 3).tolist(), normal=np.round(g['normal'], 3).tolist(),
                            bar=np.round(g['bar'], 2).tolist(), length=round(g['length'], 3), front=round(g['front'], 3),
                            mid=round(g['mid'], 3),
                            points=len(h['surface']))
        side = ('left' if g['centre'][1] > 0 else 'right') if side == 'auto' else side
        ev['side'] = side
        # a long vertical bar (fridge: 0.9 m, seen partly from close range) can be held anywhere along it: try grasp
        # points from its observed top end down (meal23 fridge: the observed middle at 0.96 m left no insertion
        # under the bar's upper part; meal21 held it level at 1.32 m)
        g0 = g
        points = [0.]
        if abs(g['bar'][2]) > .7 and g['length'] > .20:
            up = g['bar'] if g['bar'][2] > 0 else -g['bar']
            half = g['length'] / 2 - .06
            points = [half, 0., -half]
            if hold_at is not None:
                # closing: hold the bar first where the open held it. The observed piece's top end landed on the bar's
                # top mount (meal21/22 fridge, z 1.58); fingertips beside the mount post stayed pressed on the door
                # and dragged a just-shut door 1.3-2.3 deg open on release. Mid-bar grasps (meal23, 0.99) released clean.
                at = float((np.asarray(hold_at, float) - g0['centre']) @ up)
                points = [at] + sorted(points, key=lambda o: abs(o - at))
        for k, off in enumerate(points):
            g = dict(g0); g['centre'] = g0['centre'] + (off * up if off else 0.)
            ev.setdefault('grasp_points', []).append(round(float(g['centre'][2]), 3))
            try:
                return self._grasp_at(side, g, scene, ev)
            except RuntimeError:
                if k == len(points) - 1:
                    raise

    # face movement at the handle that counts as ajar. The grazing side view of the door biases the shut-vs-after
    # comparison by ~9 mm (meal22 replays: truly shut 0.87 cm, 1.5 cm -> 2.4, 3.2 cm -> 4.1)
    SHUT_TOL = .015

    @staticmethod
    def face_plane(pts, centre, prior, half=.30, max_dev_deg=15., band=.10, seed=0):
        """Vertical door face near `centre` (base frame) whose normal is within max_dev_deg of `prior` (horizontal,
        outward). RANSAC over points within `half` along the face and `band` in front/behind; returns (anchor, normal).
        fit_panel locked onto a surface 90 deg off (the fridge side) when the held hand hid the door face (meal22)."""
        prior = _unit(np.r_[np.asarray(prior, float)[:2], 0.]); tan = np.array([-prior[1], prior[0], 0.])
        rel = pts - centre
        P = pts[(np.abs(rel @ tan) < half) & (np.abs(rel @ prior) < band) & (np.abs(rel[:, 2]) < .20)]
        if len(P) < 200:
            raise ValueError(f'door face: {len(P)} points')
        rng = np.random.default_rng(seed); best = None; cmin = math.cos(math.radians(max_dev_deg))
        for _ in range(300):
            a, b = P[rng.choice(len(P), 2, replace=False)]
            v = b - a; v[2] = 0.
            if np.linalg.norm(v) < .05:
                continue
            n = _unit(np.r_[-v[1], v[0], 0.]); n = n if n @ prior > 0 else -n
            if n @ prior < cmin:
                continue
            cnt = int((np.abs((P - a) @ n) < .004).sum())
            if best is None or cnt > best[0]:
                best = (cnt, a, n)
        if best is None or best[0] < 150:
            raise ValueError('door face: no plane near the remembered direction')
        _, a, n = best
        inl = P[np.abs((P - a) @ n) < .004]
        # refine: least squares on the inliers (vertical plane)
        c = inl.mean(0); X = (inl - c)[:, :2]
        w = np.linalg.svd(X, full_matrices=False)[2][-1]; n2 = _unit(np.r_[w, 0.]); n2 = n2 if n2 @ n > 0 else -n2
        return c, n2

    def face_prior(self, mem, ref=None):
        """The door's closed-face normal measured before it was opened (odometry), in the current base frame."""
        ref = ref or self.odom()
        sf = mem.get('shut_face') or {}
        if 'normal' not in sf:
            return None
        return np.r_[_rot2(ref[1]).T @ np.asarray(sf['normal'], float), 0.]

    def door_moved(self, shut_ref, mem=None):
        """How far the door face at the released handle moved out (toward the robot) since the shut look: the face
        between the handle and the hinge refitted near the shut direction; its offset from the shut plane at the
        handle."""
        a_od, n_od, h_od = shut_ref
        ref = self.odom()
        h_b = self.to_base(h_od, ref)
        n_b = _unit(np.r_[_rot2(ref[1]).T @ np.asarray(n_od), 0.])
        a_b = self.to_base(a_od, ref)
        _, clouds = self.look(); pts = np.concatenate(list(clouds.values()))
        try:
            c, n = self.face_plane(pts, h_b, n_b)
        except ValueError as exc:
            return dict(fit=str(exc)[:60])
        # the refitted plane at the handle point, measured along the shut normal
        hp = h_b - float((h_b - c) @ n) / max(float(n @ n_b), .5) * n_b
        out = float((hp - h_b) @ n_b) - float((a_b - h_b) @ n_b)
        return dict(out_m=round(out, 4), turn_deg=round(math.degrees(math.acos(float(np.clip(n @ n_b, -1, 1)))), 1))

    def push_shut(self, side, shut_ref, mem, ev):
        """Push the door shut with the tucked hand closed into a fist: the base drives the fist into the face until
        the door stops against its frame, then backs off. After a close the robot stands so near the door that the
        tucked hand is ~7 cm from the face (meal22: no arm pose 5 cm off the face was plannable); a fist cannot hook
        the bar on the way back."""
        s = self.s
        a_od, n_od, h_od = shut_ref
        ref = self.odom()
        h_b = self.to_base(h_od, ref)
        n = _unit(np.r_[_rot2(ref[1]).T @ np.asarray(n_od), 0.])
        _, clouds = self.look(); scene = np.concatenate(list(clouds.values()))
        fc, nf = self.face_plane(scene, h_b, n)
        arm = s.planner(side, 8)
        s.set_gripper(side, GRIP_CLOSED)
        tcp = s.tool_pose(arm, side)
        gap = float((tcp - fc) @ nf)                       # fist to face along the outward normal
        hit = tcp - gap * nf
        # 10 cm round the fist's hit point: a microwave's glass window gives no depth (t76 meal21 s1: 0 points at 5 cm)
        near = scene[np.linalg.norm(scene - hit, axis=1) < .10]
        on_face = int((np.abs((near - fc) @ nf) < .012).sum())
        ev['push_shut'] = dict(fist=np.round(tcp, 3).tolist(), gap=round(gap, 3), face_points=on_face)
        try:
            if not (0. < gap < .25) or on_face < 40:
                raise RuntimeError(f'push shut: no door face in front of the fist (gap {gap:.2f} m, {on_face} points)')
            g_push = dict(centre=hit, normal=nf, bar=UP)
            pushed, why = self.slide(side, arm, -nf, gap + .04, g_push, ev, pushing=True)
            ev['push_shut'].update(pushed=round(pushed, 4), stop=why)
            back, bwhy = self.slide(side, arm, nf, .06, g_push, ev, pushing=True)
            ev['push_shut'].update(back=round(back, 4), back_stop=bwhy)
        finally:
            s.set_gripper(side, GRIP_OPEN)

    def tool_matrix(self, arm, side):
        """Current TCP pose (4x4, sensor base frame) from the arm encoders through the planner's kinematics."""
        import torch
        from curobo.types import JointState
        s = self.s
        q = s.group(_side_groups(side)[0]).joint_pos
        st = JointState.from_position(torch.tensor(np.asarray(q, float)[None], device='cuda', dtype=torch.float32), joint_names=arm.names)
        k = arm.planner.compute_kinematics(st)
        tp = k.tool_poses if hasattr(k, 'tool_poses') else k.ee_pose
        pose = tp[arm.planner.tool_frames[0]] if isinstance(tp, dict) else tp
        if hasattr(pose, 'get_link_pose'):
            pose = pose.get_link_pose(arm.planner.tool_frames[0])
        w, x, y, z = pose.quaternion.reshape(-1)[:4].cpu().numpy().astype(float)
        M = np.eye(4)
        M[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
        M[:3, 3] = pose.position.reshape(-1)[:3].cpu().numpy()
        return M

    # lift-carried parts, (front, left, up) relative to the base origin / lift height: the lift link plate and the
    # tucked arms (measured from the model's collision geometry)
    LIFT_PARTS = (((-.40, -.42, .246), (.29, .42, .392)), ((-.15, -.50, .46), (.52, .50, .88)))

    def lift_floor(self, scene, clearance=.03):
        """Lowest lift keeping the lift link and the tucked arms above every observed point under them (a counter edge
        next to the robot: m4/meal24 microwave close, the lift link came down on the counter)."""
        s = self.s
        lift = float(s.group('lift').joint_pos[0]); low = s.lift_range[0]
        pts = self.obstacles(scene)
        for (x0, y0, z0), (x1, y1, z1) in self.LIFT_PARTS:
            p = pts[(pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1) & (pts[:, 2] < lift + z1)]
            if len(p) > 20:
                low = max(low, float(np.percentile(p[:, 2], 99)) - z0 + clearance)
        return low

    def _grasp_at(self, side, g, scene, ev):
        s = self.s
        sz = s.geo['shoulder'][2]
        # level bars: shoulder ~10 cm above (pitched-down approach); vertical bars: shoulder ~5 cm below the grasp
        # vertical bars: level grasps hold ~13 cm above the shoulder (reach sweep 12-23 dz 0..+.15; meal21 fridge held
        # at shoulder + .13, failed at + .05)
        want = float(g['centre'][2]) + (-.13 if abs(g['bar'][2]) > .7 else .10) - sz
        ceiling = s.lift_ceiling(scene)
        cap = max(ceiling, float(s.group('lift').joint_pos[0]))
        low = self.lift_floor(scene)
        ev['lift_floor_observed'] = round(low, 3)
        lifts = []
        # vertical bars low on a cabinet: the only grasp is pitched ~60 deg down from a shoulder well above it; at
        # lifts <= 0.25 nothing plans even in an empty world (cs21 bar at 0.57 m: 0.35 plans 2/2). Level drawer bars
        # keep the full range (they grasp at 0.16-0.21)
        floor = s.lift_range[0] + (.09 if abs(g['bar'][2]) > .7 else 0.)
        for dz in (0., -.08, .08, -.16, .16, .26):
            hgt = float(np.clip(want + dz, max(floor, low), max(cap, low)))
            if all(abs(hgt - x) > .03 for x in lifts):
                lifts.append(hgt)
        if want < floor and floor + .10 <= cap and all(abs(floor + .10 - x) > .03 for x in lifts):
            lifts.append(floor + .10)
        ev.update(lift_wanted=round(want, 3), lift_ceiling=round(ceiling, 3))
        ev.setdefault('tries', [])
        cands = self.grasp_candidates(g)
        sx, sy, _ = s.geo['shoulder']
        for lift in lifts:
            s.move_lift(lift)
            # try the pitch closest to the shoulder-to-handle line first (level approaches from far above fail)
            sh = np.array([sx, -sy if side == 'right' else sy, lift + sz])
            down = math.degrees(math.atan2(sh[2] - g['centre'][2], max(.2, float(np.hypot(*(g['centre'][:2] - sh[:2]))))))
            cands.sort(key=lambda c: abs(c['pitch'] - down))
            world_pts = self.obstacles(scene)
            near_handle = np.linalg.norm(world_pts - g['centre'], axis=1) < .03
            obstacles = s.boxes(world_pts[~near_handle], .02, 'observed')
            # insertion: the hand may touch the bar it grips, nowhere else -- for a long bar only its piece around the
            # grasp point is exempt (its other parts stay obstacles for the forearm)
            insert_world = s.boxes(world_pts[np.linalg.norm(world_pts - g['centre'], axis=1) > .14], .02, 'observed')
            arm = s.planner(side, max(len(obstacles), len(insert_world)) + 8)
            for c in cands:
                pre = c['T'].copy(); pre[:3, 3] -= .12 * c['T'][:3, 2]
                try:
                    p_pre = self.plan_to(side, arm, pre, obstacles)
                except RuntimeError as exc:
                    # a steep approach to a low cabinet bar puts the 12 cm pre-grasp against the face around it
                    # (cs21: plans once points within 20 cm of it are dropped): a 7 cm pre-grasp, the whole hand still
                    # checked against everything but the handle's own 14 cm neighbourhood (insertion's world)
                    pre = c['T'].copy(); pre[:3, 3] -= .07 * c['T'][:3, 2]
                    try:
                        p_pre = self.plan_to(side, arm, pre, insert_world)
                    except RuntimeError:
                        ev['tries'].append(dict(lift=round(lift, 3), pitch=c['pitch'], fail='pre: ' + str(exc)[-60:])); continue
                    ev['tries'].append(dict(lift=round(lift, 3), pitch=c['pitch'], pre='planned (short)'))
                    ev['tries'][-1]['short_pre'] = True
                if not (ev['tries'] and ev['tries'][-1].get('short_pre') and ev['tries'][-1].get('pitch') == c['pitch']
                        and 'fail' not in ev['tries'][-1] and ev['tries'][-1].get('lift') == round(lift, 3)):
                    ev['tries'].append(dict(lift=round(lift, 3), pitch=c['pitch'], pre='planned'))
                # the insertion is planned from the pre-grasp's end before the arm moves: a failed insertion costs no
                # motion (meal22 fridge on tree 44: failed inserts left the hand at the door, later tries failed)
                try:
                    self.plan_to(side, arm, c['T'], insert_world, exempt=True, q0=p_pre[-1])
                except RuntimeError as exc:
                    ev['tries'][-1]['fail'] = 'insert: ' + str(exc)[-60:]; continue
                s.phase = 'handle_pre'; s.run_path(side, p_pre, DT, grip=GRIP_OPEN)
                s.set_gripper(side, GRIP_OPEN)
                try:
                    p_in = self.plan_to(side, arm, c['T'], insert_world, exempt=True)
                except RuntimeError as exc:
                    ev['tries'][-1]['fail'] = 'insert (after pre): ' + str(exc)[-60:]
                    s._retreat(side, arm, None); continue
                s.phase = 'handle_insert'; s.run_path(side, p_in, DT, grip=GRIP_OPEN)
                if s.diagnostic is not None:
                    ev['tries'][-1]['private'] = s.diagnostic('handle', side)
                gap = s.set_gripper(side, GRIP_CLOSED)
                ev['tries'][-1]['gap_m'] = round(gap, 4)
                if gap > HOLD_GAP_M:
                    ev['grasp'] = dict(pitch=c['pitch'], lift=round(float(s.group('lift').joint_pos[0]), 3),
                                       reached=np.round(s.tool_pose(arm, side), 3).tolist(), target=np.round(c['T'][:3, 3], 3).tolist())
                    return side, arm, g, c['T']
                # closed on nothing: open, back out along the approach, tuck, next candidate
                s.set_gripper(side, GRIP_OPEN)
                if self.RECOVER_EMPTY_GRASP:
                    self._recover_empty(side, arm, c['T'], pre, ev); continue
                try:
                    s.run_path(side, self.plan_to(side, arm, pre, None, exempt=True), DT, grip=GRIP_OPEN)
                except RuntimeError:
                    pass
                s._retreat(side, arm, None)
            ev.setdefault('lift_search', []).append(round(lift, 3))
        raise RuntimeError('no handle grasp held (planned/closed empty at every lift)')

    def _recover_empty(self, side, arm, T, pre, ev):
        """After an empty close: back the open hand out along the approach (the pre-grasp, else 7 or 4 cm), then tuck;
        tuck with the hand exempt if the plain tuck fails. An arm left at the handle makes every later plan fail
        (meal21 s0 microwave on tree 60: the third back-out and tuck failed silently, the next 50 plans all failed)."""
        s = self.s
        log = ev['tries'][-1].setdefault('recover', {})
        outs = [pre] + [T.copy() for _ in range(2)]
        for o, dist in zip(outs[1:], (.07, .04)):
            o[:3, 3] = T[:3, 3] - dist * T[:3, 2]
        for o, name in zip(outs, ('pre', '7cm', '4cm')):
            try:
                s.run_path(side, self.plan_to(side, arm, o, None, exempt=True), DT, grip=GRIP_OPEN)
                log['backout'] = name; break
            except RuntimeError as exc:
                log.setdefault('backout_failed', []).append(f'{name}: {str(exc)[-50:]}')
        q = s.group(_side_groups(side)[0]).joint_pos
        for exempt in (False, True):
            if exempt:
                arm.planner.disable_link_collision(self.hand_links(side))
            try:
                s.phase = 'retreat'; s.run_path(side, arm.plan_joints(q, np.zeros(6)), arm.dt)
                log['tuck'] = 'hand exempt' if exempt else 'planned'; return
            except RuntimeError as exc:
                log.setdefault('tuck_failed', []).append(str(exc)[-80:])
            finally:
                if exempt:
                    arm.planner.enable_link_collision(self.hand_links(side))
        raise RuntimeError(f'arm left at the handle after an empty grasp: no back-out or tuck planned ({log})')

    def release(self, side, arm, T, scene=None, back=.10, out_dir=None):
        """Open the hand, clear the fingers off the handle (arm straight out, else the base backs away), then tuck.

        Tucking straight from the grasp pose drags whatever the open fingers still surround: a just-closed fridge door
        reopened 4-5 deg (meal21/22), a microwave 6 deg (meal24)."""
        s = self.s
        s.set_gripper(side, GRIP_OPEN)
        here = s.tool_pose(arm, side)
        # T is the grasp target planned before the door swung; the held hand turned with the bar since. Backing out
        # with T's orientation rotated the open hand ~9 deg about the bar and the fingertip dragged a just-shut
        # fridge door open 5 deg (meal22: tip_left_R on the door the whole back-out). Keep the hand's current
        # orientation and leave along its current approach axis first.
        Tn = self.tool_matrix(arm, side)
        self.events[-1]['release_turn_deg'] = round(math.degrees(math.acos(float(np.clip(Tn[:3, 2] @ T[:3, 2], -1, 1)))), 1)
        T = Tn
        dirs = [-np.asarray(Tn[:3, 2], float)]
        if out_dir is not None:
            dirs.append(_unit(np.r_[np.asarray(out_dir, float)[:2], 0.]))
        dirs = [dirs[0]] + [x for x in dirs[1:] if float(dirs[0] @ x) < .99]
        log = self.events[-1].setdefault('backout', [])
        cleared = False
        for dist in (back, .07, .05):
            for away in dirs:
                out = T.copy(); out[:3, 3] = here + dist * away
                try:
                    p_out = self.plan_to(side, arm, out, [], exempt=True)
                except RuntimeError:
                    continue
                s.phase = 'handle_out'; s.run_path(side, p_out, DT, grip=GRIP_OPEN)
                log.append(dict(arm=round(dist, 2))); cleared = True
                break
            if cleared:
                break
        if not cleared:
            # the base backs the still arm away so the open fingers slide off the bar
            _, clouds = self.look()
            sc = np.concatenate(list(clouds.values()))
            robot = self.dock.robot_points(); self.floor_now(sc)
            tree = self.dock.obstacles(np.r_[sc, self.memory_obstacles(), self.rear_cloud()], robot)
            far = np.linalg.norm(robot - here, axis=1) > .25
            for dist in (back, .06):
                for away in dirs:
                    if np.linalg.norm(away[:2]) < .3:
                        continue
                    d = dist * away[:2] / np.linalg.norm(away[:2])
                    if self.dock.swept_clear(robot[far], tree, d[0], d[1], 0.):
                        s.phase = 'handle_out_base'; self.dock.move(d[0], d[1], 0.)
                        log.append(dict(base=np.round(d, 3).tolist())); cleared = True
                        break
                if cleared:
                    break
        if not cleared:
            log.append('no way to clear the fingers: tucking from the grasp pose')
        if scene is not None:
            from curobo._src.geom.types import SceneCfg
            boxes = s.boxes(self.obstacles(scene), .02, 'observed')
            arm = s.planner(side, len(boxes) + 8)
            arm.planner.update_world(SceneCfg(cuboid=boxes))
        s._retreat(side, arm, None)

    # ------------------------------------------------------------------ base slide with the hand holding
    def slide(self, side, arm, direction, distance, g, ev, pushing=False):
        """Move the base by up to `distance` along `direction` (base frame, horizontal) with the arm joints held.

        Stops at resistance (held hand lags the base, or the base lags its command), at a blocked step, or when the
        hand lets go. Returns the travelled distance measured by the base encoders."""
        s = self.s
        d = _unit(np.r_[direction[:2], 0.])
        arm_q = s.group(_side_groups(side)[0]).joint_pos.copy()
        tcp0 = s.tool_pose(arm, side)
        base0 = np.asarray(s.group('base').target, float).copy()
        from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET
        yaw = base0[2] - LINEARBOT_FRONT_YAW_OFFSET
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        dw = R @ d[:2]                         # world direction of the slide (heading is held)
        arm_cmd = {_side_groups(side)[0]: arm_q}
        g_base = s.group('base')
        log, reason = [], 'distance reached'
        cleared, cmd, v = 0., 0., 0.           # checked-clear distance, commanded distance, commanded speed
        chunk = .10
        while True:
            if cmd >= cleared - 1e-6 and cleared < distance - 1e-6:
                # look ahead over the next 10 cm (front views + the rear camera when backing up); rendering takes no
                # simulated time, the base keeps moving
                _, clouds = self.look()
                scene = np.concatenate(list(clouds.values()) + ([self.rear_cloud()] if d[0] < 0 else []))
                robot = self.dock.robot_points()
                tcp_now = s.tool_pose(arm, side)
                # the drawer (front at the hand, body behind it) moves with the hand: not an obstacle; nor the hand
                rel = scene - tcp_now
                body = (np.abs(rel @ g['bar']) < .45) & (rel @ g['normal'] < .04) & (np.abs(rel[:, 2]) < .35)
                keep = scene[~body & (np.linalg.norm(rel, axis=1) > .15)]
                self.floor_now(keep)
                mem = self.memory_obstacles()
                disk = getattr(self, '_stale_disk', None)
                if disk is not None and len(mem):
                    # closing a door: its remembered open leaf (the swing disk) is stale; the leaf stood where the
                    # robot's tucked arm is now and blocked every push (t81 microwave meal21 s1: 0 cm pushed)
                    hb = self.to_base(np.r_[disk[0], 0.], self.odom())[:2]
                    mem = mem[np.linalg.norm(mem[:, :2] - hb, axis=1) > disk[1]]
                rm = mem - tcp_now
                # remembered drawer fronts/bodies anywhere along its travel are stale
                stale = (np.abs(rm @ g['bar']) < .45) & (rm @ g['normal'] < .04 + distance + .1) & (np.abs(rm[:, 2]) < .35)
                tree = self.dock.obstacles(np.r_[keep, mem[~stale & (np.linalg.norm(rm, axis=1) > .15)]], robot)
                far = np.linalg.norm(robot - tcp_now, axis=1) > .25
                ahead = min(chunk, distance - cleared)
                if not self.dock.swept_clear(robot[far], tree, d[0] * ahead, d[1] * ahead, 0.):
                    reason = 'blocked'
                    dist_, _ = tree.query(robot[far] + np.r_[d[:2] * ahead, 0.])
                    np.savez_compressed(s.out / f'slide_blocked_{len(log)}.npz', robot=robot[far], keep=keep, scene=scene,
                                        floor=np.array(sorted(self.dock.floor_seen)), d=d, ahead=ahead)
                    ev.setdefault('blocked_detail', []).append(dict(min_obstacle_m=round(float(dist_.min()), 3),
                                                                     at=np.round(robot[far][int(dist_.argmin())], 3).tolist()))
                    distance = cleared              # decelerate to a stop at what was checked
                else:
                    cleared += ahead
            remaining = distance - cmd
            if remaining <= 1e-4 and v <= 1e-3:
                break
            # trapezoid: accelerate to `speed`, brake to stop at the end of what is cleared/requested
            v = min(self.speed, v + self.accel * DT, math.sqrt(max(0., 2 * self.accel * max(0., min(remaining, cleared - cmd)))))
            cmd = min(cmd + v * DT, distance)
            s.tick(base=base0 + np.r_[dw * cmd, 0.], **arm_cmd)
            pos = np.asarray(g_base.joint_pos[:2]) - base0[:2]
            base_lag = float(cmd - pos @ dw)
            hand_lag = float((tcp0 - s.tool_pose(arm, side)) @ d)   # hand held back against the motion
            gap = s.finger_gap(side)
            if len(log) == 0 or cmd - log[-1]['cmd'] >= .02:
                log.append(dict(cmd=round(cmd, 3), hand_lag=round(hand_lag, 4), base_lag=round(base_lag, 4), gap=round(gap, 4)))
            if not pushing and gap <= HOLD_GAP_M:
                reason = 'hand let go'; break
            if hand_lag > self.stall or base_lag > self.stall:
                reason = 'resistance'
                log.append(dict(cmd=round(cmd, 3), hand_lag=round(hand_lag, 4), base_lag=round(base_lag, 4), gap=round(gap, 4)))
                # stop where the base is and give back the hand's lag, so the hand does not strain on the stop
                hold = base0 + np.r_[dw * max(0., pos @ dw - hand_lag), 0.]
                for _ in range(25):
                    s.tick(base=hold, **arm_cmd)
                break
        for _ in range(5):
            s.tick(**arm_cmd)
        travelled = float(np.linalg.norm(np.asarray(s.group('base').joint_pos[:2]) - base0[:2]))
        ev['slide'] = dict(direction=np.round(d, 3).tolist(), requested=round(distance, 3), stop=reason,
                           base_travel_m=round(travelled, 3), steps=log[-6:])
        return travelled, reason

    # ------------------------------------------------------------------ skills
    def open_drawer(self, description='the handle of the closed drawer', side='auto', distance=None, approach=True):
        s = self.s
        t0 = float(s.d.time); ev = dict(skill='open_drawer', description=description); self.events.append(ev)
        try:
            self.tracked = None
            if approach and not self.approach_handle(description, ev=ev):
                raise RuntimeError(f'approach to the handle failed: {ev["approach"][-1]}')
            side, arm, g, T = self.grasp_handle(description, side=side, near=self.tracked, ev=ev)
            travelled, why = self.slide(side, arm, g['normal'], distance or self.open_target, g, ev)
            self.release(side, arm, T)
            # measure: the handle again, near where it should be now (the base moved back by `travelled`)
            expect = g['centre'] + 0.   # base frame moved with the robot: the handle stays at the same base-frame point
            h, scene = self.find_handle(description.replace('closed', 'open'), near=expect, ev=ev)
            ev['handle_after'] = None if h is None else np.round(self.handle_geometry(h['surface'], h['info'])['centre'], 3).tolist()
            ev['opened_m'] = round(travelled, 3)
            ev['success'] = travelled >= .15
            ev['reason'] = None if ev['success'] else f'opened only {travelled:.3f} m ({why})'
            o, yaw = self.odom_ref()
            self.memory['drawer'] = dict(opened=travelled, normal=g['normal'].tolist(),
                                         handle_odom=(o + _rot2(yaw) @ g['centre'][:2]).tolist(), handle_z=float(g['centre'][2]))
        except RuntimeError as exc:
            ev.update(success=False, reason=str(exc))
        ev['seconds'] = round(float(s.d.time) - t0, 1)
        return ev

    def close_drawer(self, description='the handle of the open drawer', side='auto', distance=.70, key='drawer'):
        s = self.s
        t0 = float(s.d.time); ev = dict(skill='close_drawer', description=description); self.events.append(ev)
        try:
            near = None
            if key in self.memory and 'handle_odom' in self.memory[key]:
                o, yaw = self.odom_ref()
                m = self.memory[key]
                near = np.r_[_rot2(yaw).T @ (np.asarray(m['handle_odom']) - o), m['handle_z']]
                ev['remembered_handle'] = np.round(near, 3).tolist()
            side, arm, g, T = self.grasp_handle(description, side=side, near=near, ev=ev)
            travelled, why = self.slide(side, arm, -g['normal'], distance, g, ev, pushing=True)
            self.release(side, arm, T)
            ev['closed_m'] = round(travelled, 3)
            ev['success'] = why == 'resistance'
            ev['reason'] = None if ev['success'] else f'no closing stop felt after {travelled:.3f} m ({why})'
        except RuntimeError as exc:
            ev.update(success=False, reason=str(exc))
        ev['seconds'] = round(float(s.d.time) - t0, 1)
        return ev


# ---------------------------------------------------------------------- hinged doors (fridge, microwave, cabinets)


LinearBotFixture.PREFER_DIRECT = False     # drawers: tree-36 qualified handle search, unchanged
LinearBotFixture.DEPTH_FROM_FRONT = False
LinearBotFixture.RECOVER_EMPTY_GRASP = False  # drawers unchanged
LinearBotFixture.GAP_TRIM = False
LinearBotFixture.FACE_EVERY = 5
LinearBotFixture.FACE_FROM = 0
LinearBotFixture.PROBE_MIN_DEG = 0.   # drawers never probe a hinge; doors: _PreferDirect


class _PreferDirect:
    RECOVER_EMPTY_GRASP = True
    GAP_TRIM = False          # tree 66 trim (hand along its approach) did not change the finger gap: off
    # tree 67 per-step face refit never produced a hinge (insufficient coverage, then inconsistent fits) and the extra
    # look per step cost the passing meal21 s1 microwave its grip (58 deg instead of 81): back to every 5 steps
    FACE_EVERY = 5
    PROBE_MIN_DEG = 8.   # tree 74: pull until the door turned 8 deg before trusting the hinge
    FACE_FROM = 0
    PREFER_DIRECT = True
    # a bar's middle is never more than 3 cm behind its observed front: a misfit panel put the median depth far back
    # and the fingertips closed 19 cm short of the microwave bar (meal21 s0, tree 58)
    #   (tree 60 check: that grasp was not short -- 19 cm is the handle body origin, also in passing runs; the arm was
    #   left at the handle after a failed back-out, see _recover_empty. Kept: no effect on the measured bars.)
    DEPTH_FROM_FRONT = True


class LinearBotDoor(_PreferDirect, LinearBotFixture):
    """Hinged door open/close from onboard views only.

    The handle is grasped as for a drawer. A short straight pull (the base backs off with the arm held) swings the
    door a few degrees; the door face fitted behind the handle before and after gives the vertical hinge
    (control.sensor_hinged). The whole robot then orbits that hinge with the arm held rigid, so the hand follows the
    handle's arc; the hinge is refitted from the door face as the angle grows. Stops at resistance (hand or base
    lagging its command, robot encoders), at a blocked base sweep, or at the requested angle. Odometry is the base's
    own command (the holonomic servo's target), as for docking. No fixture joint, limit or pose is read."""

    arc_fit = False

    def __init__(self, skills, step_deg=3., target_deg=85., survey=True, **kw):
        super().__init__(skills, **kw)
        self.step_deg, self.target_deg, self.do_survey = step_deg, target_deg, survey

    def survey(self, ev, step_deg=45.):
        """Turn in place once around, looking with the front views: the floor a door swing will sweep the base over
        (sideways/behind, which no camera sees from the stand pose) enters the odometry floor memory. A full run has
        its exploration map for this."""
        turned = 0.
        for _ in range(int(round(360 / step_deg))):
            _, clouds = self.look()
            scene = np.concatenate(list(clouds.values()))
            robot = self.dock.robot_points()
            self.floor_now(scene)
            if not self.dock.swept_clear(robot, self.dock.obstacles(scene, robot), 0., 0., math.radians(step_deg)):
                break
            self.dock.move(0., 0., math.radians(step_deg)); turned += step_deg
        ev['survey_deg'] = turned

    def odom(self):
        from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET
        b = np.asarray(self.s.group('base').target, float)
        return b[:2].copy(), float(b[2] - LINEARBOT_FRONT_YAW_OFFSET), b

    def panel(self, near, previous_normal=None, keep_cloud=False):
        from cross_episode_sim.control.sensor_hinged import fit_panel
        _, clouds = self.look()
        pts = np.concatenate(list(clouds.values()))
        # the robot's own hand is masked from the cameras; the panel is fitted behind the handle
        if keep_cloud:
            self._last_cloud = pts
        return fit_panel(pts, near, previous_normal=previous_normal)

    def pts_odom(self, pts, ref):
        o, yaw, _ = ref
        return np.c_[pts[:, :2] @ _rot2(yaw).T + o, pts[:, 2]]

    def moved_faces(self, c0, ref0, near0, c1, ref1, near1, prev_normal, thr=.015):
        """Door faces from the points that MOVED between two looks (odometry frame): a static neighbour in the strip
        behind the handle (microwave keypad beside the door's handle edge) is dropped. Raises ValueError if too few."""
        from scipy.spatial import cKDTree
        from cross_episode_sim.control.sensor_hinged import fit_panel
        o0, o1 = self.pts_odom(c0, ref0), self.pts_odom(c1, ref1)
        m0 = cKDTree(o1).query(o0)[0] > thr
        m1 = cKDTree(o0).query(o1)[0] > thr
        b = fit_panel(c0[m0], near0, previous_normal=prev_normal)
        a = fit_panel(c1[m1], near1, previous_normal=b.normal)
        return b, a, int(m0.sum()), int(m1.sum())

    def to_odom(self, p, ref):
        o, yaw, _ = ref
        return np.r_[o + _rot2(yaw) @ np.asarray(p)[:2], np.asarray(p)[2:]]

    def to_base(self, q, ref):
        o, yaw, _ = ref
        return np.r_[_rot2(yaw).T @ (np.asarray(q)[:2] - o), np.asarray(q)[2:]]

    def probe_hinge(self, side, arm, g, ev):
        """Pull straight back a little, fit the face before/after: hinge (odometry frame)."""
        from cross_episode_sim.control.sensor_hinged import estimate_vertical_hinge, PanelObservation
        s = self.s
        ref0 = self.odom()
        tcp = s.tool_pose(arm, side)
        self.probe_track = [self.to_odom(tcp, ref0)[:2]]
        before = self.panel(tcp, previous_normal=g['normal'], keep_cloud=True)
        cloud0, tcp_0 = self._last_cloud, tcp.copy()
        obs = [(before, ref0)]
        pulled = 0.
        best = None
        pull_dir = np.asarray(g['normal'], float)
        for k in range(3):
            moved, why = self.slide(side, arm, pull_dir, .05, g, ev)
            pulled += moved
            ref = self.odom()
            self.probe_track.append(self.to_odom(s.tool_pose(arm, side), ref)[:2])
            try:
                after = self.panel(s.tool_pose(arm, side), previous_normal=before.normal, keep_cloud=True)
            except ValueError as exc:
                ev.setdefault('probe', []).append(dict(pulled=round(pulled, 3), fit=str(exc))); continue
            try:
                b_m, a_m, n0, n1 = self.moved_faces(cloud0, ref0, tcp_0, self._last_cloud, ref, s.tool_pose(arm, side), g['normal'])
                before, after = b_m, a_m
                ev.setdefault('probe_moved_pts', []).append([n0, n1])
                obs[0] = (before, ref0)
            except ValueError as exc:
                ev.setdefault('probe_moved_pts', []).append(str(exc)[:60])
            obs.append((after, ref))
            # both faces in the odometry frame
            def od(o_, r_):
                return PanelObservation(self.to_odom(o_.anchor, r_), np.r_[_rot2(r_[1]) @ o_.normal[:2], 0.], o_.inliers, o_.residual)
            try:
                est = estimate_vertical_hinge(od(before, ref0), od(after, ref), self.to_odom(s.tool_pose(arm, side), ref))
            except ValueError as exc:
                ev.setdefault('probe', []).append(dict(pulled=round(pulled, 3), stop=why, estimate=str(exc))); continue
            ev.setdefault('probe', []).append(dict(pulled=round(pulled, 3), stop=why, hinge=np.round(est['center_xy'], 3).tolist(),
                                                   radius=round(est['radius'], 3), angle_deg=round(math.degrees(est['observed_angle']), 1)))
            best = (est, [od(o_, r_) for o_, r_ in obs])
            # Radius error ~ face-normal noise / observed turn: 0.5 deg of noise at a 4 deg turn put the same microwave
            # at 0.53..0.74 m and the long ones let go mid-orbit (meal21). Keep pulling, along the door's current face
            # normal (its tangent at the handle), until it has turned PROBE_MIN_DEG (doors; 0 = first estimate).
            if abs(math.degrees(est['observed_angle'])) >= self.PROBE_MIN_DEG or why != 'distance reached' or k == 2:
                return best
            pull_dir = np.r_[after.normal[:2], 0.]
            if pull_dir[:2] @ np.asarray(g['normal'], float)[:2] < 0:
                pull_dir = -pull_dir
        if best is not None:
            return best
        raise RuntimeError(f'no hinge estimate after a {pulled:.2f} m pull ({ev.get("probe")})')

    @staticmethod
    def fit_circle(pts):
        """Algebraic circle fit (x, y): centre, radius."""
        P = np.asarray(pts, float)
        A = np.c_[2 * P, np.ones(len(P))]
        sol = np.linalg.lstsq(A, (P ** 2).sum(1), rcond=None)[0]
        c = sol[:2]
        return c, float(math.sqrt(max(sol[2] + c @ c, 0.)))

    def orbit(self, side, arm, hinge_xy, sign, angle, ev, faces=None, track=None):
        """Rotate the robot about the hinge (odometry frame) by up to `angle` rad (sign = opening direction), arm held."""
        from cross_episode_sim.control.sensor_hinged import refine_vertical_hinge, PanelObservation
        s = self.s
        arm_q = s.group(_side_groups(side)[0]).joint_pos.copy(); arm_cmd = {_side_groups(side)[0]: arm_q}
        g_base = s.group('base')
        tcp0 = s.tool_pose(arm, side)
        hinge = np.asarray(hinge_xy, float)
        # where the held handle actually is (encoders -> odometry) after each step: the door holds it on its true arc,
        # so a circle through these points is the hinge as the door itself shows it
        track = list(track or []) + [self.to_odom(tcp0, self.odom())[:2]]
        done, reason, log = 0., 'angle reached', []
        g_best = s.finger_gap(side)
        step = math.radians(self.step_deg)
        w = math.radians(12.)        # rad/s while holding the door
        while done < angle - 1e-4:
            dth = sign * min(step, angle - done)
            o, yaw, b = self.odom()
            new_o = hinge + _rot2(dth) @ (o - hinge)
            # check the sweep against the current views (the door leaf and the hand move with the robot)
            _, clouds = self.look()
            scene = np.concatenate(list(clouds.values()))
            robot = self.dock.robot_points()
            hb = self.to_base(np.r_[hinge, 0.], (o, yaw, b))[:2]
            tcp_now = s.tool_pose(arm, side)
            leaf = tcp_now[:2] - hb; L = float(np.linalg.norm(leaf)); u = leaf / max(L, 1e-6)
            rel = scene[:, :2] - hb
            along, across = rel @ u, rel @ np.array([-u[1], u[0]])
            door = (along > -.08) & (along < L + .12) & (np.abs(across) < .10)
            # the leaf ends at its observed bottom edge; a counter under a raised door (microwave) stays an obstacle
            # (m4 meal22: the lift link touched the counter when the strip took every height)
            leaf = door & (np.abs(across) < .02)
            z_bot = (float(np.percentile(scene[leaf, 2], 2)) - .01) if leaf.sum() > 50 else -1.
            door &= scene[:, 2] > z_bot
            keep = scene[~door & (np.linalg.norm(scene - tcp_now, axis=1) > .15)]
            self.floor_now(keep)
            mem = self.memory_obstacles()
            # the leaf's remembered earlier positions are stale: drop memory inside its swing disk (above its bottom)
            swing = (np.linalg.norm(mem[:, :2] - hb, axis=1) < L + .15) & (mem[:, 2] > z_bot)
            tree = self.dock.obstacles(np.r_[keep, mem[~swing & (np.linalg.norm(mem - tcp_now, axis=1) > .15)]], robot)
            far = np.linalg.norm(robot - tcp_now, axis=1) > .25
            dxy = _rot2(yaw).T @ (new_o - o)
            if not self.dock.swept_clear(robot[far], tree, dxy[0], dxy[1], dth):
                reason = 'blocked'
                from scipy.spatial.transform import Rotation  # noqa: F401
                R3 = np.eye(3); R3[:2, :2] = _rot2(dth)
                q = robot[far] @ R3.T + np.r_[dxy, 0.]
                dist_, idx = tree.query(q)
                k = int(dist_.argmin())
                low = robot[far][robot[far][:, 2] < .35]
                ev.setdefault('blocked_detail', []).append(dict(at_deg=round(math.degrees(done), 1), min_obstacle_m=round(float(dist_.min()), 3),
                                                                 robot_pt=np.round(q[k], 3).tolist(), obstacle=np.round(tree.data[idx[k]], 3).tolist()))
                np.savez_compressed(s.out / f'orbit_blocked_{len(ev["blocked_detail"])}.npz', robot=robot[far], keep=keep,
                                    floor=np.array(sorted(self.dock.floor_seen)), dxy=dxy, dth=dth)
                break
            start = b.copy(); goal = np.r_[new_o, b[2] + dth]
            n = max(3, round(abs(dth) / w / DT))
            lag = 0.
            for uu in np.linspace(0, 1, n)[1:]:
                sm = uu * uu * (3 - 2 * uu)
                p_ = hinge + _rot2(dth * sm) @ (o - hinge)
                s.tick(base=np.r_[p_, start[2] + dth * sm], **arm_cmd)
            for _ in range(5):
                s.tick(**arm_cmd)
            # follow the door: the held hand pushed off its rigid pose (hinge estimate error) moves the base by that
            # offset, so the arm relaxes and the base path bends to the door's true arc
            e = s.tool_pose(arm, side) - tcp0
            pre_lag = float(np.linalg.norm(e))          # before any correction: the resistance measure
            if .006 < np.linalg.norm(e[:2]) and pre_lag <= 2 * self.stall:
                o2, yaw2, b2 = self.odom()
                e2 = e[:2] * min(1., .012 / np.linalg.norm(e[:2]))
                shift = _rot2(yaw2) @ e2
                goal[:2] += shift
                for uu in np.linspace(0, 1, 12)[1:]:
                    s.tick(base=np.r_[b2[:2] + shift * uu, b2[2]], **arm_cmd)
                for _ in range(5):
                    s.tick(**arm_cmd)
                log_shift = np.round(e2, 4).tolist()
            else:
                log_shift = None
            hand_lag = pre_lag
            base_lag = float(np.linalg.norm(np.asarray(g_base.joint_pos[:2]) - goal[:2]))
            gap = s.finger_gap(side)
            done += abs(dth)
            log.append(dict(deg=round(math.degrees(done), 1), hand_lag=round(hand_lag, 4), base_lag=round(base_lag, 4), gap=round(gap, 4),
                            follow=log_shift))
            if self.GAP_TRIM and HOLD_GAP_M < gap < g_best - .004:
                # the bar is sliding out toward the fingertips: a hinge estimate off along the leaf turns the hand past
                # the bar's own arc (meal21 s0 microwave, radius 4 cm long: gap 3.6 -> 0.4 cm over 18-33 deg, let go).
                # Move the base so the hand goes deeper onto the bar along its approach axis, arm held.
                ax = self.tool_matrix(arm, side)[:3, 2][:2]; ax = ax / max(float(np.linalg.norm(ax)), 1e-6)
                trim = min(.015, 2. * (g_best - gap))
                o2, yaw2, b2 = self.odom(); shift = _rot2(yaw2) @ (ax * trim)
                for uu in np.linspace(0, 1, 12)[1:]:
                    s.tick(base=np.r_[b2[:2] + shift * uu, b2[2]], **arm_cmd)
                for _ in range(5):
                    s.tick(**arm_cmd)
                gap = s.finger_gap(side); g_best = gap
                log[-1].update(trim=round(trim, 4), gap_after_trim=round(gap, 4))
            g_best = max(g_best, gap)
            if gap <= HOLD_GAP_M:
                reason = 'hand let go'; break
            if hand_lag > 2 * self.stall or base_lag > 2 * self.stall:
                reason = 'resistance'
                for _ in range(15):
                    s.tick(base=start, **arm_cmd)
                done -= abs(dth)
                break
            track.append(self.to_odom(s.tool_pose(arm, side), self.odom())[:2])
            if self.arc_fit and len(track) >= 3:
                v0, v1 = track[0] - hinge, track[-1] - hinge
                span = abs(math.atan2(v0[0] * v1[1] - v0[1] * v1[0], v0 @ v1))
                if span > math.radians(8):
                    c_, r_ = self.fit_circle(track)
                    if .2 < r_ < 1.3 and np.linalg.norm(c_ - hinge) < .12:
                        hinge = c_; log[-1]['arc_fit'] = dict(hinge=np.round(c_, 3).tolist(), radius=round(r_, 3))
            # refit the hinge from the face every ~15 deg (more coverage, face offset)
            if faces is not None and len(log) % self.FACE_EVERY == 0 and len(log) >= self.FACE_FROM and 'arc_fit' not in log[-1]:
                try:
                    ref = self.odom()
                    # steered by the last face (base frame): near the held hand the fit can lock onto a surface 90 deg off
                    prev = np.r_[_rot2(ref[1]).T @ np.asarray(faces[-1].normal[:2], float), 0.] if (faces and self.FACE_EVERY == 1) else None
                    f = self.panel(s.tool_pose(arm, side), previous_normal=prev)
                    faces.append(PanelObservation(self.to_odom(f.anchor, ref), np.r_[_rot2(ref[1]) @ f.normal[:2], 0.], f.inliers, f.residual))
                    est = refine_vertical_hinge(faces, self.to_odom(s.tool_pose(arm, side), ref))
                    if np.linalg.norm(np.asarray(est['center_xy']) - hinge) < .08:
                        hinge = np.asarray(est['center_xy']); log[-1]['refit'] = np.round(hinge, 3).tolist()
                        log[-1]['refit_radius'] = round(est['radius'], 3)
                    else:
                        log[-1]['refit_rejected'] = dict(hinge=np.round(est['center_xy'], 3).tolist(), radius=round(est['radius'], 3))
                except ValueError as exc:
                    log[-1]['refit'] = str(exc)[:50]
        ev.setdefault('orbit', []).append(dict(sign=sign, requested_deg=round(math.degrees(angle), 1), stop=reason,
                                              turned_deg=round(math.degrees(done), 1), steps=log, hinge=np.round(hinge, 3).tolist()))
        return done, reason, hinge

    def open_door(self, description='the handle of the closed door', side='auto', key='door', approach=True):
        s = self.s
        t0 = float(s.d.time); ev = dict(skill='open_door', description=description); self.events.append(ev)
        try:
            self.tracked = None
            if self.do_survey:
                self.survey(ev)
            if approach and not self.approach_handle(description, ev=ev):
                raise RuntimeError(f'approach to the handle failed: {ev["approach"][-1]}')
            side, arm, g, T = self.grasp_handle(description, side=side, near=self.tracked, ev=ev)
            grasp_od = self.to_odom(s.tool_pose(arm, side), self.odom())
            est, faces = self.probe_hinge(side, arm, g, ev)
            # the closed door face (odometry) and the held hand's offset off it: the close's end check
            shut_face = dict(anchor=np.asarray(faces[0].anchor[:2], float).tolist(), normal=_unit(np.r_[faces[0].normal[:2], 0.])[:2].tolist())
            shut_face['hand_off'] = float((grasp_od[:2] - shut_face['anchor']) @ np.asarray(shut_face['normal']))
            ref = self.odom()
            hinge = np.asarray(est['center_xy'])
            handle = self.to_odom(s.tool_pose(arm, side), ref)[:2]
            # open = the handle moves out of the face (along its outward normal)
            r_ = handle - hinge; tang = np.array([-r_[1], r_[0]])
            n_od = _rot2(ref[1]) @ g['normal'][:2]
            sign = 1. if tang @ n_od > 0 else -1.
            already = abs(est['observed_angle'])
            done, why, hinge = self.orbit(side, arm, hinge, sign, math.radians(self.target_deg) - already, ev, faces=faces,
                                          track=self.probe_track[:-1])
            ref_r = self.odom(); held = s.tool_pose(arm, side)
            handle_odom = self.to_odom(held, ref_r)
            self.release(side, arm, T)
            total = math.degrees(already + done)
            ev['opened_deg_estimate'] = round(total, 1)
            self.memory[key] = dict(hinge=hinge.tolist(), sign=sign, opened_deg=total, handle_odom=handle_odom.tolist(),
                                    shut_face=shut_face)
            # sensed check: the door must be where the hand let it go (m2 microwave: the estimate said 85 deg while
            # the door stayed at 27); the handle bar seen in depth at the release point
            chk = {}
            h_now, _ = self.find_handle(description, near=self.to_base(handle_odom, self.odom()), ev=chk)
            ev['released_handle_seen'] = h_now is not None
            ev['success'] = total >= 60. and h_now is not None
            ev['reason'] = (None if ev['success'] else f'opened only ~{total:.0f} deg ({why})' if total < 60.
                            else 'door not where the hand released it (handle not seen there)')
        except RuntimeError as exc:
            ev.update(success=False, reason=str(exc))
        ev['seconds'] = round(float(s.d.time) - t0, 1)
        return ev

    def close_door(self, description='the handle of the open door', side='auto', key='door'):
        """Grasp the open door's handle and orbit back about the hinge this robot measured while opening it."""
        s = self.s
        t0 = float(s.d.time); ev = dict(skill='close_door', description=description); self.events.append(ev)
        try:
            mem = self.memory.get(key)
            if mem is None:
                raise RuntimeError('no remembered hinge for this door (open it first)')
            ref = self.odom()
            hinge_b = self.to_base(np.r_[mem['hinge'], 0.], ref)
            near = self.to_base(np.asarray(mem['handle_odom']), ref) if 'handle_odom' in mem else None
            if 'handle_odom' in mem:
                self._stale_disk = (np.asarray(mem['hinge'], float)[:2],
                                    float(np.linalg.norm(np.asarray(mem['handle_odom'])[:2] - np.asarray(mem['hinge'])[:2])) + .15)
            ev['remembered_handle'] = None if near is None else np.round(near, 3).tolist()
            side, arm, g, T = self.grasp_handle(description, side=side, near=near, ev=ev, hold_at=near)
            done, why, _ = self.orbit(side, arm, np.asarray(mem['hinge']), -mem['sign'], math.radians(mem['opened_deg'] + 10.), ev)
            # the orbit ends a few degrees short when the hinge estimate is off (fridge: 2-4 deg, 2-4.5 cm at the
            # handle). Odometry drifts several cm over an open+close, so the remembered closed face is no reference:
            # push the held handle straight into the door's CURRENTLY observed face until the frame stops it
            shut = None; n_now = None
            try:
                prior = self.face_prior(mem)
                tcp_p = s.tool_pose(arm, side)
                if prior is not None:
                    _, clouds = self.look()
                    _, n_now = self.face_plane(np.concatenate(list(clouds.values())), tcp_p, prior)
                else:
                    face = self.panel(tcp_p)
                    n_now = _unit(np.r_[face.normal[:2], 0.])
                ev['final_push_normal'] = np.round(n_now, 3).tolist()
                pushed, pwhy = self.slide(side, arm, -n_now, .06, g, ev, pushing=True)
                # only a push that ran its whole distance unopposed shows the door is not shut; a push the base's
                # collision check stopped (robot close to a counter: microwave meal22/24) says nothing
                shut = True if pwhy == 'resistance' else False if pwhy == 'distance reached' else None
                ev['final_push'] = dict(pushed=round(pushed, 4), stop=pwhy)
            except ValueError as exc:
                ev['final_push'] = dict(fit=str(exc)[:60])
            # back straight off the observed closed face: along the grasp's own approach (set while the door was
            # open, ~9 deg off after the swing) the open fingers dragged the bar, reopening the door 3-4 deg
            # the shut face, seen while the hand still holds it (odometry frame: the base may back out on release)
            shut_ref = None
            try:
                tcp_s = s.tool_pose(arm, side); ref_s = self.odom()
                pr = n_now if n_now is not None else self.face_prior(mem, ref_s)
                if pr is None:
                    raise ValueError('no face direction')
                _, clouds = self.look()
                a_s, n_s = self.face_plane(np.concatenate(list(clouds.values())), tcp_s, pr)
                shut_ref = (self.to_odom(a_s, ref_s), _rot2(ref_s[1]) @ n_s[:2], self.to_odom(tcp_s, ref_s))
                ev['shut_gap_m'] = round(float((tcp_s - a_s) @ n_s), 4)
            except ValueError as exc:
                ev['shut_face'] = str(exc)[:60]
            self.release(side, arm, T, out_dir=n_now)
            # releasing can drag a just-shut door open again (fingertips caught on the bar: meal22 fridge 2-5 deg on
            # trees 49-56, microwave 1 deg). Look again; if the face came out, push it shut with the open hand on the
            # flat face beside the handle (nothing there to catch), then look once more.
            left_open = None
            if shut_ref is not None:
                ev["after_release"] = self.door_moved(shut_ref)
                left_open = ev['after_release'].get('out_m')
                if left_open is not None and left_open > self.SHUT_TOL:
                    try:
                        self.push_shut(side, shut_ref, mem, ev)
                    except (RuntimeError, ValueError) as exc:
                        ev['push_shut'] = dict(failed=str(exc)[-80:])
                    ev['after_push'] = self.door_moved(shut_ref)
                    left_open = ev['after_push'].get('out_m', left_open)
            ev['closed_deg'] = round(math.degrees(done), 1)
            ev['hinge_base'] = np.round(hinge_b, 3).tolist()
            # shut = the door stopped following the hand: resistance, or the swing ran out with the held hand
            # lagging >= one stall distance behind its command (meal21 f10: shut at 71 deg turned, lag 2.75 cm)
            lags = [st['hand_lag'] for o in ev.get('orbit', [])[-1:] for st in o['steps'][-2:]]
            stopped = why == 'resistance' or (why == 'angle reached' and lags and min(lags) >= self.stall)
            ajar = left_open is not None and left_open > self.SHUT_TOL
            ev['success'] = bool(stopped) and math.degrees(done) > mem['opened_deg'] - 15 and shut is not False and not ajar
            if not ev['success'] and 'after_push' in ev and left_open is not None and left_open <= self.SHUT_TOL:
                # the swing stopped short (blocked) but the fist pushed the face back to its shut place, as observed
                # (t81 fridge meal24: blocked at 69 deg, 7.3 cm out after release, -0.2 cm after the fist)
                ev['success'] = True; ev['shut_by'] = 'fist push (observed face)'
            ev['reason'] = (None if ev['success'] else f'final push met no frame ({ev["final_push"].get("stop")})' if shut is False
                            else f'door face {100 * left_open:.1f} cm out of its shut place after release' if ajar
                            else f'turned {math.degrees(done):.0f} of ~{mem["opened_deg"]:.0f} deg ({why})')
        except RuntimeError as exc:
            ev.update(success=False, reason=str(exc))
        self._stale_disk = None
        ev['seconds'] = round(float(s.d.time) - t0, 1)
        return ev
