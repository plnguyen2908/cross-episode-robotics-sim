"""LinearBot one-arm place from onboard views only (2026-12-23).

Puts the object held by a previous `LinearBotSensorSkills.pick` down on the support top in front of the docked base.

Inputs: the head (lift) camera and the holding wrist's depth (robot pixels masked by the robot's own model), the
held object's geometry as the pick itself perceived it (its surface points in the hand frame, standing on the support
it was taken from), and the robot's encoders. Free space on the top is where the depth shows the top and nothing on it.
No simulator object pose, contact or scene truth is read.

Sequence: look -> find the support plane in reach and its free cells -> release poses (object upright, bottom 1 cm above
the top, hand yaw sampled about vertical) -> cuRobo goal set: approach 10 cm above, descend, retreat 10 cm up after
release -> open -> verify (the hand is empty and the object stands where it was released) -> tuck the arm.
"""
import math

import numpy as np
from scipy.spatial import cKDTree

from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET
from cross_episode_sim.linearbot.sensor_skills import CUP_LABELS, DT, GOALSET, GRIP_OPEN, HOLD_GAP_M, _side_groups


RECENTRE_MAX_TILT_DEG = 10.


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4); T[:2, :2] = [[c, -s], [s, c]]
    return T


SET_DOWN_MAX_M = .04     # most the lift lowers a held object past the planned release pose looking for contact
RIM_RELEASE_MAX_R = .08    # cup-sized rims (observed at the pick) are released in two steps (see place)
SHAKE_OFF_RAISE_M = .03    # m: a cup that stays on the open hand is dropped from here (from 5-9 cm it bounced off the table)
SHAKE_OFF_RAD = (.14, .26)   # rad: swing of each wrist joint, first and second try
RIM_RELEASE_TRAVEL_M = .012
UNHOOK_MAX_R = .06       # only cup-sized vessels need the hand slid over their centre before it lifts out
PLACE_FORWARD_COST = 2.   # weight of the forward (x) distance from the preferred spot when ranking free cells
HELD_CYLINDER_PAD_M = .02   # around the held object's modelled footprint/top: its own unmodelled surface
OPEN_GAP_MIN_M = .08     # pad gap that counts as open after a release (fully open 0.098)
PLACE_PRESS_M = .015     # extra descent after the planned release pose (see place)

class LinearBotPlace:
    CELL = .02

    def __init__(self, skills, clearance=.02, edge_margin=.02, drop=.01):
        self.views = []        # (points, base target) of this place's earlier looks
        self.s, self.clearance, self.edge_margin, self.drop = skills, clearance, edge_margin, drop

    # ------------------------------------------------------------------ held object (from the pick's perception)
    def held_local(self):
        h = self.s._held
        T = h['grasp_tcp']; surf = h['surface']
        # the hidden bottom: the surface's outline projected down to the support it stood on
        bottom = np.c_[surf[:, :2], np.full(len(surf), h['support'])]
        pts = np.r_[surf, bottom[::3]]
        return (pts - T[:3, 3]) @ T[:3, :3]          # hand (TCP) frame

    # ------------------------------------------------------------------ perception
    def look(self, side):
        packet = self.s.sensors.capture()
        wrist = 'wrist' if side == 'right' else 'wrist_left'
        clouds = [self.s.cloud(packet.cameras[k]) for k in (self.s.HEAD, wrist)]
        return np.concatenate([c for c in clouds if len(c)])

    def remembered(self, scene, zs, held_now):
        """The top and what stands on it where this look cannot see, from the docking's own looks and this place's earlier ones,
        moved by the base's commanded motion. The held bowl and the arm hide the top right in front of the robot: every cell
        tried then lay 0.79 m+ ahead, none reachable (soup-station t13, 2026-12-24)."""
        views = [v for v in (getattr(self.s, '_docking_view', None), *self.views) if v is not None]
        now = np.asarray(self.s.group('base').target, float); low = float(held_now[:, 2].min()) - .03; out = []
        for pts, base in views:
            f = lambda q: np.array([[math.cos(q), -math.sin(q)], [math.sin(q), math.cos(q)]])   # noqa: E731
            xy = pts[:, :2] @ f(base[2] - now[2]).T + f(-(now[2] - LINEARBOT_FRONT_YAW_OFFSET)) @ (base[:2] - now[:2])
            z = pts[:, 2]; keep = (np.abs(z - zs) < .015) | ((z > zs + .035) & (z < low))   # below the carried object only
            # from 0.35 m ahead: nearer is the robot itself. Its mast, seen at table height in an earlier look, was remembered
            # as table and every arm plan then started inside it (dinner3r178_1 t13).
            keep &= (xy[:, 0] > .35) & (xy[:, 0] < 1.4) & (np.abs(xy[:, 1]) < 1.)
            out.append(np.c_[xy, z][keep])
        old = np.concatenate(out) if out else np.zeros((0, 3))
        if not len(old):
            return old
        old = (np.unique(np.floor(old / .01).astype(np.int32), axis=0) + .5) * .01
        d, _ = cKDTree(scene).query(old, distance_upper_bound=.03)
        return old[~np.isfinite(d)]

    def support_plane(self, scene, held_now, reach=((.25, .85), (-.55, .55)), z_range=(.3, 1.4), expected=None):
        """Height of the largest horizontal surface in reach, excluding the held object, and its points."""
        (x0, x1), (y0, y1) = reach
        pts = scene[(scene[:, 0] > x0) & (scene[:, 0] < x1) & (scene[:, 1] > y0) & (scene[:, 1] < y1)
                    & (scene[:, 2] > z_range[0]) & (scene[:, 2] < z_range[1])]
        if len(held_now) and len(pts):
            d, _ = cKDTree(held_now).query(pts, distance_upper_bound=.03); pts = pts[~np.isfinite(d)]
        if len(pts) < 100:
            raise RuntimeError('no support surface in reach')
        # horizontal planes: 1 cm levels weighted by the area they cover (distinct 2 cm cells), not raw counts
        lev = np.round(pts[:, 2] / .01).astype(int)
        cells = np.floor(pts[:, :2] / self.CELL).astype(int)
        area = {}
        for L in np.unique(lev):
            k = np.abs(lev - L) <= 1
            area[L] = len(np.unique(cells[k], axis=0))
        if expected is not None:
            # the docked receptacle's top (its observed height from exploration): a dining chair's seat under the
            # hand covered more area in reach than the table edge beyond it (set-table t9, chain on tree 137)
            near = {L_: a_ for L_, a_ in area.items() if abs(L_ * .01 - expected) <= .08 and a_ >= 30}
            area = near or area
        L = max(area, key=area.get)
        zs = float(np.median(pts[np.abs(lev - L) <= 1, 2]))
        return zs, pts

    def free_cells(self, scene, zs, held_now, footprint_r):
        """Cell centres on the top where an object of radius `footprint_r` fits: top seen there, nothing standing on
        it within the radius + clearance, at least the radius + edge margin in from the top's edge."""
        from scipy.ndimage import binary_erosion, binary_dilation, binary_fill_holes
        pts = scene
        if len(held_now):
            d, _ = cKDTree(held_now).query(pts, distance_upper_bound=.03); pts = pts[~np.isfinite(d)]
        top = pts[np.abs(pts[:, 2] - zs) < .015]
        above = pts[(pts[:, 2] > zs + .02) & (pts[:, 2] < zs + .6)]
        lo = top[:, :2].min(0) - .3
        def raster(xy, shape):
            g = np.zeros(shape, bool); ij = np.floor((xy - lo) / self.CELL).astype(int)
            ok = ((ij >= 0) & (ij < shape)).all(1); g[tuple(ij[ok].T)] = True
            return g
        shape = tuple(np.ceil((top[:, :2].max(0) + .3 - lo) / self.CELL).astype(int) + 1)
        T = binary_dilation(raster(top[:, :2], shape), iterations=1)          # fill depth-stride gaps
        A = raster(above[:, :2], shape)
        # top hidden from the cameras by the held object itself (where it was just taken from) or by an object on it:
        # enclosed by seen top, it is top; whatever stands there is still blocked by A
        T = binary_fill_holes(T)
        r_in = int(math.ceil((footprint_r + self.edge_margin) / self.CELL))
        r_ob = int(math.ceil((footprint_r + self.clearance) / self.CELL))
        disk = lambda r: np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r        # noqa: E731
        inner = binary_erosion(T, structure=disk(r_in), border_value=0)
        blocked = binary_dilation(A, structure=disk(r_ob))
        ij = np.argwhere(inner & ~blocked)
        return lo + (ij + .5) * self.CELL

    # ------------------------------------------------------------------ skill
    def side_step(self, cells, pref, reach_r=.25):
        """Base-frame sideways step (+-0.2/0.4/0.6 m) that puts the most free top cells within reach_r of the holding arm's
        preferred spot (cells from this place's own look); None when no step improves on standing still."""
        from cross_episode_sim.linearbot.sensor_docking import LinearBotApproach
        count = lambda dy: int((np.linalg.norm(cells - (pref + np.r_[0., dy]), axis=1) < reach_r).sum())
        here = count(0.)
        # t9 left hand, tree 131: the only free top in reach of the hand's spot was 0.6 m to the right
        best = max((.2, -.2, .4, -.4, .6, -.6), key=lambda dy: (count(dy), -abs(dy)))
        if count(best) <= max(here, 3):
            return None
        out = LinearBotApproach(self.s).side_step(best)
        out.update(free_cells_here=here, free_cells_there=count(best), wanted_m=best)
        return out

    def place(self, side=None, prefer=None, lift_height=.10, attempts=2, _ev=None, expected_top_z=None):
        s = self.s
        if _ev is None:
            t0 = float(s.d.time); ev = dict(skill='place', start_s=t0, attempts=[])
            s.events.append(ev)
        else:
            ev = _ev; t0 = ev['start_s']      # the same call, again after a side step
        lift0 = float(s.group('lift').joint_pos[0])
        if getattr(s, '_held', None) is None:
            ev.update(success=False, reason='nothing held (no successful pick to place)'); return ev
        side = side or s._held['side']; ev['side'] = side
        local = self.held_local()
        from curobo._src.geom.types import SceneCfg
        sgn = -1. if side == 'right' else 1.
        arm = None
        for attempt in range(attempts):
            arm = s.planner(side, 8)
            tcp_now = s.tool_pose(arm, side)
            # held object now: its local geometry at the hand's current position, assuming the grasp orientation is
            # unchanged since the pick (the lift moved the hand straight up)
            R0 = s._held['grasp_tcp'][:3, :3]
            if attempt == 0:
                # the object can slip in the hand on the way (st24 cup: 1.2 cm along the closing axis, 1 cm down):
                # re-measure its top ring in the hand from the holding wrist's depth and move the held model with it
                local, slip = self.reseat(side, tcp_now, R0, local)
                ev['held_slip'] = slip
            held_now = local @ R0.T + tcp_now
            scene = self.look(side)
            try:
                zs, _ = self.support_plane(scene, held_now, expected=expected_top_z)
            except RuntimeError as exc:
                ev.update(success=False, reason=str(exc)); break
            seen_now = scene; old = self.remembered(scene, zs, held_now)
            # without the object in the hand: after the lift went up 8 cm it was remembered at its old height, under the hand
            self.views.append((self.obstacle_points(seen_now, held_now), np.asarray(s.group('base').target, float).copy()))
            scene = np.r_[scene, old]
            r_xy = float(np.percentile(np.linalg.norm(local[:, :2] - np.median(local[:, :2], 0), axis=1), 95))
            cells = self.free_cells(scene, zs, held_now, r_xy)
            np.savez_compressed(s.out / f'place_world_{attempt}.npz', scene=scene, held_now=held_now, zs=zs, r_xy=r_xy, local=local,
                                tcp=tcp_now, R0=R0, cells=cells)
            look = dict(support_z=round(zs, 3), footprint_r=round(r_xy, 3), free_cells=len(cells), remembered_pts=len(old))
            ev.setdefault('looks', []).append(look)
            if not len(cells):
                ev.update(success=False, reason='no free spot on the support in reach'); break
            # prefer spots in front of the holding arm at a comfortable reach, then nearer
            pref = np.array(prefer if prefer is not None else (.50, sgn * .18))
            # reaching further forward costs the arm more than reaching sideways: with a bowl on the near part of the
            # table every one of the 24 nearest cells lay 0.85 m+ ahead and none was reachable (set-table t9, left
            # hand, tree 129), while free cells 0.5 m ahead and 0.3 m across were left untried
            cells = cells[np.argsort(np.linalg.norm((cells - pref) * np.r_[PLACE_FORWARD_COST, 1.], axis=1))]
            # Release TCP poses: the grasp orientation turned about vertical (object stays upright), positioned so the
            # object's footprint centre is at the cell and its lowest point `drop` above the top.
            centre_local = np.median(local, 0)
            goals, meta = [], []
            for c in cells[:24]:
                for yaw in (0., math.radians(30), -math.radians(30), math.radians(60), -math.radians(60), math.pi):
                    R = _rz(yaw)[:3, :3] @ R0
                    obj = local @ R.T
                    off = np.r_[c - (centre_local @ R.T)[:2], zs + self.drop - obj[:, 2].min()]
                    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = off
                    goals.append(T); meta.append((c, yaw))
            # The fingers must be able to open there: beside the first bowl they opened only to 85 mm, still around the second
            # bowl's rim, and lifted it off again (soup-station t13).
            near = self.obstacle_points(scene, held_now); near = near[near[:, 2] > zs + .012]
            room = [self.fingers_can_open(T, near) for T in goals]
            look['goals_with_finger_room'] = int(sum(room))
            if any(room):
                goals, meta = [g for g, k in zip(goals, room) if k], [m_ for m_, k in zip(meta, room) if k]
            obstacles = s.boxes(self.obstacle_points(scene, held_now), .02, 'observed')
            arm = s.planner(side, len(obstacles) + 8)
            s._approach_world = s._grasp_world = obstacles
            s_ = side[0].upper()
            hand_links = [f'gripper_{s_}', f'tip_left_{s_}', f'tip_right_{s_}']
            arm.planner.update_world(SceneCfg(cuboid=obstacles))
            res, index, why = None, None, []
            for k in range(0, len(goals), GOALSET):
                batch = goals[k:k + GOALSET]
                padded = [batch[i % len(batch)] for i in range(GOALSET)]
                res, index = s.plan_grasp(arm, side, padded, hand_links, lift_height)
                if res is not None:
                    index = k + index % len(batch); break
                why.append(index if not isinstance(index, tuple) else index[0])
            if res is None:
                ev['attempts'].append(dict(result='no reachable release pose', planner=why[:6],
                                           lift=round(float(s.group('lift').joint_pos[0]), 3)))
                # another lift height, as the pick's lift search (the held object rides with the hand)
                lo_, hi_ = s.lift_limits(scene, zs)
                lifts = [h for h in (float(s.group('lift').joint_pos[0]) + dz for dz in (.08, -.08, .16)) if lo_ <= h <= hi_]
                if attempt + 1 < attempts and lifts:
                    s.move_lift(lifts[attempt % len(lifts)]); continue
                if not ev.get('side_step') and (step := self.side_step(cells, pref)) is not None:
                    # Docked at the table's end (the top covered y -0.71..0.15, bowl in front of the holding hand, set-table
                    # t9, left hand, tree 129): step along the edge toward the most free top in front of the holding
                    # arm and try again from the new place.
                    ev['side_step'] = step
                    if step.get('stepped_m'):
                        s.move_lift(lift0)
                        return self.place(side=side, prefer=prefer, lift_height=lift_height, attempts=attempts, _ev=ev,
                                          expected_top_z=expected_top_z)
                ev.update(success=False, reason='no reachable release pose'); break
            c, yaw = meta[index]
            log = dict(spot=np.round(c, 3).tolist(), yaw_deg=round(math.degrees(yaw), 1),
                       release_tcp=np.round(goals[index][:3, 3], 3).tolist(), planning_failures=why[:6])
            ev['attempts'].append(log)
            approach, descent, retreat = res
            s.phase = 'place_approach'; s.run_path(side, approach, DT)   # keep the hand's holding command (pick's)
            s.phase = 'place_descent'; s.run_path(side, descent, DT)   # keep the hand's holding command (pick's)
            # Set it down with the lift until it lands: lower 2 mm at a time and stop when the hand (arm encoders) falls
            # behind the lift by 3 mm, i.e. the object stands on the top and the soft arm gives; then raise the lift by
            # that lag so nothing presses on it before opening. A blind 1.5 cm arm press (tree 119) wedged a deeper
            # rim pinch's inner pad in the cup wall (30-65 N) and the hand could not open (set-table t9, trees 125-126).
            log['set_down'] = self.lower_until_contact(side, arm)
            tcp_release = s.tool_pose(arm, side)
            log['reached_tcp'] = np.round(tcp_release, 3).tolist()
            stood = local @ goals[index][:3, :3].T + tcp_release     # where the object stands once released
            self._tcp_release = tcp_release
            if s.diagnostic is not None:
                log['private_before_release'] = s.diagnostic('place', side)
            # Open fully and lift 6 cm, then check with the head camera that the object's base stayed on the top. A
            # small cup can end up with both pads inside it (it slid up into the hand on the way, st24): opening then
            # grips it from the inside and it rides up with the hand. Then: put it back down, close (pads leave the
            # walls), lift again.
            # A cup held by a rim pinch is let go by opening only a little (each pad 12 mm off the wall), lifting the
            # pads out, then opening fully. Opened fully at once, the inner pad travels along a chord of the cup when
            # the cup is not centred on the jaw line and ends pressing the far inside wall (220 N): the cup rose with
            # the open hand (set-table t9, right hand, trees 125-128).
            gq = float(s.group(_side_groups(side)[1]).joint_pos[0])
            small_rim = s._held.get('source') == 'rim' and s._held.get('rim_r', 1.) <= RIM_RELEASE_MAX_R
            release = max(GRIP_OPEN, gq - RIM_RELEASE_TRAVEL_M) if small_rim else GRIP_OPEN
            log['release_grip'] = round(release, 4)
            gap0 = s.finger_gap(side)
            gap = s.set_gripper(side, release)
            if (gap < OPEN_GAP_MIN_M) if release == GRIP_OPEN else (gap < gap0 + RIM_RELEASE_TRAVEL_M):
                # The pads wedged on the cup wall during the press and did not open (right hand, deeper rim pinch: still
                # 15 mm after the open command, set-table t9, tree 125). Back the press off with the hand commanded
                # open, then open again; the unhook below must not act on a hand that is not open.
                log['open_stuck_gap_m'] = round(gap, 4)
                here = s.tool_pose(arm, side)
                self.move_tcp(side, arm, here + np.r_[0., 0., .01], goals[index][:3, :3], hand_links, grip=release)
                gap = s.set_gripper(side, release)
            log['gap_opened_m'] = round(gap, 4)
            tilted = goals[index][2, 2] > -math.cos(math.radians(RECENTRE_MAX_TILT_DEG))
            if release != GRIP_OPEN and tilted:
                # `recentre` takes the rim as the model's top along the hand's own axis and slides along the pads' width: both hold
                # only for a hand pointing straight down. Tilted, it slid 3-4.5 cm off and pressed the outer pad into the cup
                # (1 -> 12 N), which then rode up with the hand (soup-station t9).
                log['recentre'] = dict(shift_m=0., reason='tilted hand')
            elif release != GRIP_OPEN:
                # The cup slid 2 cm along the pads during the carry (the place's own wrist re-measure, held_slip): the
                # inner pad then sat on a chord against the curved inside wall (180 N, set-table t9, right hand, tree
                # 129) and the cup rose with the opened hand. Slide the slightly opened hand back so the pads straddle
                # the rim on the vessel's diameter again.
                log['recentre'] = self.recentre(side, arm, local, goals[index], hand_links, release)
            # A pad that ended up inside a vessel (small cup: rim radius < pad offset) presses its inside wall and the
            # vessel hangs on it when the hand rises (st24). Slide the open hand along the closing axis until that pad
            # is over the vessel's centre (vessel geometry from the pick's own view, hand frame).
            log['unhook'] = (self.unhook(side, arm, local, goals[index], hand_links) if gap >= OPEN_GAP_MIN_M and release == GRIP_OPEN
                             else dict(shift_m=0., reason='hand not open' if release == GRIP_OPEN else 'rim release: pads only off the wall'))
            if s.diagnostic is not None:
                log['private_after_open'] = s.diagnostic('closed', side)
            # Back out along the hand's own approach axis (how the pads went in), not straight up: a pad inside a cup
            # from a 35 deg approach wedged on the wall and the cup hung on it when the hand rose vertically (st24/st28).
            # The full distance can be out of the arm's reach (hand tilted 37 deg, spot 0.52 m ahead): straight up then
            # hung the cup on the inner finger (soup-station t9). A shorter way out along the axis still frees the pads.
            for dist in (lift_height, .07, .05, .04):
                back = self.backout_path(side, arm, goals[index], dist, hand_links)
                if back is not None:
                    retreat = back; log['retreat_m'] = dist; break
            log['retreat'] = 'along approach axis' if back is not None else 'vertical'
            k = max(1, int(len(retreat) * .6))
            cup_out = s._held.get('label') in CUP_LABELS and back is not None
            def out(grip):  # noqa: E306
                # A cup: the hand leaves in 1 cm moves, each planned from where the arm really is, so it gives way instead of dragging
                # the wall along. As one planned move a cup set down leaning 16 deg hooked on the inner pad and rose with the hand
                # (two5r196c1 t6); from the same state six of six exits in such steps freed it.
                nonlocal retreat, k
                s.phase = 'place_retreat'
                qs = self.step_out(side, arm, goals[index][:3, :3], hand_links, log['retreat_m'], grip) if cup_out else None
                if qs is None:
                    s.run_path(side, retreat[:k + 1], DT, grip=grip)
                else:
                    retreat = qs; k = len(qs) - 1
            out(release)
            base_seen = self.wrist_vote(side, arm, self.base_on_top(side, c, zs, r_xy), stood, goals[index][:3, :3], zs)
            log['base_after_test_lift'] = base_seen
            # Back down with a cup hanging loosely on a finger: 1 cm per 0.4 s. At the joints' full speed (10 cm in 1.3 s) it was thrown
            # off the hand and landed on the floor (two3r211c1 t6).
            down_dt = .4 if cup_out else DT
            if s.diagnostic is not None:
                log['private_after_test_lift'] = s.diagnostic('closed', side)
                s.diagnostic('test_lift_view', side)
            grip_now = release
            R_ = goals[index][:3, :3]; jaw = R_[:, 1]
            tries = []
            for amp in (SHAKE_OFF_RAD if cup_out else ()):
                if base_seen['on_top']:
                    break
                # The cup hangs on the inner finger: back over its spot, open, a little above the top, and turn the wrist to and fro
                # so it drops off. Opening in the air or moving up and down never freed it (two5r209c1 t6: 7 of 7 stayed on).
                s.phase = 'place_relower'; s.run_path(side, retreat[:k + 1][::-1], down_dt, grip=grip_now)
                s.set_gripper(side, GRIP_OPEN); grip_now = GRIP_OPEN
                self.shake_off(side, amp, lambda: out(GRIP_OPEN))
                base_seen = self.wrist_vote(side, arm, self.base_on_top(side, c, zs, r_xy), stood, goals[index][:3, :3], zs, dropped=True)
                tries.append(dict(how='drop and shake', amplitude_rad=amp, on_top=base_seen['on_top']))
            # Still riding on the open hand: a pad has worked through the thin wall, and opening pulls it against the wall from
            # the wrong side (soup-station t9, t13). Set it down, close the hand (that pad then moves clear of the wall), and
            # lift out: first opened again, then closed. After that the sideways shifts.
            for how in ('close-open', 'closed'):
                if base_seen['on_top']:
                    break
                s.phase = 'place_relower'; s.run_path(side, retreat[:k + 1][::-1], down_dt, grip=grip_now)
                shut = s.set_gripper(side, 0.)
                if how == 'closed' and cup_out and shut > .012:
                    # The wall is still between the pads: lifting closed only picks the cup up again (and the view then took it for
                    # standing on the top, two5r196_1 t6). On to the shifts with the hand open.
                    s.set_gripper(side, GRIP_OPEN); grip_now = GRIP_OPEN; out(GRIP_OPEN)
                    base_seen = self.wrist_vote(side, arm, self.base_on_top(side, c, zs, r_xy), stood, goals[index][:3, :3], zs)
                    tries.append(dict(how='closed skipped', closed_gap_m=round(float(shut), 4), on_top=base_seen['on_top'])); continue
                if how == 'close-open':
                    s.set_gripper(side, GRIP_OPEN); grip_now = GRIP_OPEN
                else:
                    grip_now = 0.
                out(grip_now)
                base_seen = self.wrist_vote(side, arm, self.base_on_top(side, c, zs, r_xy), stood, goals[index][:3, :3], zs)
                tries.append(dict(how=how, closed_gap_m=round(float(shut), 4), on_top=base_seen['on_top']))
                if how == 'closed' and not base_seen['on_top']:   # it was gripped again: back down and open for the shifts below
                    s.phase = 'place_relower'; s.run_path(side, retreat[:k + 1][::-1], down_dt, grip=0.)
                    s.set_gripper(side, GRIP_OPEN); grip_now = GRIP_OPEN
                    s.phase = 'place_retreat'; s.run_path(side, retreat[:k + 1], DT, grip=GRIP_OPEN)
            release = GRIP_OPEN if tries else release
            for m in (.015 * jaw, -.015 * jaw, .03 * jaw, -.03 * jaw):
                if base_seen['on_top']:
                    break
                # It rode up with the open hand (a pad caught inside it): set it back down, shift the open hand along
                # the jaws (the oracle's release moves), test-lift again.
                s.phase = 'place_relower'; s.run_path(side, retreat[:k + 1][::-1], down_dt, grip=release)
                here = s.tool_pose(arm, side)
                moved = self.move_tcp(side, arm, here + m, R_, hand_links, grip=release)
                back = next((b for b in (self.backout_path(side, arm, goals[index], x, hand_links) for x in (lift_height, .07, .05, .04)) if b is not None), None) if moved else None
                if back is None:
                    tries.append(dict(move=np.round(m, 3).tolist(), planned=False)); continue
                retreat = back; k = max(1, int(len(retreat) * .6))
                out(release)
                base_seen = self.wrist_vote(side, arm, self.base_on_top(side, c, zs, r_xy), stood, goals[index][:3, :3], zs)
                tries.append(dict(move=np.round(m, 3).tolist(), on_top=base_seen['on_top']))
            if tries:
                log['release_recovery'] = tries
            s.run_path(side, retreat[k:], DT, grip=grip_now)
            if grip_now != GRIP_OPEN:
                s.set_gripper(side, GRIP_OPEN)
            log['verify'] = self.verify(side, arm, c, zs, held_now, local, goals[index])
            if log['verify']['hand_holding']:
                # points near the retreated hand can be the released object's own rim just below it (t9, tree 95:
                # cup upright on the table, 432 'hand' points): the wrist fit decides whether it moved with the hand
                ok_, fit = self.stayed(side, arm, stood, goals[index][:3, :3], tcp_release, zs)
                log['verify']['wrist_fit'] = fit.get('delta'); log['verify']['wrist_says_stayed'] = ok_
                log['verify']['hand_moved_m'] = fit['hand_moved_m']; log['verify']['wrist_covered'] = fit.get('covered')
                if log['verify']['wrist_says_stayed']:
                    log['verify']['hand_holding'] = False
            ok = log['verify']['object_at_spot'] and not log['verify']['hand_holding']
            log['arm_home'] = s._retreat(side, arm, obstacles, came_by=approach)
            if not ok and log['verify']['object_at_spot']:
                # The arm hid the object's base from the head camera and the wrist saw too little of it (t9, tree 100:
                # cup upright on the table, 13% of its model in the wrist view). With the arm retreated the head sees
                # the top again: the object's lower 1-5 cm standing at the spot means it was released. An object still
                # hanging on the hand went away with the arm (t17, tree 99), so it cannot pass this look.
                after = self.base_on_top(side, c, zs, r_xy)
                log['verify']['base_after_retreat'] = after
                ok = bool(after['on_top'])
            if not ok:
                # Not at the planned spot, but it may have been set down beside it: the hand is empty and something new stands
                # on the top (soup-station t5: the bowl stood on the table 5 cm away and the call reported a failure).
                seen = self.new_on_top(side, scene, zs); log['new_on_top'] = seen
                if seen['points'] >= 300:
                    log['hand_check'] = self.hand_empty(side, arm, zs); ok = log['hand_check']['empty']
                    if ok:
                        log['moved_from_spot'] = True
            elif ok:
                # Is the hand really empty? A cup hanging on one finger passed the checks above (wrist fit, head view
                # occluded), was reported as placed and fell on the floor in the next drive (soup-station t9).
                log['hand_check'] = self.hand_empty(side, arm, zs)
                ok = log['hand_check']['empty']
            log['result'] = 'placed' if ok else 'release not confirmed'
            ev.update(success=bool(ok)); s._held = None if ok else s._held
            break
        ev['seconds'] = float(s.d.time - t0)
        return ev

    def obstacle_points(self, scene, held_now):
        pts = self.s.without_also(scene[scene[:, 2] > .04], .05)
        if len(held_now):
            d, _ = cKDTree(held_now).query(pts, distance_upper_bound=.03); pts = pts[~np.isfinite(d)]
            # the held object's side the pick did not see (a cup's far wall/handle, 340 points 2 cm from the left
            # TCP, set-table t9, tree 133) is not in its model: every release plan started in collision. Points inside
            # the held object's own footprint cylinder are the object.
            c = np.median(held_now[:, :2], 0)
            r = float(np.percentile(np.linalg.norm(held_now[:, :2] - c, axis=1), 95)) + HELD_CYLINDER_PAD_M
            zlo, zhi = float(held_now[:, 2].min()) - .01, float(held_now[:, 2].max()) + HELD_CYLINDER_PAD_M
            inside = (np.linalg.norm(pts[:, :2] - c, axis=1) < r) & (pts[:, 2] > zlo) & (pts[:, 2] < zhi)
            pts = pts[~inside]
        lo, hi = self.s.geo['base_column']
        return pts[~np.all((pts >= lo) & (pts <= hi), axis=1)]

    def reseat(self, side, tcp, R, local):
        """Translation-only ICP of the held model (pick-time view, hand frame) to the holding wrist's depth now."""
        packet = self.s.sensors.capture()
        wrist = 'wrist' if side == 'right' else 'wrist_left'
        world = self.s.cloud(packet.cameras[wrist])
        model_w = local @ R.T + tcp
        c = np.median(model_w, 0); r = float(np.linalg.norm(model_w[:, :2] - c[:2], axis=1).max())
        # the object and nothing below it: points within its radius + 4 cm, not lower than 4 cm under its modelled
        # bottom (the support is >= 10 cm below after the pick's lift)
        k = (np.linalg.norm(world[:, :2] - c[:2], axis=1) < r + .04) & (world[:, 2] > model_w[:, 2].min() - .04)
        pts = (world[k] - tcp) @ R
        if len(pts) < 50:
            return local, dict(points=len(pts), applied=False)
        tree = cKDTree(pts); delta = np.zeros(3)
        for _ in range(12):
            d, i = tree.query(local + delta, distance_upper_bound=.03)
            ok = np.isfinite(d)
            if ok.sum() < 30:
                return local, dict(points=len(pts), applied=False, matched=int(ok.sum()))
            delta += np.median(pts[i[ok]] - (local + delta)[ok], 0)
        good = bool(np.linalg.norm(delta) < .04)
        return (local + delta if good else local), dict(points=len(pts), matched=int(ok.sum()), delta=np.round(delta, 3).tolist(),
                                                         applied=good)

    def recentre(self, side, arm, local, T_release, hand_links, grip, min_shift=.005):
        from scipy.spatial.transform import Rotation
        s = self.s
        top = local[:, 2].min()
        ring = local[local[:, 2] < top + .012]
        cx = float(np.median(ring[:, 0]))                       # vessel centre along the pads' width (hand x)
        if abs(cx) < min_shift:
            return dict(shift_m=0., centre_x=round(cx, 4))
        R = T_release[:3, :3]
        goal = s.tool_pose(arm, side) + cx * R[:, 0]
        q0 = s.group(_side_groups(side)[0]).joint_pos.copy()
        arm.planner.disable_link_collision(hand_links)
        try:
            path = arm.plan(q0, np.r_[goal, Rotation.from_matrix(R).as_quat(scalar_first=True)].tolist())
        except RuntimeError as exc:
            return dict(shift_m=0., centre_x=round(cx, 4), failed=str(exc)[-80:])
        finally:
            arm.planner.enable_link_collision(hand_links)
        s.phase = 'place_recentre'; s.run_path(side, path, arm.dt, grip=grip)
        return dict(shift_m=round(cx, 4), centre_x=round(cx, 4))

    def unhook(self, side, arm, local, T_release, hand_links):
        from scipy.spatial.transform import Rotation
        s = self.s
        top = local[:, 2].min()                                  # hand +z points down: the rim is the smallest z
        ring = local[local[:, 2] < top + .012]
        cy = float(np.median(ring[:, 1])); r = float(np.percentile(np.abs(ring[:, 1] - cy), 90))
        if r > UNHOOK_MAX_R:
            # A bowl: opened, the inner pad is well clear of the near wall and far from the other side. The slide that frees
            # a pad inside a small cup put the outer pad onto the bowl's rim and the test lifts dragged it (soup-station t5).
            return dict(shift_m=0., reason='wide vessel: the open pads are clear of its wall', rim_r=round(r, 3))
        half = s.finger_gap(side) / 2
        inside = [p for p in (half, -half) if abs(p - cy) < r - .005]
        if not inside:
            return dict(shift_m=0., reason='no pad inside the vessel')
        dy = cy - inside[0]
        R = T_release[:3, :3]
        goal = s.tool_pose(arm, side) + dy * R[:, 1]
        q0 = s.group(_side_groups(side)[0]).joint_pos.copy()
        arm.planner.disable_link_collision(hand_links)
        try:
            path = arm.plan(q0, np.r_[goal, Rotation.from_matrix(R).as_quat(scalar_first=True)].tolist())
        except RuntimeError as exc:
            return dict(shift_m=0., failed=str(exc)[-80:])
        finally:
            arm.planner.enable_link_collision(hand_links)
        s.phase = 'place_unhook'; s.run_path(side, path, arm.dt, grip=GRIP_OPEN)
        return dict(shift_m=round(dy, 4), centre_y=round(cy, 3), rim_r=round(r, 3), pad_y=round(inside[0], 3))

    def shake_off(self, side, amp, leave, cycles=4, period=16):
        """Raise the open hand SHAKE_OFF_RAISE_M with the lift, swing wrist joints 5, 4, 6 in turn, then `leave` and lower the lift again."""
        s = self.s; g = _side_groups(side)[0]; lift0 = float(s.group('lift').target[0])
        up = min(lift0 + SHAKE_OFF_RAISE_M, s.lift_range[1])
        s.phase = 'place_shake'
        for u in np.linspace(0, 1, 26)[1:]:
            s.tick(lift=[lift0 + (up - lift0) * u])
        q0 = s.group(g).joint_pos.copy()
        for j in (4, 3, 5):
            for i in range(cycles * period):
                q = q0.copy(); q[j] += amp * math.sin(2 * math.pi * i / period)
                s.tick(**{g: q})
            for _ in range(15):
                s.tick(**{g: q0})
        leave()
        for u in np.linspace(0, 1, 26)[1:]:
            s.tick(lift=[up + (lift0 - up) * u])

    def step_out(self, side, arm, R, hand_links, dist, grip, step=.01):
        """Back the hand out along its approach axis in 1 cm moves; the joint positions passed, or None when the first does not plan."""
        s = self.s; g = _side_groups(side)[0]; start = s.tool_pose(arm, side)
        qs = [s.group(g).joint_pos.copy()]
        for i in range(1, round(dist / step) + 1):
            if self.move_tcp(side, arm, start - i * step * R[:, 2], R, hand_links, grip=grip):
                qs.append(s.group(g).joint_pos.copy())
            elif len(qs) == 1:
                return None
        return np.array(qs)

    def backout_path(self, side, arm, T_release, dist, hand_links):
        from scipy.spatial.transform import Rotation
        s = self.s
        R = T_release[:3, :3]
        a = R[:, 2]                                  # approach axis (TCP +z, toward the object)
        back = s.tool_pose(arm, side) - dist * a
        if a[2] > -.3:                               # nearly horizontal approach: also rise so the hand clears the top
            back[2] += .05
        q0 = s.group(_side_groups(side)[0]).joint_pos.copy()
        arm.planner.disable_link_collision(hand_links)
        try:
            path = arm.plan(q0, np.r_[back, Rotation.from_matrix(R).as_quat(scalar_first=True)].tolist())
        except RuntimeError:
            return None
        finally:
            arm.planner.enable_link_collision(hand_links)
        return np.column_stack([np.interp(np.arange(0, (len(path) - 1) * arm.dt + DT - 1e-9, DT), np.arange(len(path)) * arm.dt, path[:, j])
                                for j in range(path.shape[1])])

    def lower_until_contact(self, side, arm, step=.002, lag_stop=.003, max_drop=SET_DOWN_MAX_M):
        s = self.s; s.phase = 'place_set_down'
        lift0 = float(s.group('lift').joint_pos[0]); z0 = float(s.tool_pose(arm, side)[2])
        h = lift0; lag = 0.
        while lift0 - h < max_drop - 1e-9:
            h = max(s.lift_range[0], h - step)
            for _ in range(5):
                s.tick(lift=[h])
            # the planner's kinematics are exported at the lift height (the lift is not in its chain): the hand rising
            # in that frame is the soft arm giving way, i.e. the held object standing on the top
            lag = float(s.tool_pose(arm, side)[2]) - z0
            if lag >= lag_stop:
                break
        landed = lag >= lag_stop
        if landed:
            h = h + lag                                   # unload: back to where the object just touched
            for _ in range(10):
                s.tick(lift=[h])
        return dict(landed=bool(landed), lowered_m=round(lift0 - h, 4), lag_m=round(lag, 4))

    def move_tcp(self, side, arm, goal, R, hand_links, grip=GRIP_OPEN):
        from scipy.spatial.transform import Rotation
        s = self.s
        q0 = s.group(_side_groups(side)[0]).joint_pos.copy()
        arm.planner.disable_link_collision(hand_links)
        try:
            path = arm.plan(q0, np.r_[goal, Rotation.from_matrix(R).as_quat(scalar_first=True)].tolist())
        except RuntimeError:
            return False
        finally:
            arm.planner.enable_link_collision(hand_links)
        s.phase = 'place_free' if grip is not None else s.phase; s.run_path(side, path, arm.dt, grip=grip)
        return True

    def follows(self, side, arm, obj_w, R):
        """Does the object move with the hand? Fit the object model, placed where it was before the move, to the wrist
        depth now: a fit offset close to zero means it stayed; a large one (the hand's own move) means it followed."""
        tcp = self.s.tool_pose(arm, side)
        local_stay = (obj_w - tcp) @ R
        _, fit = self.reseat(side, tcp, R, local_stay)
        d = np.array(fit.get('delta', [0, 0, 0]))
        return bool(fit.get('applied') and np.linalg.norm(d) > .007), fit

    def free_fingers(self, side, arm, local, T_release, hand_links, moves=None):
        s = self.s
        R = T_release[:3, :3]; jaw = R[:, 1]
        start = s.tool_pose(arm, side)
        obj_w = local @ R.T + start          # where the object stands (it rests on the top now)
        out = []
        for m in (moves or ([0, 0, .02], .015 * jaw, -.015 * jaw, .015 * jaw + [0, 0, .02], -.015 * jaw + [0, 0, .02])):
            if not self.move_tcp(side, arm, start + np.asarray(m), R, hand_links):
                out.append(dict(move=np.round(m, 3).tolist(), planned=False)); continue
            followed, fit = self.follows(side, arm, obj_w, R)
            out.append(dict(move=np.round(m, 3).tolist(), followed=followed, fit=fit.get('delta')))
            if not followed:
                return dict(free=True, moves=out)
            # it came along: put it back where it stood before the next try
            self.move_tcp(side, arm, start, R, hand_links)
        return dict(free=False, moves=out)

    def stayed(self, side, arm, stood, R, tcp_release, zs):
        """Wrist check that the released object still stands where it was released: fit its model (placed there) to the
        wrist depth ABOVE the top only (1.5 cm over the support up to 4 cm over the model's top) and require that most of
        the model then has a measured point nearby. Using points down at the support let the model's bottom lock onto
        the bare table while the cup hung on a fingertip (t17, tree 99). The fit offset must be small next to the hand's
        own move since the release (the object drops ~1 cm onto the top, t9 tree 96)."""
        tcp = self.s.tool_pose(arm, side)
        moved = float(np.linalg.norm(tcp - tcp_release))
        packet = self.s.sensors.capture()
        world = self.s.cloud(packet.cameras['wrist' if side == 'right' else 'wrist_left'])
        c = np.median(stood, 0); r = float(np.linalg.norm(stood[:, :2] - c[:2], axis=1).max())
        k = ((np.linalg.norm(world[:, :2] - c[:2], axis=1) < r + .04) & (world[:, 2] > zs + .015)
             & (world[:, 2] < stood[:, 2].max() + .04))
        pts = world[k]; out = dict(points=int(len(pts)), hand_moved_m=round(moved, 3))
        model = stood[stood[:, 2] > zs + .015]
        if len(pts) < 50 or len(model) < 30:
            return False, dict(out, applied=False)
        tree = cKDTree(pts); delta = np.zeros(3)
        for _ in range(12):
            d, i = tree.query(model + delta, distance_upper_bound=.03)
            ok = np.isfinite(d)
            if ok.sum() < 30:
                return False, dict(out, applied=False, matched=int(ok.sum()))
            delta += np.median(pts[i[ok]] - (model + delta)[ok], 0)
        covered = float(np.mean(tree.query(model + delta, distance_upper_bound=.01)[0] < .01))
        dlt = float(np.linalg.norm(delta))
        out.update(delta=np.round(delta, 3).tolist(), covered=round(covered, 2), applied=True)
        return bool(covered >= .3 and dlt < min(.025, .4 * moved)), out

    def wrist_vote(self, side, arm, seen, stood, R, zs, dropped=False):
        """The head's base check can miss the object's base behind the arm (t9, tree 95: 0 points, cup upright on the
        table). When it says 'not on top', fit the object model where it was released to the wrist depth now: a fit
        that stays put means the object stayed; one that moved with the hand means it rode up."""
        if seen['on_top']:
            return seen
        ok, fit = self.stayed(side, arm, stood, R, self._tcp_release, zs)
        seen = dict(seen, wrist_fit=fit.get('delta'), wrist_applied=bool(fit.get('applied')), wrist_covered=fit.get('covered'),
                    hand_moved_m=fit['hand_moved_m'])
        if ok:
            seen['on_top'] = True; seen['by'] = 'wrist fit (head view occluded)'
        elif dropped and fit.get('applied') and fit.get('covered', 0.) >= .8 and fit['delta'][2] <= 0.:
            # Shaken off, it lands up to 2-3 cm beside its spot, no higher than it was set down, and is seen whole (covered .97-1.0, 1 cm
            # lower). Cups still on the hand: at most half covered and 0.7-2.9 cm higher (11 cases).
            seen['on_top'] = True; seen['by'] = 'wrist fit (dropped beside its spot)'
        return seen

    def base_on_top(self, side, spot, zs, r_xy):
        """Is the lower 1-5 cm of something standing on the top at the release spot (head view)?"""
        packet = self.s.sensors.capture()
        head = self.s.cloud(packet.cameras[self.s.HEAD])
        import imageio
        self._n = getattr(self, '_n', 0) + 1
        imageio.imwrite(self.s.out / f'place_check_{self._n}_head.png', packet.cameras[self.s.HEAD].rgb)
        k = (np.linalg.norm(head[:, :2] - spot, axis=1) < r_xy) & (head[:, 2] > zs + .01) & (head[:, 2] < zs + .05)
        return dict(points=int(k.sum()), on_top=bool(k.sum() > 20))

    @staticmethod
    def fingers_can_open(T, points, margin=.008):
        """No observed point where the open pads would stand at release pose T (pads: TCP y +-0.047..0.065, x +-0.022,
        z -0.06..+0.012)."""
        if not len(points):
            return True
        p = points[np.linalg.norm(points - T[:3, 3], axis=1) < .15]
        q = (p - T[:3, 3]) @ T[:3, :3]
        return not bool(np.any((np.abs(q[:, 0]) < .022 + margin) & (np.abs(q[:, 1]) > .047 - margin) & (np.abs(q[:, 1]) < .065 + margin)
                               & (q[:, 2] > -.06 - margin) & (q[:, 2] < .012 + margin)))

    def new_on_top(self, side, before, zs):
        """Points standing 1.5-15 cm above the top now (head view, arm retreated) that were not there before the place."""
        packet = self.s.sensors.capture(); now = self.s.cloud(packet.cameras[self.s.HEAD])
        band = lambda q: q[(q[:, 2] > zs + .015) & (q[:, 2] < zs + .15) & (q[:, 0] > .2) & (q[:, 0] < 1.1) & (np.abs(q[:, 1]) < .7)]  # noqa: E731
        now, old = band(now), band(before)
        if len(now) and len(old):
            now = now[cKDTree(old).query(now, distance_upper_bound=.03)[0] > .03]
        if not len(now):
            return dict(points=0)
        c = np.median(now, axis=0); now = now[np.linalg.norm(now[:, :2] - c[:2], axis=1) < .15]
        return dict(points=int(len(now)), centre=np.round(c, 3).tolist())

    def hand_empty(self, side, arm, zs):
        """With the arm retreated: close the hand (an empty close reads 4 mm) and look at it with the head and wrist."""
        s = self.s; s.phase = 'place_hand_check'
        before = self.look(side); tcp = s.tool_pose(arm, side)
        at_hand = int(np.sum(np.linalg.norm(before - tcp, axis=1) < .07))
        gap = float(s.set_gripper(side, 0.)); s.set_gripper(side, GRIP_OPEN)
        return dict(points_at_hand=at_hand, closed_gap_m=round(gap, 4), empty=bool(gap <= .007 and at_hand < 200))

    def verify(self, side, arm, spot, zs, held_before, local, T_release):
        """After release and retreat: is something standing on the top at the release spot, and is the hand empty?"""
        scene = self.look(side)
        obj = local @ T_release[:3, :3].T + T_release[:3, 3]
        near = scene[(np.linalg.norm(scene[:, :2] - spot, axis=1) < max(.03, np.linalg.norm(obj[:, :2] - spot, axis=1).max()))
                     & (scene[:, 2] > zs + .015) & (scene[:, 2] < obj[:, 2].max() + .03)]
        tcp = self.s.tool_pose(arm, side)
        at_hand = int(np.sum((np.linalg.norm(scene - tcp, axis=1) < .05) & (scene[:, 2] > zs + .02)))
        gap = self.s.finger_gap(side)
        # the hand is open after release: it holds nothing unless points still move with it (checked as points at the
        # retreated TCP, above the top)
        return dict(points_at_spot=len(near), object_at_spot=bool(len(near) > 30), points_at_hand=at_hand,
                    finger_gap_m=round(gap, 4), hand_holding=bool(at_hand > 60))
