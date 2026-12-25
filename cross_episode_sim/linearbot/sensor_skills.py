"""LinearBot sensor (open-source) system-1 skills, separate from the Franka skills (2026-12-14).

Inputs are onboard observations only: the native head camera (on the lift), both wrist cameras, and robot
proprioception (joint encoders). Perception is the shared open-source stack (pointer + FastSAM masks, GraspGen-X
grasps); arm motion is cuRobo on LinearBot's own exported kinematics against boxes built from the observed depth.
No simulator object pose, mesh, contact or fixture state is read here (private scoring lives in the test harness).

Frames: every point and pose is in the sensor-stack base frame (floor origin, x = LinearBot front, z up).
"""
import itertools
import math
import json
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from cross_episode_sim.robot.profile import LINEARBOT_RIGHT, LINEARBOT_TRAVEL_LIFT_M

# GraspGen-X canonical frame (Robotiq 2F-85): origin at the gripper base, +Z approach, +X closing, pad centre 0.130 m.
# LinearBot TCP (grasp_site): +Z approach, +Y closing; pads span z -0.06..+0.01 (centre -0.025). Pad centres aligned:
# TCP 0.155 m ahead of the GraspGen-X origin. Measured in the TCP frame (open: pads at y = +-0.049).
TOOL_FROM_GRASP = np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., .155], [0., 0., 0., 1.]])
GRIP_OPEN = LINEARBOT_RIGHT.gripper_open      # -0.0475 (both fingers)
GRIP_CLOSED = 0.0
CUP_LABELS = ('cup', 'mug')
CUP_WIDE_GAP_M, CUP_REGRIPS = .030, 2   # a gentle wall pinch that stays wider than this is let go and gripped again
JAM_VERTICAL, JAM_INSIDE_M = .9, .010   # near-vertical hand, TCP this far inside a cup's rim: tried last
WALL_PINCH_MAX_GAP_M = .045   # closed gap of a pinched wall (bowls 21-36 mm)
CUP_MIN_RIM_R, CUP_USUAL_RIM_R = .025, .043   # m: a fitted cup rim below the first is a bad fit; the second is used then
CUP_MAX_WIDTH_M = .145   # m: as in sensor_docking
CUP_MAX_RIM_R = .06    # m: cup- and mug-sized vessels (observed rim radius)
RIM_RELAX_MAX_R = .08      # m: eased rim hold only for cup-sized rims (observed rim radius)
RIM_DEEP_TCP_M = .025   # = the normal rim pinch depth. Deeper pinches (3.3-4 cm, trees 125-136) reached the cup's seamed lower inner wall and the inner pad locked in it during carries (180 N, both hands, set-table t8/t9); the shallow pinch only dropped a cup at the old 0.4 m/s / 0.6 rad/s carry, now 0.22 / 0.25 as the oracle (tree 136)
RIM_DEEP_MIN_HEIGHT_M = .10
RIM_HOLD_PRELOAD = float(__import__('os').environ.get('LB_CUP_HOLD_N', 12.)) / 4000.   # finger travel past the pads' contact position for a held rim pinch (x 4000 N/m = 6 N).
                           # 12 N (tree 123) sank the inner pad into a deep-pinched cup wall: it stayed stuck after
                           # opening and the cup rode up with the hand (set-table t9, tree 127). Carry drops at 6 N are
                           # handled by the deeper rim pinch (RIM_DEEP_TCP_M).
SHOULDER_ABOVE_LIFT_M = .64                   # arm_link2 height = lift + 0.64 (floor frame)
DT = .02
# Sensed floor is the robot's own support plane, not an arm obstacle (the base spheres reach it).
FLOOR_CLEARANCE_M = .04
TRIM_BOXES = 160      # extra planner boxes for obstacles cut around the standing robot (off_chassis)
GOALSET = 48          # grasp candidates per cuRobo goal-set call
MIN_GRASP_CONFIDENCE = .5
RIM_PAIR_OPEN = -.02          # least finger opening for two-arm rim pinches (gap 4 cm); wider for thick walls
SELF_MESH_CLEARANCE_M = .003   # exact mesh distance for the tucked-overlap arm pairs (v8)
HOLD_GAP_M = .007    # empty close reads 0.004; a thin wall or box edge between the pads reads more   # GraspGen-X scores every sample; a goal set would otherwise pick near-zero ones
# Base footprint (sensor base frame, arms tucked: x -0.29..0.45, y +-0.37) + 6 cm, up to below the shoulders.
# Tucked arms (both, travel posture zeros), sensor base frame: x -0.11..0.45, |y| < 0.43, z lift+0.50..lift+0.86 (rbound boxes).
TUCKED_ARMS = ((-.11, -.43, .50), (.45, .43, .86))
LIFT_CLEARANCE_M = .04
SPEED_MARGIN = .6
LINEARBOT_VESSEL_LIFT = .49
BASE_COLUMN = (np.array([-.35, -.43, -1.]), np.array([.51, .43, .45]))
# v8 LinearBot (YAM arms, D405; user's new asset 2026-12-20, adapted model linearbot_model_yam7), measured from the
# robot's own model at lift 0.49 in the sensor base frame: pads span TCP z -0.06..0 (centre -0.03, GraspGen-X pad
# centre 0.130 -> TCP 0.160); arm_link2 at (0.218, -+0.25, lift+0.632); tucked arms x -0.146..0.462, |y| < 0.447,
# z lift+0.457..lift+0.879; chassis x -0.355..0.19, |y| < 0.258, top 0.441; lift 0.16..1.16.
V8 = dict(tool_from_grasp=np.array([[0., 1., 0., 0.], [-1., 0., 0., 0.], [0., 0., 1., .160], [0., 0., 0., 1.]]),
          shoulder=(.218, .25, .632), tucked=((-.15, -.45, .46), (.47, .45, .88)),
          base_column=(np.array([-.42, -.45, -1.]), np.array([.53, .45, .50])))
OLD = dict(tool_from_grasp=TOOL_FROM_GRASP, shoulder=(.218, .271, SHOULDER_ABOVE_LIFT_M), tucked=TUCKED_ARMS,
           base_column=BASE_COLUMN)


def _frame(approach, closing):
    a = approach / np.linalg.norm(approach)
    y = closing - (closing @ a) * a; y /= np.linalg.norm(y)
    T = np.eye(4); T[:3, :3] = np.c_[np.cross(y, a), y, a]
    return T


def geometric_grasps(surface, gripper_gap=.095):
    """Grasps from the observed target surface alone (LinearBot hand: flat pads, 9.5 cm stroke).

    Rim pinch (as LinearBot's qualified set-table grasp): straight down onto the top ring, fingers closing across the
    wall (radially), also tilted 20 deg outward. Whole-object top grasp when the sensed width fits the open hand.
    Returns 4x4 TCP poses in the sensor base frame.
    """
    top = float(np.percentile(surface[:, 2], 98))
    ring = surface[surface[:, 2] > top - .012]
    centre = np.median(ring[:, :2], 0)
    radius = float(np.median(np.linalg.norm(ring[:, :2] - centre, axis=1)))
    if len(ring) >= 40:
        # A circle through the ring, not its median: a cup's rim is seen mostly from one side and the median lay 2.4 cm off
        # its axis. The 'radial' rim pinches then closed on a slant, one pad corner against the curved wall; over a carry
        # that corner worked through the wall (2 -> 8 mm) and the cup hung on the open hand (soup-station t9).
        xy_ = ring[:, :2]; use = np.ones(len(xy_), bool)
        for _ in range(4):
            (cx, cy, k), *_ = np.linalg.lstsq(np.c_[2 * xy_[use], np.ones(int(use.sum()))], (xy_[use] ** 2).sum(1), rcond=None)
            r_ = float(np.sqrt(max(k + cx * cx + cy * cy, 1e-6))); err = np.abs(np.hypot(xy_[:, 0] - cx, xy_[:, 1] - cy) - r_)
            use = err <= max(.004, float(np.percentile(err[use], 80)))
            if use.sum() < 20:
                break
        if np.median(err) < .006 and .6 * radius < r_ < 1.6 * radius + .01:   # a real ring (a box top is not)
            centre, radius = np.array([cx, cy]), r_
    width = 2 * float(np.percentile(np.linalg.norm(surface[:, :2] - centre, axis=1), 95))
    # A vessel's top is a ring around an opening; a solid's (box) top face is filled. Rim pinches only on vessels:
    # on the upright snack box they landed on the top edge and pushed it off the counter (v8 batch6, 2026-12-21).
    solid = bool(np.mean(np.linalg.norm(ring[:, :2] - centre, axis=1) < .5 * radius) > .06)   # filled disc ~12%, ring ~0
    height = top - float(np.percentile(surface[:, 2], 2))
    out = []
    # Straight down, then leaning out. Leaning the hand along the sloping wall was worse (pads 6-8 mm into the wall after a
    # carry at 2 and at 5 N, against 1.5 mm straight down; tree 158-159 test, bowls 15 of 16 fine straight down).
    tilts = [0, 20]
    for tilt in (tilts if not solid else []):       # one lean at a time: a planner goal set holds one lean's 48 poses
        for ang in np.radians(np.arange(0, 360, 15)):
            u = np.array([np.cos(ang), np.sin(ang), 0.])
            # Pads reach only 9 mm past the TCP (and 8 cm back toward the wrist): TCP 2.5 cm down the wall from the rim puts
            # 3.4 cm of pad across it (TCP at top+1 cm left the pads above the rim: st24/st28 closed empty, v2 batch).
            depth = RIM_DEEP_TCP_M if (radius <= RIM_RELAX_MAX_R and height >= RIM_DEEP_MIN_HEIGHT_M) else .025
            t = np.radians(tilt)
            a = np.array([0, 0, -1.]) * np.cos(t) + u * np.sin(t)       # tilted: hand leans out over the rim
            T = _frame(a, u)
            T[:3, 3] = np.r_[centre + radius * u[:2], top - depth]
            out.append(('rim', T))
    # Fits between the open pads along the closing direction: close on the whole body, after the rim pinch. Pads reach
    # 9 mm past the TCP; TCP 3.5 cm below the top slid up off a cup's outward taper (st24): grip 5.5 cm down. The
    # width is measured along each closing direction (a box fits across its narrow side; the v8 hand opens 9.4 cm).
    xy = surface[:, :2] - centre
    for ang in np.radians(np.arange(0, 180, 15)):
        u = np.array([np.cos(ang), np.sin(ang), 0.])
        d = xy @ u[:2]
        if float(np.percentile(d, 98) - np.percentile(d, 2)) < gripper_gap - .01:
            T = _frame(np.array([0, 0, -1.]), u); T[:3, 3] = np.r_[centre, top - min(.055, .6 * height)]; out.append(('whole', T))
    return out, dict(top_z=top, rim_radius=radius, width=width, solid=solid, centre_x=centre[0], centre_y=centre[1])


CUP_JAW_OFF_RAD = math.radians(60)   # a held cup: least angle between the fingers' closing axis and the way out from the base axis (see hold_forward)
HOLD_SIDE_Y_M = .15   # a held object hangs at least this far to its own arm's side after a pick (a bowl is 0.10 in radius)


def _side_groups(side):
    return ('arm', 'gripper') if side == 'right' else ('left_arm', 'left_gripper')


class LinearBotSensorSkills:
    def __init__(self, model, data, output, *, log=print):
        from cross_episode_sim.finetuning.molmospaces_execution import MolmoSpacesController
        from cross_episode_sim.sensors import OnboardSensorInterface
        self.m, self.d = model, data
        self.out = Path(output); self.out.mkdir(parents=True, exist_ok=True)
        self.ctrl = MolmoSpacesController(model, data)          # LinearBotController (dispatch)
        self.sensors = OnboardSensorInterface(model, data)      # LinearBotSensorInterface (dispatch)
        self.events, self.log = [], log
        self.video = []
        self._vr = mujoco.Renderer(model, 240, 320)
        self._vopt = mujoco.MjvOption(); self._vopt.geomgroup[0] = 0; self._vopt.sitegroup[:] = 0   # as the sensors
        self._planners = {}
        self._mesh_pairs = {}
        self.tracking = []
        self._vmax = {}
        self.diagnostic = None    # test harness hook (private scoring only); the skill never reads its result
        # robot geometry: the robot's own calibration (v8 when the model carries the fixed nav camera)
        self.v8 = 'head' in self.sensors.CAMERA_NAMES
        self.geo = V8 if self.v8 else OLD
        self.HEAD = 'head' if self.v8 else 'navigation'    # lift-borne top_cam: the manipulation overview
        a = model.actuator('robot_0/lift_joint_act'); self.lift_range = tuple(float(v) for v in model.actuator_ctrlrange[a.id])
        self._held_cmd = {n: (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'robot_0/' + n)
                              if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, 'robot_0/' + n) >= 0 else None)
                          for n in ('joint7_R_act', 'joint7_L_act', 'lift_joint_act')}

    # ------------------------------------------------------------------ actuation (encoders + commands only)
    def group(self, name):
        return self.ctrl.robot_view.get_move_group(name)

    def tick(self, **targets):
        g = self.ctrl.robot_view.groups
        action = {k: g[k].ctrl for k in ('base', 'arm', 'gripper')}
        # Grippers and lift keep their last ISSUED command when a tick does not set them (2026-12-23). Their move
        # groups report positions as 'ctrl', so a plain tick re-commanded a closed hand to its finger position and ended
        # the squeeze: a bowl held in the left hand dropped within 1 s of the set-table place stage's first turn.
        for k, act in (('gripper', 'joint7_R_act'), ('left_gripper', 'joint7_L_act'), ('lift', 'lift_joint_act')):
            if k in g and k not in targets and self._held_cmd.get(act) is not None:
                action[k] = np.array([float(self.d.ctrl[self._held_cmd[act]])])
        action.update({k: np.atleast_1d(np.asarray(v, float)) for k, v in targets.items()})
        self.ctrl.step(action)
        w = int(self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        qpos, qvel, act, ctrl, t = self.d.qpos.copy(), self.d.qvel.copy(), self.d.act.copy(), self.d.ctrl.copy(), self.d.time
        mujoco.mj_step(self.m, self.d, nstep=round(DT / self.m.opt.timestep))
        if int(self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number) > w or np.abs(self.d.qvel).max() > 100:
            # Simulator failure, not a skill outcome: stop and record what was in contact at the start of this tick.
            d = mujoco.MjData(self.m); d.qpos[:], d.qvel[:], d.act[:], d.ctrl[:], d.time = qpos, qvel, act, ctrl, t
            mujoco.mj_forward(self.m, d)
            name = lambda g: self.m.body(self.m.geom_bodyid[g]).name  # noqa: E731
            cs = sorted((round(c.dist, 4), name(c.geom1), name(c.geom2)) for c in d.contact[:d.ncon])[:15]
            fast = np.argsort(-np.abs(self.d.qvel))[:6]
            import json
            (self.out / 'divergence.json').write_text(json.dumps(dict(time=t, contacts=cs, fast_joints=[
                (self.m.joint(int(self.m.dof_jntid[i])).name, float(self.d.qvel[i])) for i in fast]), indent=1))
            raise RuntimeError(f'simulation diverged at t={t:.2f}')
        if round(self.d.time / DT) % 10 == 0:
            self._frame()

    def _frame(self):
        tiles = []
        for cam in ('robot_0/top_cam', 'robot_0/left_cam', 'robot_0/right_cam'):
            self._vr.update_scene(self.d, camera=cam, scene_option=self._vopt); tiles.append(self._vr.render().copy())
        self.video.append(np.concatenate(tiles, 1))

    def settle(self, side=None, seconds=1.5, tol=.01):
        """Hold the current targets until the measured joints stop (readiness, not a fixed idle hold)."""
        names = [_side_groups(side)[0]] if side else ['arm', 'left_arm']
        still = 0
        for _ in range(round(seconds / DT)):
            self.tick()
            v = max(np.abs(self.group(n).joint_vel).max() for n in names + ['lift'])
            still = still + 1 if v < tol else 0
            if still >= 5:
                return True
        return False

    def lift_ceiling(self, points):
        """Highest lift keeping the tucked arms below every observed point above them (wall cabinets, shelves)."""
        (x0, y0, z0), (x1, y1, z1) = self.geo['tucked']
        lift = float(self.group('lift').joint_pos[0])
        p = points[(points[:, 0] > x0 - .05) & (points[:, 0] < x1 + .05) & (np.abs(points[:, 1]) < y1 + .05)
                   & (points[:, 2] > lift + z1)]
        return self.lift_range[1] if not len(p) else float(p[:, 2].min()) - z1 - LIFT_CLEARANCE_M

    def step_back_for_lift(self, above, want):
        """Back the base off, 4/8/12 cm at a time and 16 cm at most, until the lift can rise to `want` under what is seen above (front
        and rear views checked by `back_out`). Measured again after each step: 4 cm cleared a wall cabinet, and a microwave corner
        not seen before then held the lift just as low (two5r195_1 t3)."""
        from cross_episode_sim.linearbot.sensor_docking import LinearBotApproach
        total, log = 0., []; ceiling = self.lift_ceiling(above)
        while ceiling < want - .03 and total < .16 - 1e-6:
            left = .16 - total; steps = [b for b in (.04, .08, .12) if b <= left + 1e-6]
            back = next((b for b in steps if self.lift_ceiling(above + [b, 0., 0.]) >= want - .03), None)
            if back is None:
                log.append('still under it'); break
            out = LinearBotApproach(self).back_out(dist=back, steps=(back,))
            if not out.get('backed_m'):
                log.append(out.get('reason')); break
            total += out['backed_m']; pk = self.sensors.capture()
            now = np.concatenate([self.cloud(pk.cameras[k]) for k in ('navigation', self.HEAD)])
            above = np.concatenate([above + [out['backed_m'], 0., 0.], now]); ceiling = self.lift_ceiling(above)
            log.append([out['backed_m'], round(ceiling, 3)])
        return dict(backed_m=round(total, 3), ceiling=round(ceiling, 3), steps=log)

    def move_lift(self, height, speed=.2):
        start = float(self.group('lift').joint_pos[0]); height = float(np.clip(height, *self.lift_range)); self._blank = {}
        n = max(2, round(abs(height - start) / speed / DT))
        for u in np.linspace(0, 1, n)[1:]:
            s = u * u * (3 - 2 * u)
            self.tick(lift=[start + (height - start) * s])
        self.settle()
        return float(self.group('lift').joint_pos[0])

    def joint_speed_limits(self, side):
        """Sustainable joint speeds from the robot's own actuator specs: |force limit| / (joint damping + actuator kv).

        LinearBot's arm joints inherit damping 50 from the model default: 28 Nm / 52.5 -> 0.53 rad/s (J1-3), 10 Nm / 51
        -> 0.2 rad/s (J4-6). Planned paths ran at up to 1.35 rad/s and the arm lagged 1.2 rad behind them, cutting
        corners into a wall cabinet (st24 bowl). A margin leaves torque for gravity and the tracking correction.
        """
        if side not in self._vmax:
            out = []
            for j in range(1, 7):
                J = self.m.joint(f'robot_0/joint{j}_{side[0].upper()}')
                a = next(i for i in range(self.m.nu) if self.m.actuator_trntype[i] == 0 and self.m.actuator_trnid[i, 0] == J.id)
                force = float(np.abs(self.m.actuator_forcerange[a]).min())
                out.append(SPEED_MARGIN * force / (float(self.m.dof_damping[J.dofadr[0]]) + abs(float(self.m.actuator_biasprm[a, 2]))))
            self._vmax[side] = np.array(out)
        return self._vmax[side]

    def run_path(self, side, path, dt, grip=None):
        return self.run_paths({side: path}, dt, grip)[side]

    def run_paths(self, paths, dt, grip=None):
        """Execute joint paths for one or both arms together, retimed to the joints' sustainable speeds."""
        timed = {}
        for side, path in paths.items():
            # each segment takes at least its planned dt and no joint exceeds its sustainable speed
            seg = np.max(np.abs(np.diff(path, axis=0)) / self.joint_speed_limits(side), axis=1) if len(path) > 1 else np.zeros(0)
            timed[side] = (np.r_[0., np.cumsum(np.maximum(seg, dt))], path)
        end = max(t[-1] for t, _ in timed.values())
        extra = {} if grip is None else {_side_groups(side)[1]: [grip] for side in paths}
        worst = {side: (0., None, None) for side in paths}
        for t in np.arange(0, end + DT - 1e-9, DT):
            cmds = {side: [np.interp(t, times, path[:, j]) for j in range(path.shape[1])] for side, (times, path) in timed.items()}
            self.tick(**{_side_groups(side)[0]: cmd for side, cmd in cmds.items()}, **extra)
            for side, cmd in cmds.items():
                e = np.abs(self.group(_side_groups(side)[0]).joint_pos - cmd)
                if e.max() > worst[side][0]:
                    worst[side] = (float(e.max()), int(e.argmax()), round(float(t), 2))
        for side, (times, path) in timed.items():
            self.tracking.append(dict(phase=getattr(self, 'phase', ''), t=round(float(self.d.time), 2), arm=_side_groups(side)[0],
                                      steps=len(path), seconds=round(float(times[-1]), 2), worst_rad=round(worst[side][0], 3),
                                      joint=worst[side][1], at_s=worst[side][2]))
        import json; (self.out / 'tracking.json').write_text(json.dumps(self.tracking))
        self.settle(next(iter(paths)) if len(paths) == 1 else None)
        return {side: float(np.abs(self.group(_side_groups(side)[0]).joint_pos - path[-1]).max()) for side, (_, path) in timed.items()}

    def set_gripper(self, side, value, seconds=1.2):
        grip_group = _side_groups(side)[1]
        start = float(self.group(grip_group).target[0])
        n = max(2, round(.4 / DT))
        for u in np.linspace(0, 1, n)[1:]:
            self.tick(**{grip_group: [start + (value - start) * u]})
        still = 0
        for _ in range(round(seconds / DT)):
            self.tick()
            still = still + 1 if np.abs(self.group(grip_group).joint_vel).max() < .002 else 0
            if still >= 5:
                break
        return self.finger_gap(side)

    def close_gently(self, side, preload, speed=.04, seconds=3.):
        """Close until the fingers push with `preload` (command ahead of the finger, x 4000 N/m); returns the command.

        The full close arrives at 0.12 m/s and pushes 20 N: a pad sank 4 mm into a cup's thin wall at the pick and the cup
        hung on it when the hand opened, on the counter as well as at the table (soup171chain4 t7-t9).
        """
        group = _side_groups(side)[1]; command = float(self.group(group).target[0]); still = 0
        for _ in range(round(seconds / DT)):
            q = float(self.group(group).joint_pos[0])
            command = max(command, min(command + speed * DT, q + preload, GRIP_CLOSED))
            self.tick(**{group: [command]})
            pushing = command >= GRIP_CLOSED - 1e-6 or command - float(self.group(group).joint_pos[0]) > .9 * preload
            still = still + 1 if pushing and np.abs(self.group(group).joint_vel).max() < .002 else 0
            if still >= 5:
                break
        return command

    def finger_gap(self, side):
        """Pad gap from the finger encoders (m): open 0.098, empty closed ~0.004."""
        q = self.group(_side_groups(side)[1]).joint_pos
        return float(np.abs(q).sum() + .004)

    # ------------------------------------------------------------------ perception (onboard RGB-D only)
    # ------------------------------------------------------------------ an object already in the other hand
    _held = None      # the object this call works with (picked or to be placed)
    _also = None      # an object the other hand keeps holding meanwhile (same record as _held)

    def held_all(self):
        return [h for h in (self._held, self._also) if h]

    def free_side(self):
        """The empty hand while the other one holds something, else None."""
        return None if not self._also else 'left' if self._also['side'] == 'right' else 'right'

    def also_world(self):
        """The other hand's object now, simulator-frame points: its surface as seen at its own pick plus the outline projected
        to the support it stood on, carried by the hand (grasp site from the encoders)."""
        h = self._also; surf = np.asarray(h['surface'], float)
        pts = np.r_[surf, np.c_[surf[:, :2], np.full(len(surf), h['support'])]]
        T = np.asarray(h['grasp_tcp'], float); local = (pts - T[:3, 3]) @ T[:3, :3]
        sid = self.m.site(f"robot_0/grasp_site_{h['side'][0].upper()}").id
        return local @ self.d.site_xmat[sid].reshape(3, 3).T + self.d.site_xpos[sid]

    def also_points(self):
        """The same in the sensor base frame."""
        from cross_episode_sim.linearbot.sensor_docking import NAV_FROM_BODY
        b = self.m.body('robot_0/base').id; T = np.eye(4); T[:3, :3] = self.d.xmat[b].reshape(3, 3); T[:3, 3] = self.d.xpos[b]
        M = NAV_FROM_BODY @ np.linalg.inv(T)
        return self.also_world() @ M[:3, :3].T + M[:3, 3]

    def without_also(self, pts, reach=.03):
        """Observed points without the object in the other hand (it is part of the robot, not of the scene)."""
        if not self._also or not len(pts):
            return pts
        from scipy.spatial import cKDTree
        own = self.also_points(); c = np.median(own[:, :2], 0)
        r = float(np.percentile(np.linalg.norm(own[:, :2] - c, axis=1), 95)) + .02; lo, hi = own[:, 2].min(), own[:, 2].max()
        near = np.flatnonzero((np.linalg.norm(pts[:, :2] - c, axis=1) < r + .1) & (pts[:, 2] > lo - .1) & (pts[:, 2] < hi + .1))
        if not len(near):
            return pts
        q = pts[near]; d, _ = cKDTree(own).query(q, distance_upper_bound=reach)
        gone = np.isfinite(d) | ((np.linalg.norm(q[:, :2] - c, axis=1) < r) & (q[:, 2] > lo - .01) & (q[:, 2] < hi + .02))
        keep = np.ones(len(pts), bool); keep[near[gone]] = False
        return pts[keep]

    def without_own_pixels(self, cam):
        """The view for the pointer: with something in the other hand, the robot's own pixels and that object painted grey. It
        pointed at the hand holding the bowl instead of the cup standing beside it (two3r180_1)."""
        if not self._also:
            return cam.rgb
        from scipy.ndimage import binary_dilation
        v, u = np.where(cam.valid_depth); z = cam.depth_m[v, u]; K = cam.K; T = cam.T_base_optical
        p = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z] @ T[:3, :3].T + T[:3, 3]
        own = self.also_points(); c = np.median(own[:, :2], 0)
        r = float(np.percentile(np.linalg.norm(own[:, :2] - c, axis=1), 95)) + .02
        k = (np.linalg.norm(p[:, :2] - c, axis=1) < r) & (p[:, 2] > own[:, 2].min() - .01) & (p[:, 2] < own[:, 2].max() + .03)
        mine = np.zeros(cam.depth_m.shape, bool); mine[v[k], u[k]] = True
        if cam.robot_mask is not None:
            mine |= cam.robot_mask
        im = cam.rgb.copy(); im[binary_dilation(mine, iterations=3)] = 128
        wrong = getattr(self, '_blank', {}).get(cam.rgb.shape[:2])
        if wrong is not None and getattr(self, '_blank_view', None) == getattr(self, '_locating', None):
            im[wrong] = 128
        return im

    def blank_wrong_guess(self, label):
        """Grey out what the pointer took for `label` in the head view, for another try on the same view; False when it points at
        nothing. From straight above it took a paper-towel holder for the white cup standing in plain view, and the base
        turned a full circle looking for it (two3r192_1 t4). Greyed out, it found the cup on 6 of 6 saved views."""
        cam = self.sensors.capture().cameras[self.HEAD]; self._locating = self.HEAD; im = self.without_own_pixels(cam)
        det = self.detector(label); pts = det.pointer.base.point(im, label).get('points', [])
        if not pts:
            return False
        size = im.shape[:2]; yy, xx = np.mgrid[:size[0], :size[1]]
        old = getattr(self, '_blank', {}).get(size); wrong = np.zeros(size, bool) if old is None else old.copy()
        for x in det.detect(im):
            if x.mask is not None and np.asarray(x.mask).sum() < .1 * wrong.size:
                wrong |= np.asarray(x.mask, bool)
        for x in pts:
            wrong |= np.hypot(xx - x[0], yy - x[1]) < 45
        self._blank = {size: wrong}; self._blank_view = self.HEAD
        return True

    def lift_limits(self, scene, support=None):
        """Lift range that keeps the other hand's object 2 cm above what is seen under it, and that hand from rising more than
        5 cm (what is above an outstretched hand is not in `lift_ceiling`)."""
        if not self._also:
            return self.lift_range
        lift = float(self.group('lift').joint_pos[0]); own = self.also_points(); c = np.median(own[:, :2], 0); low = float(own[:, 2].min())
        r = float(np.percentile(np.linalg.norm(own[:, :2] - c, axis=1), 95)) + .02
        under = scene[(np.linalg.norm(scene[:, :2] - c, axis=1) < r) & (scene[:, 2] < low)]
        z = float(np.percentile(under[:, 2], 98)) if len(under) >= 20 else float(self._also['support'] if support is None else support)
        return max(self.lift_range[0], lift - max(0., low - z - .02)), min(self.lift_range[1], lift + .05)

    def cloud(self, camera, mask=None):
        valid = camera.valid_depth.copy()
        if camera.robot_mask is not None:
            valid &= ~camera.robot_mask
        if mask is not None:
            valid &= mask
        v, u = np.where(valid); z = camera.depth_m[v, u]
        K = camera.K
        pts = np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]
        return self.without_also(pts @ camera.T_base_optical[:3, :3].T + camera.T_base_optical[:3, 3])

    def detector(self, label):
        from cross_episode_sim.perception.point_masks import PointMaskDetector
        if getattr(self, '_detector_label', None) != label:
            from cross_episode_sim.perception.molmo_pointing import MolmoPointer

            class EveryInstance:
                """The pointer gives one point per label; 'every <label>' adds the other instances (wp21: two pots,
                only the neighbour was pointed at). Points closer than 12 px are one instance."""
                def __init__(self):
                    self.base = MolmoPointer()

                def point(self, image, target):
                    pts = list(self.base.point(image, target).get('points', []))
                    for q in self.base.point(image, f'every {target}').get('points', []):
                        if all(np.hypot(q[0] - p[0], q[1] - p[1]) > 12 for p in pts):
                            pts.append(q)
                    return dict(points=pts)
            self._detector = PointMaskDetector(categories=(label,), pointer=EveryInstance()); self._detector_label = label
        return self._detector

    def locate(self, label, keys=None, near=None):
        """Target surface points (base frame) from the pointer + FastSAM masks on the given onboard views."""
        keys = keys or (self.HEAD,)
        packet = self.sensors.capture()
        found, scene = [], []
        for key in keys:
            cam = packet.cameras[key]
            scene.append(self.cloud(cam))
            self._locating = key
            for det in self.detector(label).detect(self.without_own_pixels(cam)):
                if det.mask is None:
                    continue
                pts = self.cloud(cam, np.asarray(det.mask, bool))
                if len(pts) < 30:
                    continue
                pts = pts[np.linalg.norm(pts - np.median(pts, 0), axis=1) < .25]   # drop mask bleed onto far depth
                over = cam.rgb.copy(); mk = np.asarray(det.mask, bool); ys, xs = np.nonzero(mk)
                found.append(dict(view=key, points=pts, centre=np.median(pts, 0), score=float(det.score), rgb=cam.rgb,
                                  box=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))))
                over[mk] = (over[mk] * .4 + np.array([0, 255, 0]) * .6).astype(np.uint8)
                import imageio
                imageio.imwrite(self.out / f'detect_{label.replace(" ", "_")}_{key}_{len(found)}.png', over)
        if near is not None:
            found = [f for f in found if np.linalg.norm(f['centre'][:2] - near[:2]) < .15]
        self._last_scene = np.concatenate(scene) if scene else np.zeros((0, 3))
        return found, self._last_scene, packet

    def confirm(self, f, label):
        """Is the pointed object really a `label`? The pointer always points: with no cup in view it gave a paper-towel roll,
        a toaster corner and a fridge handle (soup-station t7). Asked of the local vision-language model with the object
        boxed in the full view and close up. (True unless it answers no, its answer)."""
        import re
        from PIL import Image, ImageDraw
        from cross_episode_sim.perception.rpc import configured_client
        client = configured_client('qwen')
        if client is None or f.get('rgb') is None:
            return True, 'not asked'
        x0, y0, x1, y1 = f['box']; h, w = f['rgb'].shape[:2]
        im = Image.fromarray(f['rgb']).copy(); ImageDraw.Draw(im).rectangle([x0 - 4, y0 - 4, x1 + 4, y1 + 4], outline=(255, 0, 0), width=3)
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, 1.1 * max(x1 - x0, y1 - y0, 40)
        crop = im.crop((int(max(0, cx - r)), int(max(0, cy - r)), int(min(w, cx + r)), int(min(h, cy + r))))
        k = 448 / max(crop.size); crop = crop.resize((max(1, int(crop.size[0] * k)), max(1, int(crop.size[1] * k))), Image.BICUBIC)
        answer = str(client.call(images=[np.asarray(im), np.asarray(crop)], max_new_tokens=60, prompt=(
            'Both images show the same red box in a view from a home robot; the second image is a close-up. What object is '
            f'inside the red box? Is it a {label}? Answer with the object name, then "yes" or "no".'))).strip()
        said = re.findall(r'\b(yes|no)\b', answer.lower())
        return not (said and said[-1] == 'no'), answer[:80]

    @staticmethod
    def object_surface(scene, centre):
        from cross_episode_sim.control.observed_grasp_planner import observed_target_mask
        near = scene[np.linalg.norm(scene[:, :2] - centre[:2], axis=1) < .2]
        near = near[near[:, 2] <= centre[2] + .01]
        levels, counts = np.unique(np.round(near[:, 2] / .005), return_counts=True)
        support = float(levels[counts.argmax()] * .005)
        mask = observed_target_mask(scene, centre, support)
        # A mask on a vessel's inner bottom grows only the bottom: the wall seen from above is broken, so the rim is a
        # separate component (wp21 pot: bottom 0.92, rim 1.08, gap at 0.96-0.98). Add components standing over the
        # grown footprint (most of their points inside it); a neighbour beside the target stays out.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree
        grown = scene[mask]
        mid = np.median(grown[:, :2], 0)
        radius = float(np.percentile(np.linalg.norm(grown[:, :2] - mid, axis=1), 95)) + .02
        cand = np.flatnonzero(~mask & (np.linalg.norm(scene[:, :2] - mid, axis=1) < radius + .1)
                              & (scene[:, 2] > support + .004) & (scene[:, 2] < support + .35))
        if len(cand):
            vox, inv = np.unique(np.floor(scene[cand] / .006).astype(int), axis=0, return_inverse=True)
            ctr = (vox + .5) * .006
            pairs = cKDTree(ctr).query_pairs(.0125, output_type='ndarray')
            _, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                                                     shape=(len(vox), len(vox))), directed=False)
            for l in np.unique(lab):
                g = ctr[lab == l]
                if len(g) >= 20 and np.mean(np.linalg.norm(g[:, :2] - mid, axis=1) < radius) > .7:
                    mask[cand[lab[inv] == l]] = True
        return scene[mask], support

    # ------------------------------------------------------------------ planning
    def planner(self, side, capacity, other_q=None):
        """Arm planner for one side; the other arm is a fixed obstacle at its encoder reading, or at other_q (a
        posture it will hold, e.g. the first hand of a two-arm grasp already at the rim)."""
        from cross_episode_sim.linearbot.sensor_arm import linearbot_calibration
        from cross_episode_sim.robot.arm_planner import RobotArmPlanner
        lift = round(float(self.group('lift').joint_pos[0]), 3)
        other = 'left_arm' if side == 'right' else 'arm'
        grip = 'gripper' if side == 'right' else 'left_gripper'   # the planner's hand is exported at its finger reading
        other_pos = self.group(other).joint_pos if other_q is None else np.asarray(other_q, float)
        key = (side, lift, tuple(np.round(other_pos, 2)), tuple(np.round(self.group(grip).joint_pos, 3)), bool(self._also))
        if key not in self._planners or self._planners[key][0] < capacity:
            data = self.d
            if other_q is not None:
                data = mujoco.MjData(self.m); data.qpos[:] = self.d.qpos
                o_ = 'L' if side == 'right' else 'R'
                for j in range(6):
                    data.qpos[self.m.joint(f'robot_0/joint{j + 1}_{o_}').qposadr[0]] = other_pos[j]
            kin = linearbot_calibration(self.m, data, self.out / f'planner_{side}', side)
            self._mesh_pairs[side] = kin.pop('mesh_pairs', [])
            self._chassis = self.standing_spheres(kin, side)
            if self._also and self._also['side'] != side:
                # the object in the other hand moves with that hand: spheres on its gripper link
                link = 'gripper_' + self._also['side'][0].upper(); b = self.m.body('robot_0/' + link).id
                p = (self.also_world() - self.d.xpos[b]) @ self.d.xmat[b].reshape(3, 3)
                p = (np.unique(np.floor(p / .03).astype(int), axis=0) + .5) * .03
                kin['collision_spheres'][link] = list(kin['collision_spheres'][link]) + [dict(center=q.tolist(), radius=.02) for q in p]
            self._planners = {key: (capacity, RobotArmPlanner(None, {}, kinematics=kin,
                                                              collision_cache={'cuboid': capacity + TRIM_BOXES, 'mesh': 2},
                                                              activation_distance=.01, max_goalset=GOALSET))}
        arm = self._planners[key][1]
        arm.planner.clear_scene_cache()
        return arm

    def standing_spheres(self, kin, side):
        """The planner's spheres on every robot link that stands still while this arm moves (sensor base frame): rows x, y, z, radius."""
        from cross_episode_sim.linearbot.sensor_arm import moving_links
        from cross_episode_sim.linearbot.sensor_docking import NAV_FROM_BODY
        b = self.m.body('robot_0/base').id; T = np.eye(4); T[:3, :3] = self.d.xmat[b].reshape(3, 3); T[:3, 3] = self.d.xpos[b]
        M = NAV_FROM_BODY @ np.linalg.inv(T); out = []
        for link, moves in moving_links(self.m, kin, side).items():
            i = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, 'robot_0/' + link)
            if moves or i < 0 or not kin['collision_spheres'][link]:
                continue
            c = np.array([s['center'] for s in kin['collision_spheres'][link]]) @ self.d.xmat[i].reshape(3, 3).T + self.d.xpos[i]
            out.append(np.c_[c @ M[:3, :3].T + M[:3, 3], [s['radius'] for s in kin['collision_spheres'][link]]])
        return np.concatenate(out)

    def off_chassis(self, world):
        """Obstacles without what touches the planner's spheres on standing robot links. Those links do not move while an arm does,
        and their (merged) spheres stick out of the real ones: a 2 cm speck 2 mm inside one (two3r182c1 t4), or the edge of the table
        the base had parked at (two3r199c1 t10), made every plan start 'in collision'. Specks (< 6 cm) go, larger boxes lose
        the touching part only."""
        from cross_episode_sim.control.observed_grasp_planner import merge_voxels
        from curobo._src.geom.types import Cuboid
        s = getattr(self, '_chassis', None)
        if s is None:
            return world
        def gap(p, half):  # noqa: E306
            d = np.maximum(0., np.abs(p[:, None] - s[None, :, :3]) - half)
            return (np.linalg.norm(d, axis=2) - s[:, 3]).min(1)
        out = []
        for o in world:
            c, dims = np.asarray(o.pose[:3], float), np.asarray(o.dims, float)
            if gap(c[None], dims / 2)[0] >= .012:
                out.append(o); continue
            if dims.max() < .06:
                continue
            n = np.maximum(1, np.round(dims / .02).astype(int)); size = dims / n
            ijk = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)
            keep = ijk[gap(c - dims / 2 + (ijk + .5) * size, size / 2) >= .012]
            if len(keep):
                for k, (lo, hi) in enumerate(merge_voxels(keep)):
                    out.append(Cuboid(name=f'{o.name}_cut{k}', pose=(c - dims / 2 + (lo + hi + 1) / 2 * size).tolist() + [1., 0., 0., 0.],
                                      dims=((hi - lo + 1) * size).tolist()))
        if len(out) > len(world) + TRIM_BOXES:      # the planner's box store is sized for this many: the smallest go
            out = sorted(out, key=lambda o: -np.prod(o.dims))[:len(world) + TRIM_BOXES]
        return out or world[:1]

    @staticmethod
    def boxes(points, voxel, name, pad=.003):
        from curobo._src.geom.types import Cuboid
        from cross_episode_sim.control.observed_grasp_planner import merge_voxels
        if not len(points):
            return []
        cells = np.unique(np.floor(points / voxel).astype(int), axis=0)
        return [Cuboid(name=f'{name}_{i}', pose=((np.add(lo, hi) + 1) * voxel / 2).tolist() + [1., 0., 0., 0.],
                       dims=((np.subtract(hi, lo) + 1) * voxel + pad).tolist())
                for i, (lo, hi) in enumerate(merge_voxels(cells))]

    def plan(self, arm, side, goal, world):
        from curobo._src.geom.types import SceneCfg
        from scipy.spatial.transform import Rotation
        arm.planner.update_world(SceneCfg(cuboid=self.off_chassis(world)))
        q = self.group(_side_groups(side)[0]).joint_pos
        quat = Rotation.from_matrix(goal[:3, :3]).as_quat(scalar_first=True)
        return arm.plan(q, np.r_[goal[:3, 3], quat].tolist())

    def plan_grasp(self, arm, side, tcps, hand_links, lift_height):
        """cuRobo goal-set grasp: reachable grasp among `tcps` -> approach (10 cm back) -> insert -> lift (world z).

        Returns ((approach, grasp, lift) joint paths at DT, index) or (None, status)."""
        import torch
        from curobo.types import GoalToolPose, JointState, Pose
        from scipy.spatial.transform import Rotation
        frame = arm.planner.tool_frames[0]
        P = np.array([t[:3, 3] for t in tcps]); Q = np.array([Rotation.from_matrix(t[:3, :3]).as_quat(scalar_first=True) for t in tcps])
        pose = Pose(position=torch.tensor(P, device='cuda', dtype=torch.float32),
                    quaternion=torch.tensor(Q, device='cuda', dtype=torch.float32), name=frame)
        goal = GoalToolPose.from_poses({frame: pose}, ordered_tool_frames=[frame], num_goalset=len(tcps))
        from curobo._src.geom.types import SceneCfg
        arm.planner.update_world(SceneCfg(cuboid=self.off_chassis(self._approach_world)))
        q = self.group(_side_groups(side)[0]).joint_pos
        state = JointState.from_position(torch.tensor(q[None], device='cuda', dtype=torch.float32), joint_names=arm.names)
        # Approach 10 cm straight above the grasp in the WORLD frame: with a tool-frame approach cuRobo's linear-motion
        # criterion projects out the error along the approach axis, so the 'successful' descent never moved (wp21 pot,
        # rims: paths ended exactly 0.100 m short). The world-frame lift below always moved.
        res = arm.planner.plan_grasp(goal, state, grasp_approach_offset=.10, grasp_approach_in_tool_frame=False,
                                     grasp_approach_axis='z', grasp_lift_axis='z',
                                     grasp_lift_offset=lift_height, grasp_lift_in_tool_frame=False,
                                     disable_collision_links=hand_links)
        if res is None or res.goalset_index is None or not bool(res.approach_success.any()) or not bool(res.grasp_success.any()):
            return None, str(getattr(res, 'status', 'no result'))
        def path(traj, last, ok):  # noqa: E306
            if traj is None or ok is None or not bool(ok.any()):
                return None
            # cuRobo returns one trajectory per seed: take a successful one (seed 0 may have failed and stayed put --
            # the 'descent ends 0.100 m short' paths), as RobotArmPlanner.plan does.
            pos = traj.position; idx = [traj.joint_names.index(n) for n in arm.names]
            k = int(ok.reshape(-1).nonzero()[0, 0].item())
            pos = pos.reshape(-1, pos.shape[-2], pos.shape[-1])[k] if pos.dim() > 2 else pos
            end = int(last.reshape(-1)[k].item()) if last is not None else len(pos)
            raw = pos[:end][:, idx].cpu().numpy(); old = np.arange(len(raw)) * arm.dt
            return np.column_stack([np.interp(np.arange(0, old[-1] + DT - 1e-9, DT), old, raw[:, j]) for j in range(raw.shape[1])])
        approach = path(res.approach_interpolated_trajectory, res.approach_interpolated_last_tstep, res.approach_success)
        index = int(res.goalset_index.reshape(-1)[0].item())
        # cuRobo's own descent/lift segments came back motionless while reporting success (paths ended exactly the
        # approach offset short, wp21 pot / st24 rims). Plan both from the approach end as ordinary pose plans instead:
        # the descent and lift ignore the target's boxes (the hand closes on it), keep every other observed obstacle.
        T = np.asarray(tcps[index])
        lifted = T.copy(); lifted[2, 3] += lift_height
        arm.planner.update_world(SceneCfg(cuboid=self.off_chassis(self._grasp_world)))
        # the hand closes around the target: its links are exempt near it, as in cuRobo's own grasp step
        arm.planner.disable_link_collision(hand_links)
        try:
            descent = arm.plan(approach[-1], np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat(scalar_first=True)].tolist())
            lift = arm.plan(descent[-1], np.r_[lifted[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat(scalar_first=True)].tolist())
        except RuntimeError as exc:
            return None, (f'descent/lift: {str(exc)[-80:]}', index)
        finally:
            arm.planner.enable_link_collision(hand_links)
        resample = lambda raw: np.column_stack([np.interp(np.arange(0, (len(raw) - 1) * arm.dt + DT - 1e-9, DT),  # noqa: E731
                                                          np.arange(len(raw)) * arm.dt, raw[:, j]) for j in range(raw.shape[1])])
        paths = (approach, resample(descent), resample(lift))
        worst = self.self_mesh_clearance(side, paths)
        if worst < SELF_MESH_CLEARANCE_M:
            return None, (f'self contact {getattr(self, "_self_contact", [])[:2]}', index)
        return paths, index

    def self_mesh_clearance(self, side, paths):
        """New robot self-contacts along the planned joint paths, by MuJoCo's own collision (robot model and joint
        values only; robot-robot geom pairs, contacts already present in the current state excluded). Returns 0 when
        a path brings this arm into a new contact with the robot, else inf. The planner's self-collision spheres are
        shrunk for the tightly tucked v8 arm (sensor_arm.ignore_rigid_and_tucked); this is the exact check."""
        if not self.v8:
            return np.inf
        m = self.m
        if not hasattr(self, '_scratch'):
            self._scratch = mujoco.MjData(m)
            self._robot_body = np.array([(m.body(b).name or '').startswith('robot_0/') for b in range(m.nbody)])
        x = self._scratch
        rb = self._robot_body
        def contacts():  # noqa: E306
            mujoco.mj_kinematics(m, x); mujoco.mj_collision(m, x)
            out = set()
            for c in x.contact[:x.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if rb[b1] and rb[b2] and c.dist < 0:
                    out.add((min(c.geom1, c.geom2), max(c.geom1, c.geom2)))
            return out
        x.qpos[:] = self.d.qpos
        before = contacts()
        adr = [m.joint(f"robot_0/joint{i}_{'R' if side == 'right' else 'L'}").qposadr[0] for i in range(1, 7)]
        for path in paths:
            if path is None:
                continue
            for q in path[::2]:
                x.qpos[:] = self.d.qpos; x.qpos[adr] = q
                new = contacts() - before
                if new:
                    self._self_contact = [(m.geom(a).name or m.body(m.geom_bodyid[a]).name, m.geom(b).name or m.body(m.geom_bodyid[b]).name) for a, b in new]
                    return 0.
        return np.inf

    # ------------------------------------------------------------------ skills
    def perceive_target(self, label, c, side, ev, keys=None):
        """Fresh head + wrist look at the target near c: surface, observed obstacle boxes, target boxes."""
        from scipy.spatial import cKDTree
        wrist = 'wrist' if side == 'right' else 'wrist_left'
        found, scene, _ = self.locate(label, keys=keys or (self.HEAD, wrist), near=c)
        if label == 'bowl':
            found = self.not_cup_sized(found)
        if found:
            # follow the one detection nearest the previous target (the wrist view once called a paper-towel roll
            # behind a pot 'pot'; the median of all masks then drifted off the pot, wp21)
            c = min(found, key=lambda f: (np.linalg.norm(f['centre'][:2] - c[:2]), f['view'] != self.HEAD))['centre']
        # A FastSAM mask can be only part of the object (a bowl's inner bottom): grow it to the connected sensed
        # surface above the support, as the Franka pick does (observed_grasp_planner.observed_target_mask).
        surface, support = self.object_surface(scene, c)
        near = scene[(np.linalg.norm(scene - c, axis=1) < 1.3) & (scene[:, 2] > FLOOR_CLEARANCE_M)]
        # The base stays put during arm motion; what stands beside it is navigation's concern, and the base
        # collision spheres would otherwise make a parked start 'in collision' (cabinet side 1.5 cm away, st30).
        lo, hi = self.geo['base_column']
        near = self.without_also(near[~np.all((near >= lo) & (near <= hi), axis=1)], .05)   # that hand stays put; its object is in the arm model
        if len(near):
            near = near[cKDTree(surface).query(near)[0] > .015]
        obstacles = self.boxes(near, .02, 'observed')
        target_boxes = self.boxes(surface, .01, 'target')
        ev.setdefault('looks', []).append(dict(detected=bool(found), centre=np.round(c, 3).tolist(), support_z=round(support, 3),
                                               target_points=len(surface), obstacle_boxes=len(obstacles)))
        np.savez_compressed(self.out / f"pick_world_{len(ev['looks'])}.npz", surface=surface, near=near,
                            boxes=np.array([list(b.pose[:3]) + list(b.dims) for b in obstacles]))
        self._near_pts = near; self._support = support; self._neighbours = near[near[:, 2] > support + .02] if len(near) else near
        return c, surface, obstacles, target_boxes

    def propose(self, surface, side, ev):
        """Grasp proposals, those with something else standing between or under the open fingers last (none dropped).

        A cup stood beside the bowl: the outer finger of the rim pinch closed on both and the robot carried the two
        together (dinner3r173_1 t3)."""
        pool = self._propose(surface, side, ev)
        near = getattr(self, '_neighbours', np.zeros((0, 3)))
        if not len(near) or not pool:
            return pool
        def crowded(T):  # noqa: E306
            p = (near - T[:3, 3]) @ T[:3, :3]      # TCP frame: x pad width, y closing, z approach
            return int(((np.abs(p[:, 0]) < .035) & (np.abs(p[:, 1]) < .062) & (p[:, 2] > -.05) & (p[:, 2] < .012)).sum()) >= 5
        flags = [crowded(r['tcp']) for r in pool]
        ev['proposals'][-1]['crowded'] = sum(flags)
        return [r for r, f in zip(pool, flags) if not f] + [r for r, f in zip(pool, flags) if f]

    def _propose(self, surface, side, ev):
        from cross_episode_sim.perception.rpc import configured_client
        client = configured_client('graspgenx')
        rows = []
        for seed in range(2):
            out = client.call(object_points=surface, seed=seed)
            rows += [dict(tcp=np.asarray(p, float) @ self.geo['tool_from_grasp'], confidence=float(s), source='graspgenx')
                     for p, s in zip(out['grasps'], out['confidence'])]
        sx, sy, sz = self.geo['shoulder']
        shoulder = np.array([sx, -sy if side == 'right' else sy, float(self.group('lift').joint_pos[0]) + sz])
        def usable(r):  # noqa: E306
            z = r['tcp'][:3, 2]
            return z[0] > -.2 and np.linalg.norm(r['tcp'][:3, 3] - shoulder) < .62
        rows = [r for r in rows if usable(r) and r['confidence'] >= MIN_GRASP_CONFIDENCE]
        # A parallel gripper is symmetric about its approach: add the 180-degree twin.
        rows += [dict(r, tcp=r['tcp'] @ np.diag([-1., -1., 1., 1.])) for r in rows]
        # LinearBot's hand is bulky (6.4 cm-wide flat pads, large wrist): downward approaches first, then confidence.
        rows = sorted(rows, key=lambda r: (r['tcp'][2, 2] > -.5, -r['confidence'], np.linalg.norm(r['tcp'][:3, 3] - shoulder)))
        s_ = 'R' if side == 'right' else 'L'   # the hand's real opening (v8 9.4 cm, old 9.7 cm)
        geo, shape = geometric_grasps(surface, -2 * max(GRIP_OPEN, float(self.m.joint(f'robot_0/joint7_{s_}').range[0])))
        geo = [dict(tcp=T2, confidence=1., source=kind) for kind, T in geo for T2 in (T, T @ np.diag([-1., -1., 1., 1.]))
               if usable(dict(tcp=T2))]
        # whole-body closes last: on cups the palm met the rim and the cup wedged there (st28)
        whole = [r for r in geo if r['source'] == 'whole']; geo = [r for r in geo if r['source'] != 'whole']
        ev.setdefault('proposals', []).append(dict(geometric=len(geo), graspgenx=len(rows),
                                                   shape={k: round(v, 3) for k, v in shape.items()}))
        # Cups: learned grasps first. Of 35 carries (2026-12-24) the straight-down rim pinch worked its pad > 4 mm into the wall
        # on 5 of 7 cups (it then hangs on the open hand), the learned ones held gently (wall_pinch) on 0 of 8.
        if shape.get('rim_radius', 1.) < CUP_MAX_RIM_R and getattr(self, '_pick_label', None) in CUP_LABELS:
            # Small vessel: the inner pad of a rim pinch reaches past the centre (pad offset 4.7 cm > rim radius) and
            # ends up pressing the far inside wall; the st24 cup (r 3.1 cm) then hung on the open hand at release.
            # A learned grasp of the rim pinch's own shape (near-vertical, TCP well inside the rim) jams like it: the soup-station
            # cup so held was 2.6 mm deep at the pick, 4-5 mm after the carry and hung on the hand at 6, 12 and 20 N alike.
            c_ = np.array([shape['centre_x'], shape['centre_y']])
            deep = [q for q in rows if q['tcp'][2, 2] < -JAM_VERTICAL and
                    np.linalg.norm(q['tcp'][:2, 3] - c_) < shape['rim_radius'] - JAM_INSIDE_M]
            ids = {id(q) for q in deep}
            ev['proposals'][-1]['jam_shaped'] = len(deep)
            return [q for q in rows if id(q) not in ids] + geo + deep + whole
        return geo + rows + whole  # rim pinches, then GraspGen-X, then whole-body closes

    def tool_frame(self, side, q):
        """Hand frame (grasp site) in the sensor base frame at arm joints q, from the robot model."""
        from cross_episode_sim.linearbot.sensor_docking import NAV_FROM_BODY
        x = getattr(self, '_fk', None)
        if x is None:
            x = self._fk = mujoco.MjData(self.m)
        x.qpos[:] = self.d.qpos; s = side[0].upper()
        for j in range(6):
            x.qpos[self.m.joint(f'robot_0/joint{j + 1}_{s}').qposadr[0]] = q[j]
        mujoco.mj_kinematics(self.m, x); b = self.m.body('robot_0/base').id; sid = self.m.site(f'robot_0/grasp_site_{s}').id
        B = np.eye(4); B[:3, :3] = x.xmat[b].reshape(3, 3); B[:3, 3] = x.xpos[b]
        G = np.eye(4); G[:3, :3] = x.site_xmat[sid].reshape(3, 3); G[:3, 3] = x.site_xpos[sid]
        return NAV_FROM_BODY @ np.linalg.inv(B) @ G

    def tool_pose(self, arm, side, q=None):
        """TCP position from joint angles (default: the arm encoders) through the planner's kinematics, sensor base frame."""
        import torch
        from curobo.types import JointState
        q = self.group(_side_groups(side)[0]).joint_pos if q is None else np.asarray(q, float)
        st = JointState.from_position(torch.tensor(q[None], device='cuda', dtype=torch.float32), joint_names=arm.names)
        k = arm.planner.compute_kinematics(st)
        tp = k.tool_poses if hasattr(k, 'tool_poses') else k.ee_pose
        pose = tp[arm.planner.tool_frames[0]] if isinstance(tp, dict) else tp
        if hasattr(pose, 'get_link_pose'):
            pose = pose.get_link_pose(arm.planner.tool_frames[0])
        return pose.position.reshape(-1)[:3].cpu().numpy()

    def verify_hold(self, side, arm, surface, support):
        """Onboard check after the lift: is the object gone from where it stood, and is something at the closed hand?

        The finger gap alone misses a wedged object (st28 cup jammed in the palm with the fingers fully closed)."""
        from scipy.spatial import cKDTree
        packet = self.sensors.capture()
        wrist = 'wrist' if side == 'right' else 'wrist_left'
        head, hand_view = self.cloud(packet.cameras[self.HEAD]), self.cloud(packet.cameras[wrist])
        vox = np.unique(np.round(surface / .01), axis=0) * .01
        remain = float(np.mean(cKDTree(head).query(vox)[0] < .012)) if len(head) else 0.
        tcp = self.tool_pose(arm, side)
        pts = np.concatenate([head, hand_view])
        at_hand = int(np.sum((np.linalg.norm(pts - tcp, axis=1) < .05) & (pts[:, 2] > support + .02)))
        return dict(left_on_support=round(remain, 2), points_at_hand=at_hand)

    def pick(self, label, side='auto', attempts=3, lift_height=.10):
        t0 = float(self.d.time); ev = dict(skill='pick', label=label, start_s=t0, attempts=[])
        self.events.append(ev); self._pick_label = label
        found, _, _ = self.locate(label)
        if label in CUP_LABELS:
            # The same width check and second look as while docking: here too the pointer took the bowl for the cup.
            def slim_ones(found):  # noqa: E306
                every, slim = list(found), [f for f in found if self.cup_width(f) <= CUP_MAX_WIDTH_M]
                for _ in range(2):
                    if slim or not self.blank_wrong_guess(label):
                        break
                    again, _, _ = self.locate(label); every += again
                    slim = [f for f in again if self.cup_width(f) <= CUP_MAX_WIDTH_M]
                return slim, every
            slim, found = slim_ones(found)
            if not slim:
                # Docked with the cup right under the tucked hand: back off until it comes out in front of the hand.
                from cross_episode_sim.linearbot.sensor_docking import LinearBotApproach
                ev['uncovered'] = LinearBotApproach(self).back_out(dist=.15, steps=(.15, .1, .06))
                if ev['uncovered'].get('backed_m'):
                    slim, found = slim_ones(self.locate(label)[0])
            ev['cup_candidates'] = [len(slim), len(found)]; found = slim or found
        if label == 'bowl' and found:
            # The other way round: the pointer marked the cup beside the bowl as well, it stood straighter ahead and was taken
            # (two5r208c1 t3; 32 of 33 picked bowls measured 18.5 cm across, that cup 9.6 cm).
            wide, every = self.not_cup_sized(found), len(found)
            for _ in range(2):
                if wide or not self.blank_wrong_guess(label):
                    break
                again = self.locate(label)[0]; every += len(again); wide = self.not_cup_sized(again)
            ev['bowl_candidates'] = [len(wide), every]; found = wide
        if not found:
            ev.update(success=False, reason=f'no {label} found in the head view'); return ev
        # the base was docked facing the intended object: take the detection most straight ahead and nearest (the
        # best-scoring 'pot' was the neighbouring pot 0.33 m to the side, wp21)
        target = min(found, key=lambda f: (np.hypot(f['centre'][0], 2 * f['centre'][1]), -f['score']))
        c = target['centre']
        side = self.free_side() or (('left' if c[1] > 0 else 'right') if side == 'auto' else side)
        try:
            surf0, _ = self.object_surface(self._last_scene, c)
            top = float(np.percentile(surf0[:, 2], 98))
        except RuntimeError:
            top = float(np.percentile(target['points'][:, 2], 95))
        # Shoulder ~0.30 m above the object's top (the oracle's top-grasp lift rule, from the sensed height).
        # Raising the lift raises both tucked hands: at lift 0.70 they went into a wall cabinet door (st24 bowl, sim
        # blew up). Stay below what the head sees above them.
        ceiling = self.lift_ceiling(self._last_scene); above = self._last_scene; stepped_back = False
        want = top + .30 - self.geo['shoulder'][2]
        cap = max(ceiling, float(self.group('lift').joint_pos[0]))
        low_, high_ = self.lift_limits(self._last_scene); cap = min(cap, high_)
        ev.update(side=side, lift_wanted=round(want, 3), lift_ceiling=round(ceiling, 3),
                  lift=self.move_lift(max(min(want, cap), low_)))
        if self._also:
            ev['other_hand'] = dict(side=self._also['side'], label=self._also.get('label'), lift_limits=[round(low_, 3), round(high_, 3)])
        # When no grasp plans at that lift, try other lift heights like the oracle's reach()/plan_dock() search
        # (dz 0, +-.08, +-.16, +.26 around the wanted height), then lower ones for side/angled approaches when a
        # wall cabinet caps the lift (st28 cup_02: wanted .687, ceiling .471, no grasp planned at .485).
        lifts = []
        for h in [want + dz for dz in (.08, -.08, .16, -.16, .26)] + [ev['lift'] - .10, ev['lift'] - .20]:
            h = float(np.clip(h, low_, max(cap, low_)))
            if all(abs(h - g) > .03 for g in lifts + [ev['lift']]):
                lifts.append(h)
        s_ = side[0].upper()
        hand_links = [f'gripper_{s_}', f'tip_left_{s_}', f'tip_right_{s_}']
        from curobo._src.geom.types import SceneCfg
        failed = []     # (kind, TCP position) of grasps that closed empty or whose planned descent fell short
        def tried(r):  # noqa: E306
            return any(k == r['source'] and np.linalg.norm(p - r['tcp'][:3, 3]) < .02 for k, p in failed)
        relook = True
        for attempt in range(attempts + 1 + len(lifts) + (CUP_REGRIPS if label in CUP_LABELS else 0)):
            # A lift-search re-plan keeps the last look (points are in the base frame): the head camera rides on the
            # lift, and from lower lifts it saw the st28 cup worse each time (rim radius 3.2 cm -> 4 mm -> lost).
            if relook:
                try:
                    c, surface, obstacles, target_boxes = self.perceive_target(label, c, side, ev)
                    if label in CUP_LABELS and not ev['looks'][-1]['detected'] and 'uncovered' not in ev:
                        # The tucked hand hides the cup from the head camera (it stood right under it): the grasp was then made on a
                        # 252-point scrap (2000-2900 otherwise), rim fitted at 1.2 cm, and a pad wedged inside the cup, which hung
                        # on it at the table (two5r196_1 t4, t6). Back off so the cup comes out in front of the hand; look again.
                        from cross_episode_sim.linearbot.sensor_docking import LinearBotApproach
                        ev['uncovered'] = LinearBotApproach(self).back_out(dist=.15, steps=(.15, .1, .06))
                        if ev['uncovered'].get('backed_m'):
                            c = np.asarray(c, float) + [ev['uncovered']['backed_m'], 0., 0.]
                            c, surface, obstacles, target_boxes = self.perceive_target(label, c, side, ev)
                except RuntimeError as exc:
                    ev['attempts'].append(dict(result=f'perception: {exc}')); break
            relook = True
            pool = [r for r in self.propose(surface, side, ev) if not tried(r)]
            arm = self.planner(side, len(obstacles) + len(target_boxes) + 8)
            arm.planner.update_world(SceneCfg(cuboid=obstacles + target_boxes))
            self._grasp_world, self._approach_world = obstacles, obstacles + target_boxes
            res = None; why = []
            while pool and res is None and len(why) < 12:   # bounded planning effort per look
                # cuRobo takes whichever goal in the set is cheapest: never mix grasp kinds in one set, so the
                # preferred kind (rim, then GraspGen-X, then whole) is used whenever one of its goals is reachable.
                kind = pool[0]['source']
                n = next((i for i, q in enumerate(pool) if q['source'] != kind), len(pool))
                n = min(n, GOALSET)
                batch, pool = pool[:n], pool[n:]
                # fixed goal-set size (the solver's CUDA graph cannot change shape): pad with repeats
                padded = [batch[i % len(batch)]['tcp'] for i in range(GOALSET)]
                res, index = self.plan_grasp(arm, side, padded, hand_links, lift_height)
                if res is None and isinstance(index, tuple):
                    # descent/lift failed for the chosen goal only: try the rest of this kind again
                    why.append(index[0]); bad = index[1] % len(batch)
                    pool = [q for i, q in enumerate(batch) if i != bad] + pool; continue
                if res is None:
                    why.append(index); continue
                index %= len(batch)
                end = self.tool_pose(arm, side, res[1][-1])
                if np.linalg.norm(end - batch[index]['tcp'][:3, 3]) > .01:
                    # cuRobo reported the descent planned but its path ends short (st28 whole grasp: stayed 10 cm up)
                    why.append(f"{batch[index]['source']} descent ends {np.linalg.norm(end - batch[index]['tcp'][:3, 3]):.3f} m short")
                    failed.append((batch[index]['source'], batch[index]['tcp'][:3, 3]))
                    pool = [q for q in batch + pool if not tried(q)]; res = None
            if res is None:
                ev['attempts'].append(dict(result='no reachable grasp', planner=why,
                                           lift=round(float(self.group('lift').joint_pos[0]), 3)))
                if not stepped_back and want > ceiling + .08:
                    # Held low by something over the arms (a wall-cabinet corner 1 cm inside the margin kept the lift 22 cm down and
                    # nothing was in reach, two5r190c1 t3): stand back just far enough for the lift to rise, and look again.
                    stepped_back = True; b_ = self.step_back_for_lift(above, want); ev['stepped_back'] = b_
                    if b_.get('backed_m'):
                        c = np.asarray(c, float) + [b_['backed_m'], 0., 0.]
                        b_['lift'] = round(self.move_lift(float(np.clip(min(want, b_['ceiling']), low_, high_))), 3)
                        continue
                if lifts:   # re-look and re-plan from another lift height (arms still tucked)
                    ev.setdefault('lift_search', []).append(round(self.move_lift(lifts.pop(0)), 3))
                    relook = False; continue
                break
            r = batch[index]
            log = dict(source=r['source'], confidence=round(r['confidence'], 3), planning_failures=why,
                       target_tcp=np.round(r['tcp'][:3, 3], 3).tolist(), approach=np.round(r['tcp'][:3, 2], 2).tolist())
            ev['attempts'].append(log)
            approach, grasp, lift = res
            log['path_start_jump_rad'] = round(float(np.abs(approach[0] - self.group(_side_groups(side)[0]).joint_pos).max()), 3)
            log['path_max_step_rad'] = [round(float(np.abs(np.diff(p_, axis=0)).max()), 3) if p_ is not None and len(p_) > 1 else 0
                                        for p_ in (approach, grasp, lift)]
            log['base_before'] = np.round(self.group('base').joint_pos, 3).tolist()
            self.phase = 'approach'; self.run_path(side, approach, DT)
            log['base_after_approach'] = np.round(self.group('base').joint_pos, 3).tolist()
            log['path_steps'] = [len(approach), len(grasp), 0 if lift is None else len(lift)]
            log['planned_tcp'] = [np.round(self.tool_pose(arm, side, q), 3).tolist() for q in (approach[-1], grasp[0], grasp[-1])]
            log['lift_after_approach'] = round(float(self.group('lift').joint_pos[0]), 3)
            self.phase = 'grasp'; self.run_path(side, grasp, DT)
            log['lift_after_grasp'] = round(float(self.group('lift').joint_pos[0]), 3)
            log['lift_target'] = round(float(self.group('lift').target[0]), 3) if hasattr(self.group('lift'), 'target') else None
            log['base_after_grasp'] = np.round(self.group('base').joint_pos, 3).tolist()
            log['arm_err_after_grasp'] = round(float(np.abs(self.group(_side_groups(side)[0]).joint_pos - grasp[-1]).max()), 3)
            reached = self.tool_pose(arm, side)
            log['reached_tcp'] = np.round(reached, 3).tolist()
            if self.diagnostic is not None:
                log['private'] = self.diagnostic('closing', side)
            grip = GRIP_CLOSED
            if label in CUP_LABELS:
                grip = self.close_gently(side, RIM_HOLD_PRELOAD); log['gentle_cmd'] = round(grip, 4)
                log['gap_closed_m'] = round(self.finger_gap(side), 4)
            else:
                log['gap_closed_m'] = round(self.set_gripper(side, GRIP_CLOSED), 4)
            if self.diagnostic is not None:
                log['private_closed'] = self.diagnostic('closed', side)
            rim_ = self.cup_rim(label, float((ev.get('proposals') or [{}])[-1].get('shape', {}).get('rim_radius', 1.)))
            if label in CUP_LABELS and r['source'] != 'rim' and log['gap_closed_m'] >= .8 * rim_:
                # The whole cup between the pads, not its wall: full squeeze. The gentle command ends 2 mm past the pads; the cup
                # crept that far while the base stood still, the fingers met their command and it dropped (two3r181_1 carry).
                grip = GRIP_CLOSED; log['gap_closed_m'] = round(self.set_gripper(side, grip), 4); log['whole_cup'] = True
            if (label in CUP_LABELS and r['source'] != 'rim' and CUP_WIDE_GAP_M < log['gap_closed_m'] < .8 * rim_ and
                    sum(a.get('result') == 'wide wall pinch' for a in ev['attempts']) < CUP_REGRIPS):
                # The pads rest on the wall's curve: at 35 mm the cup slid out during the carry (soup173b/soup163chain3).
                # Gently closed pads have not sunk into the wall, so the cup stays on the counter when they open.
                log['result'] = 'wide wall pinch'
                failed.append((r['source'], r['tcp'][:3, 3]))
                self.set_gripper(side, GRIP_OPEN); self._retreat(side, arm, obstacles, came_by=approach)
                continue
            if lift is not None:
                self.phase = 'lift'; self.run_path(side, lift, DT, grip=grip)
            gap = self.finger_gap(side)
            log['gap_after_lift_m'] = round(gap, 4)
            seen = self.verify_hold(side, arm, surface, self._support)
            log['hold_check'] = seen
            wedged = gap <= HOLD_GAP_M and seen['left_on_support'] < .35 and seen['points_at_hand'] > 40
            if gap > HOLD_GAP_M or wedged:
                ev['holding'] = True; log['result'] = 'holding'; ev['grip'] = 'wedged' if wedged else 'pads'
                # what a later place needs, all from this pick's own perception and plan (sensor base frame here)
                self._held = dict(side=side, grasp_tcp=np.asarray(r['tcp'], float), surface=surface, support=float(self._support),
                                  source=r['source'])
                rim_r = self.cup_rim(label, float((ev.get('proposals') or [{}])[-1].get('shape', {}).get('rim_radius', 1.)))
                log['rim_radius_m'] = round(rim_r, 3); self._held['rim_r'] = rim_r if label in CUP_LABELS else max(rim_r, .09); self._held['label'] = label
                # only cup-sized vessels: a 0.58 kg bowl (rim r 12 cm) pinched at its rim needs the full squeeze; at
                # ~6 N it slid out during the carry (set-table t12, tree 98)
                # A learned grasp that closed far short of the vessel's width holds its wall, whatever proposed it: 14-29 mm
                # on an 86 mm cup. Treated as a full-width grasp it kept the 20 N squeeze, the pad went through the wall
                # during the carry (2 -> 5.7 mm deep) and the cup hung on it after opening (soup-station t9).
                if r['source'] != 'rim' and label not in CUP_LABELS and gap < WALL_PINCH_MAX_GAP_M:
                    self._held['source'] = 'rim'; log['wall_pinch'] = True   # a bowl by its wall: turn slowly, full squeeze
                elif r['source'] != 'rim' and rim_r <= RIM_RELAX_MAX_R and gap < .8 * rim_r:
                    self._held['source'] = 'rim'; log['wall_pinch'] = True
                # By label, not by the fitted radius alone: a bowl once fitted at 5 cm got the cup's gentle hold and fell
                # (soup-station t3-t4).
                if self._held['source'] == 'rim' and not wedged and rim_r <= RIM_RELAX_MAX_R and label in CUP_LABELS:
                    # A rim pinch held at the full 20 N let the pads sink into a thin cup wall over the carry (finger
                    # travel 12.6 -> 3.5 mm); at the table the inner pad stayed locked in the wall and lifted the cup
                    # after opening (set-table t9, trees 88-92). Hold with a small preload past the pads' current
                    # position instead: ~6 N, and less if they sink further.
                    q = float(self.group(_side_groups(side)[1]).joint_pos[0])
                    hold = min(GRIP_CLOSED, q + RIM_HOLD_PRELOAD)
                    self.set_gripper(side, hold, seconds=.4)
                    log['rim_hold_cmd'] = round(hold, 4); log['gap_held_m'] = round(self.finger_gap(side), 4)
                break
            log['result'] = 'closed empty'
            failed.append((r['source'], r['tcp'][:3, 3]))
            self.set_gripper(side, GRIP_OPEN); self._retreat(side, arm, obstacles, came_by=approach)
            if sum(a.get('result') == 'closed empty' for a in ev['attempts']) >= attempts:
                break   # lift-search re-plans do not add physical grasp attempts
        if ev.get('holding'):
            ev['hold_forward'] = self.hold_forward(self._held, self._grasp_world, self._near_pts)
        ev.update(success=bool(ev.get('holding')), seconds=float(self.d.time - t0))
        return ev

    def not_cup_sized(self, found):
        """Detections without those on something as narrow as a cup (unmeasurable ones stay)."""
        return [f for f in found if not 0. < self.cup_width(f) <= CUP_MAX_WIDTH_M]

    def cup_width(self, f):
        """Observed width of the object a detection is on (0 when it cannot be measured)."""
        try:
            surf, _ = self.object_surface(self._last_scene, np.asarray(f['centre'], float))
            return 2 * float(np.percentile(np.linalg.norm(surf[:, :2] - np.median(surf[:, :2], 0), axis=1), 95))
        except (RuntimeError, ValueError, IndexError):
            return 0.

    @staticmethod
    def cup_rim(label, rim):
        """The fitted rim radius, or a usual cup's when the fit is too small for any cup. Fitted at 1.2 cm on a 4.6 cm rim, a wall
        pinch (29 mm between the pads) passed for the whole cup: full squeeze, full opening, and the cup hung on the inner
        finger at the table (two5r196_1 t6)."""
        return CUP_USUAL_RIM_R if label in CUP_LABELS and rim < CUP_MIN_RIM_R else rim

    def hold_forward(self, held, world, near):
        """After a pick: the arm straight ahead on its own side with the object level and higher (user, 2026-12-24). Left as the
        grasp ended it bent inward: the object hung in the middle, hid the counter from the head camera and tipped the cup the
        other hand was after (two3r190c1 t4). Turns the grasp about the vertical only; the object's own points are kept 2.5 cm
        off what was seen. The arm stays as it is when no such pose plans."""
        from scipy.spatial import cKDTree
        side = held['side']; sgn = 1. if side == 'left' else -1.; log = dict(moved=False, tried=0); t0 = float(self.d.time)
        arm = self.planner(side, len(world) + 8)
        T = self.tool_frame(side, self.group(_side_groups(side)[0]).joint_pos)   # the hand now, from the encoders
        g = np.asarray(held['grasp_tcp'], float); surf = np.asarray(held['surface'], float)
        pts = np.r_[surf, np.c_[surf[:, :2], np.full(len(surf), held['support'])]]
        local = (pts - g[:3, 3]) @ g[:3, :3]; local = local[::max(1, len(local) // 400)]
        now = local @ T[:3, :3].T + T[:3, 3]; c = (now.min(0) + now.max(0)) / 2
        log['object_from'] = np.round(c, 3).tolist()
        tree = cKDTree(near) if len(near) else None
        gap0 = float(tree.query(now)[0].min()) if tree is not None else 1.
        # Swing the shoulder until the arm points ahead and leave the wrist: the wrist joint is the slow one (0.12 rad/s; turning
        # the hand in place took 10 s, the shoulder swing 2-3 s). A little further out when the object still hangs in the middle.
        q1 = float(self.group(_side_groups(side)[0]).joint_pos[0]); sid1 = self.m.joint(f'robot_0/joint1_{side[0].upper()}')
        from cross_episode_sim.linearbot.sensor_docking import NAV_FROM_BODY
        b = self.m.body('robot_0/base').id; B = np.eye(4); B[:3, :3] = self.d.xmat[b].reshape(3, 3); B[:3, 3] = self.d.xpos[b]
        pivot = (NAV_FROM_BODY @ np.linalg.inv(B) @ np.r_[self.d.xanchor[sid1.id], 1.])[:3]
        turn = math.copysign(1., float((NAV_FROM_BODY[:3, :3] @ B[:3, :3].T @ self.d.xaxis[sid1.id])[2]))
        # A cup held by its wall slides slowly outward in the hand while the base turns. With the fingers closing along that
        # direction the inner one wedged into the wall (12 deg: 8 -> 144 N over a carry, 30 deg: 46 N); from 50 deg on the wall slid
        # along the pads and no force built up (four carries). So spin the hand about the vertical until the closing axis is 60 deg off.
        axis = (NAV_FROM_BODY @ [0., 0., 0., 1.])[:2]; wall = held.get('source') == 'rim' and held.get('label') in CUP_LABELS
        for spin, up, out, x in itertools.product((1, -1, 0) if wall else (0,), (.08, .05, .03), (0., .15, .3), (.50, .44)):
            yaw = turn * -q1 + sgn * out
            Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0.], [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
            goal = np.eye(4); goal[:3, :3] = Rz @ T[:3, :3]; goal[:3, 3] = pivot + Rz @ (T[:3, 3] - pivot) + [0., 0., up]
            o = local @ goal[:3, :3].T + goal[:3, 3]; oc = (o.min(0) + o.max(0)) / 2
            if sgn * oc[1] < HOLD_SIDE_Y_M:
                continue
            goal[0, 3] += float(np.clip(oc[0], x - .06, x)) - oc[0]; oc[0] = float(np.clip(oc[0], x - .06, x))
            if wall:
                jaw = math.atan2(goal[1, 1], goal[0, 1]) - math.atan2(oc[1] - axis[1], oc[0] - axis[0])
                jaw = (jaw + math.pi / 2) % math.pi - math.pi / 2   # closing axis from the outward direction, -90..90 deg
                if spin:
                    if abs(jaw) >= CUP_JAW_OFF_RAD:
                        spin_by = 0.
                    else:
                        spin_by = spin * math.copysign(1., jaw) * CUP_JAW_OFF_RAD - jaw   # the short way first, then the other
                    Rs = np.array([[math.cos(spin_by), -math.sin(spin_by), 0.], [math.sin(spin_by), math.cos(spin_by), 0.], [0., 0., 1.]])
                    goal[:3, :3] = Rs @ goal[:3, :3]; o = local @ goal[:3, :3].T + goal[:3, 3]; oc = (o.min(0) + o.max(0)) / 2; jaw += spin_by
                log['jaw_off_deg'] = round(math.degrees(jaw), 1)
            log['tried'] += 1
            try:
                raw = np.asarray(self.plan(arm, side, goal, world))
            except RuntimeError as exc:
                log['last_failure'] = str(exc)[-80:]; continue
            k = raw[np.linspace(0, len(raw) - 1, min(len(raw), 25)).astype(int)]
            if tree is not None:
                gaps = [float(tree.query(local @ P[:3, :3].T + P[:3, 3])[0].min()) for P in (self.tool_frame(side, q) for q in k)]
                if min(gaps[1:]) < min(.025, gap0 - .003):
                    log['last_failure'] = f'object {min(gaps):.3f} m from what was seen'; continue
            path = np.column_stack([np.interp(np.arange(0, (len(raw) - 1) * arm.dt + DT - 1e-9, DT), np.arange(len(raw)) * arm.dt, raw[:, j])
                                    for j in range(raw.shape[1])])
            if self.self_mesh_clearance(side, (path,)) < SELF_MESH_CLEARANCE_M:
                log['last_failure'] = 'self contact'; continue
            self.phase = 'hold_forward'; self.run_path(side, path, DT)
            log.update(moved=True, object_to=np.round(oc, 3).tolist(), shoulder_rad=[round(q1, 2), round(float(raw[-1][0]), 2)], yaw_deg=round(math.degrees(yaw), 1),
                       grip_gap_m=round(self.finger_gap(side), 4), seconds=round(float(self.d.time) - t0, 2))
            return log
        return log

    def set_grippers(self, value, seconds=1.2):
        """Close/open both hands together (two-arm loads must not be pinched one side at a time)."""
        start = {g: float(self.group(g).target[0]) for g in ('gripper', 'left_gripper')}
        n = max(2, round(.4 / DT))
        for u in np.linspace(0, 1, n)[1:]:
            self.tick(**{g: [s0 + (value - s0) * u] for g, s0 in start.items()})
        still = 0
        for _ in range(round(seconds / DT)):
            self.tick()
            v = max(np.abs(self.group(g).joint_vel).max() for g in start)
            still = still + 1 if v < .002 else 0
            if still >= 5:
                break
        return {side: self.finger_gap(side) for side in ('right', 'left')}

    @staticmethod
    def rim_fit(surface):
        """Vessel rim from the observed top ring: circle centre, wall mid radius, inner/outer wall radii, top height.

        A trimmed least-squares circle, not the ring's median: v8's wrist cameras see only the far arc of a pot's rim,
        which pulled the median centre 5 cm away and put both pinches on the wall's inner edge (wp21: median centre
        x 0.558 r 0.088; circle and head-only ring x 0.500-0.507 r 0.103-0.104).
        """
        top = float(np.percentile(surface[:, 2], 98))
        ring = surface[surface[:, 2] > top - .012]
        xy = ring[:, :2]; sel = np.ones(len(xy), bool)
        for _ in range(4):
            A = np.c_[2 * xy[sel], np.ones(sel.sum())]
            (cx, cy, k), *_ = np.linalg.lstsq(A, (xy[sel] ** 2).sum(1), rcond=None)
            radius = float(np.sqrt(max(k + cx * cx + cy * cy, 1e-6)))
            res = np.abs(np.linalg.norm(xy - (cx, cy), axis=1) - radius)
            sel = res < max(.015, np.percentile(res, 60))
        centre = np.array([cx, cy])
        r = np.linalg.norm(xy - centre, axis=1); r = r[np.abs(r - radius) < .03]
        inner, outer = (float(v) for v in np.percentile(r, [5, 95]))
        return dict(centre=centre, radius=(inner + outer) / 2, inner=inner, outer=outer, top=top)

    def rim_pair(self, surface, side, spread_deg, fit=None):
        """Rim pinch TCPs for one hand of a two-arm vessel grasp: the rim point on that hand's side (sensor y)."""
        fit = fit or self.rim_fit(surface)
        top, centre, radius = fit['top'], fit['centre'], fit['radius']
        base = np.pi / 2 if side == 'left' else -np.pi / 2
        out = []
        for d in spread_deg:
            u = np.array([np.cos(base + np.radians(d)), np.sin(base + np.radians(d)), 0.])
            # negative tilt leans the wrist outward (approach toward the vessel centre): v8 small pots, see below
            for tilt in (0, 20, -15, -20, -30, -40):
                t = np.radians(tilt)
                a = np.array([0, 0, -1.]) * np.cos(t) + u * np.sin(t)
                T = _frame(a, u); T[:3, 3] = np.r_[centre + radius * u[:2], top - .025]
                # with its 180-degree roll twin (same pinch): the planner then takes the shorter wrist roll; the wrist
                # turns at <= 0.12 rad/s, so a 2 rad roll alone took 17 s (wp21)
                out += [dict(tcp=T, confidence=1., source='rim2', spread=d, tilt=tilt, roll=0),
                        dict(tcp=T @ np.diag([-1., -1., 1., 1.]), confidence=1., source='rim2', spread=d, tilt=tilt, roll=180)]
        # The v8 hand is not symmetric about its TCP (gripper body + D405 on one side): on a small pot (r 8.8 cm) the
        # two hands met at the rim (wp21, -4 mm). Keep the poses whose hand (box corners) does not cross the vessel's
        # centre line; if none do, the more outward half. With only 30-40 deg leans the right arm reached no approach.
        pts = self.hand_points(side)
        inward = [float(((r['tcp'][:3, :3] @ pts.T).T[:, 1] + r['tcp'][1, 3]).max() - centre[1]) if side == 'right'
                  else float(centre[1] - ((r['tcp'][:3, :3] @ pts.T).T[:, 1] + r['tcp'][1, 3]).min()) for r in out]
        order = np.argsort(inward, kind='stable')   # most outward first; planned in goal-set batches (pick_both)
        keep = [out[i] for i in order if inward[i] < .003]   # corner boxes are conservative; arms_clearance decides
        if not keep:
            keep = [out[i] for i in order[:max(1, len(out) // 2)]]
        return keep, dict(top_z=round(top, 3), rim_radius=round(radius, 3), centre=np.round(centre, 3).tolist(),
                          hand_inward_m=round(float(min(inward)), 3), kept=len(keep), of=len(out))

    def hand_points(self, side):
        """Corners of the hand's collision geometry (gripper subtree: body, fingers, wrist camera) in the TCP frame at
        the current finger reading, from the robot's own model."""
        if not hasattr(self, '_hand_points'):
            self._hand_points = {}
        m = self.m; s_ = 'R' if side == 'right' else 'L'
        fingers = tuple(round(float(self.d.qpos[m.joint(f'robot_0/joint{j}_{s_}').qposadr[0]]), 3) for j in (7, 8))
        if (side, fingers) not in self._hand_points:
            x = mujoco.MjData(m); x.qpos[:] = self.d.qpos
            mujoco.mj_kinematics(m, x)
            g0 = m.body(f'robot_0/gripper_{s_}').id
            site = m.site(f'robot_0/grasp_site_{s_}').id
            P, R = x.site_xpos[site], x.site_xmat[site].reshape(3, 3)
            pts = []
            for g in range(m.ngeom):
                b = m.geom_bodyid[g]
                while b > 0 and b != g0:
                    b = m.body_parentid[b]
                if b != g0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                c, Rg = x.geom_xpos[g], x.geom_xmat[g].reshape(3, 3)
                lo, hi = m.geom_aabb[g, :3] - m.geom_aabb[g, 3:], m.geom_aabb[g, :3] + m.geom_aabb[g, 3:]
                for corner in np.array(np.meshgrid(*zip(lo, hi))).T.reshape(-1, 3):
                    pts.append(R.T @ (c + Rg @ corner - P))
            self._hand_points[side, fingers] = np.array(pts)
        return self._hand_points[side, fingers]

    def arms_clearance(self, q_right, q_left):
        """Closest distance between the two arms (robot's own collision model, both joint sets given)."""
        tmp = mujoco.MjData(self.m); tmp.qpos[:] = self.d.qpos
        for side, q in (('R', q_right), ('L', q_left)):
            for j in range(6):
                tmp.qpos[self.m.joint(f'robot_0/joint{j + 1}_{side}').qposadr[0]] = q[j]
        mujoco.mj_kinematics(self.m, tmp); mujoco.mj_collision(self.m, tmp)
        best, pair = 1., None
        for g1 in self._arm_geoms('R'):
            for g2 in self._arm_geoms('L'):
                dist = mujoco.mj_geomDistance(self.m, tmp, g1, g2, .2, None)
                if dist < best:
                    best, pair = dist, (g1, g2)
        self._arms_pair = tuple(self.m.body(self.m.geom_bodyid[g]).name.split('/')[-1] for g in pair) if pair else None
        return float(best)

    def dual_rim_paths(self, chosen, obstacles, target_boxes, ev):
        """Both arms to `chosen` rim poses as one 12-DoF plan: approach 10 cm above (world z), then descend with
        the hands exempt near the target. Returns (approach, descent) 12-D paths on a common clock, or None."""
        from cross_episode_sim.linearbot.sensor_dual import DualArmPlanner, common_clock
        d = ev.setdefault('dual', {})
        t0 = time.time()
        try:
            dp = DualArmPlanner(self, len(obstacles) + len(target_boxes) + 8)
            q = np.r_[self.group('arm').joint_pos, self.group('left_arm').joint_pos]
            aR, aL = chosen['right'].copy(), chosen['left'].copy(); aR[2, 3] += .10; aL[2, 3] += .10
            A, dt = dp.plan(q, aR, aL, obstacles + target_boxes)
        except (RuntimeError, ValueError) as exc:
            d.update(failed='approach: ' + str(exc)[-120:], wall_s=round(time.time() - t0, 1)); return None
        A = common_clock(self, A, dt, DT)
        # descent: the pot's own boxes are left out of the world. Hands inflated first (the fold padding alone let
        # arm_link4_R meet tip_right_L, wp22 pot_01), then the approach planner as is; MuJoCo meshes decide.
        tries = d.setdefault('descent', [])
        for pads in ('hands', 'tucked'):
            try:
                planner = dp if pads == 'tucked' else DualArmPlanner(self, len(obstacles) + len(target_boxes) + 8, pads=pads)
                D, _ = planner.plan(A[-1], chosen['right'], chosen['left'], obstacles)
            except (RuntimeError, ValueError) as exc:
                tries.append(dict(pads=pads, failed=str(exc)[-80:])); continue
            D = common_clock(self, D, dt, DT)
            clr, where = self.arms_path_clearance({'right': (A[:, :6], D[:, :6]), 'left': (A[:, 6:], D[:, 6:])})
            tries.append(dict(pads=pads, clearance_m=round(clr, 3), where=where))
            if clr >= .005:
                d.update(clearance_m=round(clr, 3), where=where, pads=pads, approach_s=round(len(A) * DT, 2),
                         descent_s=round(len(D) * DT, 2), wall_s=round(time.time() - t0, 1))
                return A, D
        d.update(failed='no dual descent keeps the arms 5 mm apart (MuJoCo meshes)', wall_s=round(time.time() - t0, 1))
        return None

    def arms_path_clearance(self, plans, samples=12, sequential=False):
        """Closest the two arms come on their approach and descent: together (synchronised by fraction), or
        sequential (the right arm all the way to the rim while the left waits, then the left beside it)."""
        best, where = 1., None
        def at(side, path, t):   # the arm's command at time t, as run_paths retimes and interpolates it
            seg = np.max(np.abs(np.diff(path, axis=0)) / self.joint_speed_limits(side), axis=1) if len(path) > 1 else np.zeros(0)
            times = np.r_[0., np.cumsum(np.maximum(seg, DT))]
            return np.array([np.interp(t * times[-1], times, path[:, j]) for j in range(path.shape[1])]), times[-1]
        for phase in (0, 1):
            pr, pl = np.asarray(plans['right'][phase]), np.asarray(plans['left'][phase])
            end = max(at('right', pr, 1.)[1], at('left', pl, 1.)[1])
            for f in np.linspace(0, 1, samples * 2):
                if sequential:
                    q_r, q_l = at('right', pr, f)[0], at('left', pl, f)[0]
                else:   # common clock: the shorter path has already arrived
                    q_r = at('right', pr, min(1., f * end / at('right', pr, 1.)[1]))[0]
                    q_l = at('left', pl, min(1., f * end / at('left', pl, 1.)[1]))[0]
                pairs = ((q_r, np.asarray(plans['left'][0])[0]), (np.asarray(plans['right'][1])[-1], q_l)) if sequential else ((q_r, q_l),)
                for a, b in pairs:
                    dist = self.arms_clearance(a, b)
                    if dist < best:
                        best, where = dist, (('approach', 'descent')[phase], round(float(f), 2), self._arms_pair)
        return best, where

    def _arm_geoms(self, s_):
        out = []
        for b in range(self.m.nbody):
            n = self.m.body(b).name
            if n.startswith('robot_0/') and n.endswith(f'_{s_}') and any(k in n for k in ('arm_link', 'gripper', 'tip_')):
                out += [g for g in range(self.m.body_geomadr[b], self.m.body_geomadr[b] + self.m.body_geomnum[b])
                        if self.m.geom_contype[g] or self.m.geom_conaffinity[g]]
        return out

    def pick_both(self, label, lift_by=.10):
        """Two-arm vessel pick (pot): pinch the rim on both sides, close together, raise the mast.

        As LinearBot's qualified oracle pot transfer: both hands on the rim across the robot's lateral axis; the load
        rises with the lift, so the two grips stay level with each other.
        """
        t0 = float(self.d.time); ev = dict(skill='pick_both', label=label, start_s=t0, arms=[])
        self.events.append(ev)
        found, _, _ = self.locate(label)
        if not found:
            ev.update(success=False, reason=f'no {label} found in the head view'); return ev
        # the base was docked facing the intended object: take the detection most straight ahead and nearest (the
        # best-scoring 'pot' was the neighbouring pot 0.33 m to the side, wp21)
        target = min(found, key=lambda f: (np.hypot(f['centre'][0], 2 * f['centre'][1]), -f['score']))
        c = target['centre']
        try:
            surf0, _ = self.object_surface(self._last_scene, c)
            top = float(np.percentile(surf0[:, 2], 98))
        except RuntimeError:
            top = float(np.percentile(target['points'][:, 2], 95))
        ceiling = self.lift_ceiling(self._last_scene)
        # Shoulders just above the rim (the oracle's vessel transfers keep the mast at 0.49): both hands then reach the
        # rim's sides; at the single-pick height (shoulder 0.30 m over the top) only one hand could (wp21).
        want = max(LINEARBOT_VESSEL_LIFT, top + .05 - self.geo['shoulder'][2])
        ev.update(lift_wanted=round(want, 3), lift_ceiling=round(ceiling, 3),
                  lift=self.move_lift(min(want, max(ceiling, float(self.group('lift').joint_pos[0])))))
        from curobo._src.geom.types import SceneCfg
        grasps = {}
        # one look with the head and both wrist cameras before either arm moves (a later look sees the first hand
        # over the rim and the rim fit drifts: wp21 left radius 0.084 vs 0.103)
        c, surface, obstacles, target_boxes = self.perceive_target(label, c, 'right', ev, keys=(self.HEAD, 'wrist', 'wrist_left'))
        # The wall needs no full opening: fully open, each v8 hand's inner finger carriage reached past the pot's
        # centre and the two hands met (wp21, -4 mm). Open each finger to half the observed wall (inner to outer rim
        # radius; wp21 1.5 cm) plus 3 cm: the old robot's full opening closed on 3 cm of pot (contact geometry is
        # thicker than the seen wall), and a fixed 2 cm put the outer pad on the wall top. Plan at that opening.
        fit = self.rim_fit(surface)
        s_open = float(np.clip((fit['outer'] - fit['inner']) / 2 + .03, -RIM_PAIR_OPEN, -GRIP_OPEN))
        ev['rim_fit'] = dict(centre=np.round(fit['centre'], 3).tolist(), **{k: round(fit[k], 3) for k in ('radius', 'inner', 'outer', 'top')},
                             finger_open_m=round(s_open, 3))
        self.set_grippers(-s_open)
        arms = {}; chosen = {}
        def plan_side(side, other_q=None, spreads=(0, 15, -15, 30, -30)):
            """Rim grasp plan for one hand; returns (plan, log) or (None, log)."""
            pool, shape = self.rim_pair(surface, side, spreads, fit)
            s_ = side[0].upper()
            arm = arms[side] = self.planner(side, len(obstacles) + len(target_boxes) + 8, other_q)
            self._grasp_world, self._approach_world = obstacles, obstacles + target_boxes
            log = dict(side=side, shape=shape, other_at_rim=other_q is not None)
            if other_q is not None:   # diagnostic: real mesh gap between the parked arm and this arm's start posture
                q_here = self.group(_side_groups(side)[0]).joint_pos
                log['start_mesh_gap_m'] = round(self.arms_clearance(other_q, q_here) if side == 'left' else self.arms_clearance(q_here, other_q), 3)
                log['start_mesh_pair'] = self._arms_pair
            # one goal set holds GOALSET poses; the most outward batch first (capping the pool at one batch kept
            # only far-leaning poses the left arm could not reach, wp21)
            for first in range(0, len(pool), GOALSET):
                batch = pool[first:first + GOALSET]
                padded = [batch[i % len(batch)]['tcp'] for i in range(GOALSET)]
                res, index = self.plan_grasp(arm, side, padded, [f'gripper_{s_}', f'tip_left_{s_}', f'tip_right_{s_}'], lift_by)
                if res is not None:
                    index = first + index % len(batch)
                    chosen[side] = np.asarray(pool[index]['tcp'], float)
                    log.update(target_tcp=np.round(pool[index]['tcp'][:3, 3], 3).tolist(),
                               pose={k: pool[index][k] for k in ('spread', 'tilt', 'roll')})
                    return res, log
            log['result'] = f"no reachable rim grasp: {index[0] if isinstance(index, tuple) else index}"
            return None, log

        # Together when the two paths (each planned with the other hand tucked) stay apart; otherwise the right hand
        # first and the left planned around the right arm already at the rim (wp21: simultaneous approaches met
        # 82-100% of the way in, three plans running; planned alone, the left then ran into the parked right hand).
        # Planning is deterministic: a retry drops the right hand's last rim spread so the pair really changes (wp22:
        # three identical retries touched at the same place).
        spreads, tried = (0, 15, -15, 30, -30), []
        dual = None
        for attempt in range(3):
            plans, logs = {}, []
            for side in ('right', 'left'):
                plans[side], log = plan_side(side, spreads=tuple(d for d in spreads if d not in tried) if side == 'right' else spreads)
                logs.append(log)
                if side == 'right' and plans[side] is not None:
                    # the left hand at the mirror of the right's rim point first: the old robot's passing pot grasps
                    # were mirror pairs; a diagonal pair (right near side, left far side) crossed the arms (wp21)
                    mirror, log = plan_side('left', spreads=(-log['pose']['spread'],)); logs.append(log)
                    if mirror is not None:
                        plans['left'] = mirror
                        break
                if plans[side] is None:
                    ev['arms'] = logs; ev.update(success=False, reason=f"{side} hand: {log['result'][len('no reachable rim grasp: '):]}")
                    return ev
            clearance, where = self.arms_path_clearance(plans)
            ev.setdefault('arms_clearance_tries', []).append(dict(m=round(clearance, 3), where=where, sequential=False))
            sequential = False
            if clearance < .005 and 'right' in chosen and 'left' in chosen:
                # the pair as planned arm by arm would touch: plan both arms as one 12-DoF problem to the same rim
                # poses, so the planner keeps them apart (wp21 pot_02)
                dual = self.dual_rim_paths(chosen, obstacles, target_boxes, ev)
                if dual is not None:
                    ev['arms'] = logs
                    break
            if clearance < .005:
                left, log = plan_side('left', other_q=np.asarray(plans['right'][1])[-1]); logs.append(log)
                if left is not None:
                    plans['left'], sequential = left, True
                    clearance, where = self.arms_path_clearance(plans, sequential=True)
                    ev['arms_clearance_tries'].append(dict(m=round(clearance, 3), where=where, sequential=True))
            ev['arms'] = logs
            if clearance >= .005:
                break
            tried.append(logs[0]['pose']['spread'])
            if len(tried) == len(spreads):
                break
        if dual is not None:
            # one 12-DoF plan on one clock: both arms move together exactly as planned
            ev['arms_clearance_m'] = ev['dual']['clearance_m']; ev['arms_sequential'] = False
            for phase, P in (('approach_both', dual[0]), ('grasp_both', dual[1])):
                self.phase = phase; self.run_paths({'right': P[:, :6], 'left': P[:, 6:]}, DT)
        else:
            ev['arms_clearance_m'] = round(clearance, 3)
            if clearance < .005:
                ev.update(success=False, reason=f'the two arms would touch ({clearance:.3f} m, {where})'); return ev
            # each path was planned with the other hand tucked; the arms stay >= 5 mm apart in the chosen order
            ev['arms_sequential'] = sequential
            order = (('right',), ('left',)) if sequential else (('right', 'left'),)
            for sides in order:
                self.phase = 'approach_both'; self.run_paths({side: plans[side][0] for side in sides}, DT)
                self.phase = 'grasp_both'; self.run_paths({side: plans[side][1] for side in sides}, DT)
        gaps = self.set_grippers(GRIP_CLOSED)
        ev['gap_closed_m'] = {k: round(v, 4) for k, v in gaps.items()}
        ev['reached_tcp'] = {side: np.round(self.tool_pose(arms[side], side), 3).tolist() for side in plans}
        if self.diagnostic is not None:   # test harness hook (private scoring only); never read by the skill
            ev['private'] = {side: dict(self.diagnostic('closing', side), **self.diagnostic('closed', side)) for side in plans}
        lift0 = float(self.group('lift').joint_pos[0])
        self.move_lift(lift0 + lift_by, speed=.1)
        gaps = {side: self.finger_gap(side) for side in ('right', 'left')}
        ev['gap_after_lift_m'] = {k: round(v, 4) for k, v in gaps.items()}
        ev['hold_check'] = self.verify_hold('right', self.planner('right', 8), surface, self._support)
        ev['holding'] = all(g > HOLD_GAP_M for g in gaps.values())
        ev.update(success=bool(ev['holding']), seconds=float(self.d.time - t0))
        return ev

    def arm_home(self, side, tol=.15):
        return bool(np.abs(self.group(_side_groups(side)[0]).joint_pos).max() < tol)

    def _retreat(self, side, arm, obstacles, came_by=None):
        """Fold the arm home; True when it got there. A back-out (planned with the hand's collision off) can end with the hand
        against the robot itself: no plan starts there, and the arm stayed out through the next drive and pick (soup-station
        t9-t11). Then go back over the pre-insertion pose and out along `came_by`, the free path the hand came in on."""
        g = _side_groups(side)[0]
        for retrace in (False, True):
            try:
                if retrace:
                    if came_by is None or not len(came_by):
                        break
                    q = np.asarray(self.group(g).joint_pos, float); n = max(3, int(np.abs(came_by[-1] - q).max() / .02))
                    self.phase = 'retreat_retrace'
                    self.run_path(side, q + (came_by[-1] - q) * np.linspace(0, 1, n)[:, None], DT)
                    self.run_path(side, np.asarray(came_by)[::-1], DT)
                path = arm.plan_joints(self.group(g).joint_pos, np.zeros(6))
                self.phase = 'retreat'; self.run_path(side, path, arm.dt)
                break
            except RuntimeError as exc:
                self.tracking.append(dict(phase='retreat', t=round(float(self.d.time), 2), failed=str(exc)[-100:]))
        return self.arm_home(side)

    def save_video(self, path, fps=5):
        import imageio
        if self.video:
            imageio.mimwrite(str(path), self.video, fps=fps)

    def close(self):
        self.sensors.close(); self._vr.close()
