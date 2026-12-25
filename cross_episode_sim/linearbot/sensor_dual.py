"""Joint two-arm planning for LinearBot (2026-12-23, step 4 of the sensor port).

Both YAM arms as one 12-DoF cuRobo problem with two tool frames (right and left TCP), so the planner keeps the arms
apart itself. Planning each arm alone and checking the pair afterwards let the right fingertip meet the left arm's
link5 on the way down to a pot rim (wp21 pot_02: clearance 0.0 at 43% of the descent) and no retry found a pair.
The lift stays fixed at its reading (as for one arm); the base is the sensor frame's origin.
"""
import xml.etree.ElementTree as ET
from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from cross_episode_sim.linearbot.sensor_arm import BASE_JOINTS
from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET, LINEARBOT_LEFT, LINEARBOT_RIGHT

TOOLS = ('task_tcp', 'task_tcp_L')
HAND = ('gripper_{s}', 'tip_left_{s}', 'tip_right_{s}')


def dual_profile():
    return replace(LINEARBOT_RIGHT, name='linearbot_dual', arm_joints=LINEARBOT_RIGHT.arm_joints + LINEARBOT_LEFT.arm_joints,
                   arm_actuators=LINEARBOT_RIGHT.arm_actuators + LINEARBOT_LEFT.arm_actuators,
                   torso_joints=(), torso_actuators=(), travel_posture=(0.,) * 12)


def _moving(model, kin):
    roots = [model.joint('robot_0/' + p.arm_joints[0]).bodyid for p in (LINEARBOT_RIGHT, LINEARBOT_LEFT)]
    out = {}
    for link in kin['collision_spheres']:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot_0/' + link)
        hit = False
        while b > 0:
            if b in roots:
                hit = True; break
            b = model.body_parentid[b]
        out[link] = hit
    return out


def dual_calibration(model, data, output, collision_resolution=.025, pads='tucked'):
    from cross_episode_sim.robot.arm_model import export_arm_model
    local = mujoco.MjData(model)
    for j in range(model.njnt):
        name = model.joint(j).name or ''
        if name.startswith('robot_0/') and name not in BASE_JOINTS:
            adr = model.jnt_qposadr[j]; local.qpos[adr] = data.qpos[adr]
    mujoco.mj_kinematics(model, local)
    kin = export_arm_model(model, local, dual_profile(), output, collision_resolution=collision_resolution)
    tree = ET.parse(kin['urdf_path']); root = tree.getroot()
    for joint in root.findall('joint'):
        if joint.find('child').get('link') == 'base':
            joint.find('origin').set('xyz', '0 0 0.127')
            joint.find('origin').set('rpy', f'0 0 {LINEARBOT_FRONT_YAW_OFFSET}')
    # the left TCP as a second tool frame
    sid = model.site('robot_0/' + LINEARBOT_LEFT.tcp_site).id
    parent = model.body(int(model.site_bodyid[sid])).name[len('robot_0/'):].replace('/', '_')
    ET.SubElement(root, 'link', name=TOOLS[1])
    el = ET.SubElement(root, 'joint', name='task_tcp_L_fixed', type='fixed')
    ET.SubElement(el, 'parent', link=parent); ET.SubElement(el, 'child', link=TOOLS[1])
    ET.SubElement(el, 'origin', xyz=' '.join(map(str, model.site_pos[sid])),
                  rpy=' '.join(map(str, Rotation.from_quat(model.site_quat[sid], scalar_first=True).as_euler('xyz'))))
    tree.write(kin['urdf_path'])
    kin['tool_frames'] = list(TOOLS)
    move = _moving(model, kin)
    # merge the spheres of large rigid links (as sensor_arm.coarsen_rigid, rigid = moves with neither arm)
    for link, spheres in kin['collision_spheres'].items():
        if move[link] or len(spheres) <= 200:
            continue
        c = np.array([s['center'] for s in spheres]); r = np.array([s['radius'] for s in spheres])
        groups = {}
        for i, key in enumerate(map(tuple, np.floor(c / .12).astype(int))):
            groups.setdefault(key, []).append(i)
        kin['collision_spheres'][link] = [{'center': c[idx].mean(0).tolist(),
                                           'radius': float((np.linalg.norm(c[idx] - c[idx].mean(0), axis=1) + r[idx]).max())}
                                          for idx in groups.values()]
    # self collision: rigid-rigid pairs ignored; arm pairs that overlap in the tucked posture get a negative padding
    # (as sensor_arm.ignore_rigid_and_tucked) -- right-vs-left arm pairs stay checked
    spheres, ignore = kin['collision_spheres'], kin['self_collision_ignore']
    pad = kin.setdefault('self_collision_buffer', {})
    tuck = mujoco.MjData(model); tuck.qpos[:] = local.qpos
    for p in (LINEARBOT_RIGHT, LINEARBOT_LEFT):
        for name in p.arm_joints:
            tuck.qpos[model.joint('robot_0/' + name).qposadr[0]] = 0.
    mujoco.mj_kinematics(model, tuck)
    world = {}
    for link in spheres:
        b = model.body('robot_0/' + link).id; R = tuck.xmat[b].reshape(3, 3)
        world[link] = [(tuck.xpos[b] + R @ np.array(s['center']), s['radius']) for s in spheres[link]]
    def gap(a, b):  # noqa: E306
        return min(np.linalg.norm(pa - pb) - ra - rb - pad.get(a, 0.) - pad.get(b, 0.) for pa, ra in world[a] for pb, rb in world[b])
    names = list(spheres); overlaps = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if b in ignore.get(a, []) or a in ignore.get(b, []):
                continue
            if not move[a] and not move[b]:
                ignore.setdefault(a, []).append(b); continue
            if move[a] and move[b]:
                g = gap(a, b)
                if g < 0:
                    overlaps.append((a, b, g))
    for a, b, g in overlaps:
        for link in (a, b):
            cap = min(r for _, r in world[link]) - .003
            pad[link] = -float(min(cap, max(-pad.get(link, 0.), -g / 2 + .003)))
    for a, b, _ in overlaps:
        if gap(a, b) < 0:
            ignore.setdefault(a, []).append(b)
    # the export ignores every gripper_* pair (one arm's gripper linkage); the two hands must stay checked
    for a, b in (('gripper_R', 'gripper_L'), ('gripper_L', 'gripper_R')):
        if b in ignore.get(a, []):
            ignore[a].remove(b)
    if pads == 'hands':
        # cuRobo pads per link, so the fold's -2.1 cm on arm_link4 also let it sink into the OTHER hand (wp22 pot_01:
        # arm_link4_R met tip_right_L, MuJoCo mesh distance 0). Inflate the hands (up to 2.5 cm) instead, as far as the
        # tucked posture stays free against every link they are checked with. (Zero padding everywhere made the rim
        # pose itself collide: wp21 pot_02 'no result', tree 64.)
        for s in 'RL':
            for h in HAND:
                link = h.format(s=s)
                if link not in spheres:
                    continue
                room = min([gap(link, b) for b in names if b != link and move[b]
                            and b not in ignore.get(link, []) and link not in ignore.get(b, [])] + [.025])
                if room > 0:
                    pad[link] = pad.get(link, 0.) + float(min(.025, room - .002))
    # the payload link hangs off the right TCP; ignore its contact with both hands
    kin['self_collision_ignore']['attached_object_right'] = [n for n in spheres if any(n == h.format(s=s) for h in HAND for s in 'RL')]
    return kin


class DualArmPlanner:
    """12-DoF planner (right joints then left joints); goals are base-frame 4x4 TCP poses for both hands."""

    def __init__(self, skills, capacity, pads='tucked'):
        from cross_episode_sim.robot.arm_planner import RobotArmPlanner
        kin = dual_calibration(skills.m, skills.d, skills.out / f'planner_dual_{pads}', pads=pads)
        self.pads = {k: round(v, 3) for k, v in kin['self_collision_buffer'].items()}
        self.arm = RobotArmPlanner(None, {}, kinematics=kin, collision_cache={'cuboid': capacity, 'mesh': 2},
                                   activation_distance=.01, max_goalset=1)
        self.names = self.arm.names
        self.hand_links = [h.format(s=s) for s in 'RL' for h in HAND]

    def plan(self, q12, T_right, T_left, world, exempt_hands=False):
        import torch
        from curobo._src.geom.types import SceneCfg
        from curobo.types import GoalToolPose, JointState, Pose
        p = self.arm.planner
        p.update_world(SceneCfg(cuboid=world))
        poses = {}
        for frame, T in zip(TOOLS, (T_right, T_left)):
            poses[frame] = Pose(position=torch.tensor([T[:3, 3]], device='cuda', dtype=torch.float32),
                                quaternion=torch.tensor([Rotation.from_matrix(T[:3, :3]).as_quat(scalar_first=True)],
                                                        device='cuda', dtype=torch.float32), name=frame)
        goal = GoalToolPose.from_poses(poses, ordered_tool_frames=list(TOOLS), num_goalset=1)
        state = JointState.from_position(torch.tensor([np.asarray(q12, float)], device='cuda', dtype=torch.float32), joint_names=self.names)
        if exempt_hands:
            p.disable_link_collision(self.hand_links)
        try:
            res = p.plan_pose(goal, state, max_attempts=5)
        finally:
            if exempt_hands:
                p.enable_link_collision(self.hand_links)
        if res is None or not res.success.any():
            raise RuntimeError(f"dual plan failed: {getattr(res, 'status', 'no result')}")
        b, s = res.success.nonzero(as_tuple=True)
        end = int(res.interpolated_last_tstep[b[0], s[0]].item())
        traj = res.interpolated_trajectory
        idx = [traj.joint_names.index(n) for n in self.names]
        return traj.position[b[0], s[0], :end, idx].cpu().numpy(), float(self.arm.dt)


def common_clock(skills, path12, dt_plan, DT):
    """Resample a 12-D path so both arms share one timeline within their sustainable joint speeds: every DT step is
    feasible for both, so run_paths keeps them synchronised (it retimes each arm separately otherwise)."""
    vmax = np.r_[skills.joint_speed_limits('right'), skills.joint_speed_limits('left')]
    seg = np.max(np.abs(np.diff(path12, axis=0)) / vmax, axis=1) if len(path12) > 1 else np.zeros(0)
    times = np.r_[0., np.cumsum(np.maximum(seg, dt_plan))]
    t = np.arange(0, times[-1] + DT - 1e-9, DT)
    return np.column_stack([np.interp(t, times, path12[:, j]) for j in range(12)])
