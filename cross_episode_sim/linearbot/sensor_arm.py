"""LinearBot arm calibration and cuRobo planning for the sensor skills (2026-12-14).

Exports LinearBot's own MuJoCo kinematics (robot only, measured joint readings) for one arm; the lift, the other arm
and the fingers are fixed at their readings. The root is the sensor-stack base frame (x = LinearBot front = base body
-y), the frame of every onboard point cloud (sensors.linearbot_onboard), so observed boxes need no conversion.
No scene transforms enter the export.
"""
from dataclasses import replace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET, LINEARBOT_LEFT, LINEARBOT_RIGHT

BASE_JOINTS = ('robot_0/base_x', 'robot_0/base_y', 'robot_0/base_theta')


def arm_profile(side):
    """Single-arm planning profile: the lift is fixed at its reading (not a planned joint)."""
    return replace(LINEARBOT_RIGHT if side == 'right' else LINEARBOT_LEFT, torso_joints=(), torso_actuators=())


def linearbot_calibration(model, data, output, side='right', collision_resolution=.025):
    from cross_episode_sim.robot.arm_model import export_arm_model
    local = mujoco.MjData(model)
    for j in range(model.njnt):
        name = model.joint(j).name or ''
        if not name.startswith('robot_0/') or name in BASE_JOINTS:
            continue
        adr = model.jnt_qposadr[j]; local.qpos[adr] = data.qpos[adr]
    mujoco.mj_kinematics(model, local)
    kin = export_arm_model(model, local, arm_profile(side), output, collision_resolution=collision_resolution)
    tree = ET.parse(kin['urdf_path'])
    for joint in tree.getroot().findall('joint'):
        if joint.find('child').get('link') == 'base':
            # world = sensor-stack base frame (floor origin): base body rotated by the front offset about z
            joint.find('origin').set('xyz', '0 0 0.127')   # base body above its floor-level sensor frame
            joint.find('origin').set('rpy', f'0 0 {LINEARBOT_FRONT_YAW_OFFSET}')
    tree.write(kin['urdf_path'])
    # the gripper links are named gripper_R/L and tip_*: ignore payload contact with them
    s = 'R' if side == 'right' else 'L'
    kin['self_collision_ignore']['attached_object_right'] = [n for n in kin['collision_spheres']
                                                             if n in (f'gripper_{s}', f'tip_left_{s}', f'tip_right_{s}')]
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'robot_0/nav_cam_1') >= 0:   # v8 only
        coarsen_rigid(model, kin, side)
    ignore_rigid_and_tucked(model, kin, side)
    return kin


def moving_links(model, kin, side):
    """Planner links that move with this arm (descendants of its first joint's body)."""
    root = model.joint(arm_profile(side).namespace + arm_profile(side).arm_joints[0]).bodyid
    def moving(link):  # noqa: E306
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'robot_0/' + link)
        while b > 0:
            if b == root:
                return True
            b = model.body_parentid[b]
        return False
    return {n: moving(n) for n in kin['collision_spheres']}


def coarsen_rigid(model, kin, side, cell=.12, keep=200):
    """Merge the spheres of large rigid links (chassis, lift column, nav-camera mount: 2050 of the v8 model's 2546)
    into one enclosing sphere per `cell` (conservative: centre = mean, radius covers every member). The arms and the
    lift link that carries them (<= 200 spheres) are untouched: coarse lift-link spheres overlapped arm_link1. cuRobo time scales with the sphere count (v8 grasp plan 139 s, 2026-12-21)."""
    move = moving_links(model, kin, side)
    for link, spheres in kin['collision_spheres'].items():
        if move[link] or len(spheres) <= keep:
            continue
        c = np.array([s['center'] for s in spheres]); r = np.array([s['radius'] for s in spheres])
        groups = {}
        for i, key in enumerate(map(tuple, np.floor(c / cell).astype(int))):
            groups.setdefault(key, []).append(i)
        merged = []
        for idx in groups.values():
            centre = c[idx].mean(0)
            merged.append({'center': centre.tolist(), 'radius': float((np.linalg.norm(c[idx] - centre, axis=1) + r[idx]).max())})
        kin['collision_spheres'][link] = merged


def ignore_rigid_and_tucked(model, kin, side):
    """Self-collision setup for the v8 (YAM) arm (2026-12-21).

    The exported spheres are conservative by about their radius (~2 cm at 2.5 cm cells). The YAM arm folds tightly in
    the travel posture (zeros): real meshes 1.4-3 cm apart (link2-link5, link1-link4, link4-D405) while the spheres
    overlapped by up to 3.5 cm, so every plan started 'in collision'.
    - Pairs that cannot move relative to each other while this arm plans (chassis, mast, lift parts, the other arm)
      are ignored.
    - Arm links in such tucked overlaps get a negative self-collision padding (about the sphere inflation, never more
      than the smallest sphere radius) instead of being ignored, so cuRobo still keeps them apart. Ignoring them let
      plans fold link5 into link2 (MuJoCo mesh distance 0 along the path).
    - Pairs still overlapping after that are ignored and returned in kin['mesh_pairs']; every planned path is also
      checked for new robot self-contacts in MuJoCo (LinearBotSensorSkills.self_mesh_clearance).
    The old LinearBot has no tucked overlaps, so only its rigid-rigid checks go.
    """
    spheres, ignore = kin['collision_spheres'], kin['self_collision_ignore']
    pad = kin.setdefault('self_collision_buffer', {})
    move = moving_links(model, kin, side)
    local = mujoco.MjData(model)
    for name in arm_profile(side).arm_joints:   # travel posture: zeros
        local.qpos[model.joint(arm_profile(side).namespace + name).qposadr[0]] = 0.
    mujoco.mj_kinematics(model, local)
    world = {}
    for link in spheres:
        b = model.body('robot_0/' + link).id
        R = local.xmat[b].reshape(3, 3)
        world[link] = [(local.xpos[b] + R @ np.array(c['center']), c['radius']) for c in spheres[link]]
    def gap(a, b):  # noqa: E306
        return min(np.linalg.norm(pa - pb) - ra - rb - pad.get(a, 0.) - pad.get(b, 0.) for pa, ra in world[a] for pb, rb in world[b])
    names = list(spheres)
    overlaps = []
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
    pairs = []
    for a, b, _ in overlaps:
        if gap(a, b) < 0:
            ignore.setdefault(a, []).append(b); pairs.append((a, b))
    kin['mesh_pairs'] = pairs
