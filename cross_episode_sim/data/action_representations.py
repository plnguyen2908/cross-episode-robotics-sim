"""Offline action conventions. Physical units; no implicit checkpoint scaling."""
import numpy as np

KINDS = ('joint_delta', 'joint_velocity', 'eef_delta')
STATE_NAMES = [f'joint_{i}' for i in range(1, 8)] + ['previous_gripper_command', 'base_x', 'base_y', 'base_yaw']


def local_xy(vector, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((c * vector[..., 0] + s * vector[..., 1],
                     -s * vector[..., 0] + c * vector[..., 1]), axis=-1)


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def convert_joints(state, targets, time, kind):
    state, targets, time = map(lambda x: np.asarray(x, dtype=np.float64), (state, targets, time))
    if state.ndim != 2 or state.shape[1] != 11 or targets.shape != state.shape:
        raise ValueError('Expected matching (T,11) source state and action')
    if len(time) != len(state) or len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError('Need at least two strictly increasing timestamps within one episode')
    if not all(np.isfinite(x).all() for x in (state, targets, time)):
        raise ValueError('Nonfinite source data')
    if np.any((targets[:, 10] < 0) | (targets[:, 10] > 1)):
        raise ValueError('Invalid gripper command')
    if kind == 'joint_velocity':
        # Mean measured velocity over the following interval, not target-error/dt.
        # Last row uses the preceding interval explicitly; never cross episodes.
        dq = np.diff(state[:, :10], axis=0)
        dq[:, 2] = wrap(dq[:, 2])
        velocity = dq / np.diff(time)[:, None]
        velocity = np.concatenate((velocity, velocity[-1:]), axis=0)
        arm = velocity[:, 3:10]
        base = np.column_stack((local_xy(velocity[:, :2], state[:, 2]), velocity[:, 2]))
    elif kind in ('joint_delta', 'eef_delta'):
        arm = targets[:, 3:10] - state[:, 3:10]  # bounded joints: don't wrap
        base = np.column_stack((local_xy(targets[:, :2] - state[:, :2], state[:, 2]),
                                wrap(targets[:, 2] - state[:, 2])))
    else:
        raise ValueError(kind)
    return np.column_stack((arm, targets[:, 10], base)).astype('float32')


def rotvec(matrix):
    import mujoco
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, np.asarray(matrix, dtype=np.float64).reshape(9))
    if quat[0] < 0:
        quat *= -1
    length = np.linalg.norm(quat[1:])
    if length < 1e-12:
        return 2 * quat[1:]
    return quat[1:] * (2 * np.arctan2(length, quat[0]) / length)


def pose_delta(position, rotation, target_position, target_rotation):
    # Both poses expressed in the same arm-root frame. Left-multiplied rotation.
    return np.concatenate((target_position - position,
                           rotvec(target_rotation @ rotation.T)))


def eef_features(model, state, targets):
    """Kinematics only, no physics stepping; hold base fixed for arm target FK."""
    import mujoco
    from cross_episode_sim.robot.embodiment import embodiment_for
    profile = embodiment_for('franka_tidybot').profile
    ns = profile.namespace
    arm = [model.jnt_qposadr[model.joint(ns+j).id] for j in profile.arm_joints]
    base = [model.jnt_qposadr[model.joint(ns+j).id] for j in profile.base_joints]
    site = model.site(ns+profile.tcp_site).id
    root = model.body(ns+'fr3_link0').id
    data = mujoco.MjData(model)
    poses, deltas = [], []
    for measured, commanded in zip(state, targets, strict=True):
        data.qpos[base] = measured[:3]
        data.qpos[arm] = measured[3:10]
        mujoco.mj_kinematics(model, data)
        R = data.xmat[root].reshape(3, 3).copy()
        origin = data.xpos[root].copy()
        p = R.T @ (data.site_xpos[site] - origin)
        r = R.T @ data.site_xmat[site].reshape(3, 3)
        poses.append(np.r_[p, rotvec(r)])
        data.qpos[arm] = commanded[3:10]  # Never substitute commanded base here.
        mujoco.mj_kinematics(model, data)
        pt = R.T @ (data.site_xpos[site] - origin)
        rt = R.T @ data.site_xmat[site].reshape(3, 3)
        deltas.append(pose_delta(p, r, pt, rt))
    return np.asarray(poses, dtype='float32'), np.asarray(deltas, dtype='float32')


def specification(kind):
    arm = ([f'ee_d{x}' for x in ('x', 'y', 'z', 'rx', 'ry', 'rz')] if kind == 'eef_delta'
           else [f'joint_{i}_{"velocity" if kind == "joint_velocity" else "delta"}' for i in range(1, 8)])
    return dict(
        action_schema=f'{kind}_arm_first_v1',
        action_names=arm + ['gripper_command'] + ['base_local_x', 'base_local_y', 'base_yaw'],
        units=(['m']*3 + ['rad']*3 if kind == 'eef_delta' else
               ['rad/s' if kind == 'joint_velocity' else 'rad']*7)
              + ['fraction_closed'] + (['m/s','m/s','rad/s'] if kind == 'joint_velocity' else ['m','m','rad']),
        delta_reference='each row measured pre-action state; NOT chunk-start or previous-target deltas',
        base_frame='body frame at the row observation; planar x/y and yaw',
        arm_frame='robot_0/fr3_link0; TCP robot_0/gripper/grasp_site',
        rotation='rotation vector log(R_target @ R_current.T), expressed in arm-root frame',
        velocity_definition='forward measured-position finite difference; last row repeats last interval velocity',
        velocity_is_command=False if kind == 'joint_velocity' else None,
        normalization='physical units; fit training statistics; checkpoint-specific scaling not applied',
        physics_replay_validated=False,
    )
