"""LinearBot collision boxes for the shared observed-map shape checks (2026-12-23, set-table step 5).

navigation.shaped_docking.RobotGeometry is the 7-joint Franka (fr3_joint1..7, its TCP site). The fixed-map transit
only needs `boxes(q)`: the robot's collision boxes in the localization (sensor) frame at its current posture. LinearBot
has two YAM arms on a lift, so the boxes come from the robot's own joint encoders through its kinematics (MuJoCo's
forward kinematics of the robot bodies relative to its base), never from scene poses.
"""
import mujoco
import numpy as np

from cross_episode_sim.navigation.shaped_docking import RobotBox, transform
from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET

SENSOR_FROM_BODY_Z = .127      # the base body is 0.127 m above the sensor frame's floor-level origin


class LinearBotGeometry:
    def __init__(self, model, data):
        self.m, self.d = model, data
        self.root = model.body('robot_0/base').id
        self.bodies = [b for b in range(model.nbody) if (model.body(b).name or '').startswith('robot_0/')]
        c, s = np.cos(LINEARBOT_FRONT_YAW_OFFSET), np.sin(LINEARBOT_FRONT_YAW_OFFSET)
        # sensor frame = base body rotated by the front offset about z, origin at floor level
        self.T_sensor_body = np.eye(4); self.T_sensor_body[:2, :2] = [[c, -s], [s, c]]
        self.T_sensor_body[2, 3] = SENSOR_FROM_BODY_Z
        self.T_sensor_body[:3, :3] = self.T_sensor_body[:3, :3].T   # body->sensor rotates by -offset

    def boxes(self, q=None):
        """Collision boxes at the current joint readings (`q` is ignored: both arms and the lift are read)."""
        m, d = self.m, self.d
        local = mujoco.MjData(m)
        local.qpos[:] = d.qpos
        mujoco.mj_kinematics(m, local)
        T0 = np.eye(4); T0[:3, :3] = local.xmat[self.root].reshape(3, 3); T0[:3, 3] = local.xpos[self.root]
        inv0 = np.linalg.inv(T0)
        out = []
        for b in self.bodies:
            Tb = np.eye(4); Tb[:3, :3] = local.xmat[b].reshape(3, 3); Tb[:3, 3] = local.xpos[b]
            Tb = self.T_sensor_body @ inv0 @ Tb
            for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]):
                if not (m.geom_contype[g] or m.geom_conaffinity[g]):
                    continue
                T = Tb @ transform(m.geom_pos[g], m.geom_quat[g])
                out.append(RobotBox(m.geom(g).name or f'{m.body(b).name}/collision', T[:3, :3] @ m.geom_aabb[g, :3] + T[:3, 3],
                                    T[:3, :3], m.geom_aabb[g, 3:].copy()))
        return out
