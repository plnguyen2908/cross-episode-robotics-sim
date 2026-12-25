"""LinearBot joint-position controller for the sensor skill stack (2026-12-14).

Same contract as finetuning.molmospaces_execution.MolmoSpacesController (absolute_joint_position): step() takes base[3],
arm[6], gripper[1] goals and optionally left_arm[6], left_gripper[1], lift[1]; omitted optional groups hold their last
target. robot_view.get_move_group(name) exposes joint_pos / ctrl / noop_ctrl like the MolmoSpaces robot view, so
existing callers work unchanged. LinearBot's own actuators are used as authored (cross_episode_sim.linearbot.scene);
the arm servo law is the one LinearBot data generation uses (linearbot.demo.LinearBotDemo.step): gravity/bias
feed-forward plus light feedback through the position setpoint, still bounded by MuJoCo control/force limits.
"""
import numpy as np

from cross_episode_sim.robot.profile import (LINEARBOT_FRONT_YAW_OFFSET, LINEARBOT_LEFT, LINEARBOT_RIGHT,
                                             LINEARBOT_TRAVEL_LIFT_M)

NS = "robot_0/"


class _MoveGroup:
    def __init__(self, controller, joints, actuators, fanout=1):
        m = controller.model
        self._c = controller
        self.joint_names = tuple(joints)
        self._qadr = np.array([m.joint(NS + j).qposadr[0] for j in joints])
        self._dadr = np.array([m.joint(NS + j).dofadr[0] for j in joints])
        self._actuator_ids = np.array([m.actuator(NS + a).id for a in actuators])
        self.fanout = fanout                 # one command value drives `fanout` actuators (two-finger grippers)
        self.n_actuators = len(actuators) // fanout
        self.ctrl_range = m.actuator_ctrlrange[self._actuator_ids[::fanout]].copy()
        # an actuator without ctrl limits (v8 base_theta_act: ctrllimited="false") reports range [0, 0]: unbounded
        self.ctrl_range[m.actuator_ctrllimited[self._actuator_ids[::fanout]] == 0] = (-np.inf, np.inf)
        self.target = self.joint_pos.copy() if fanout == 1 else np.array([self._c.data.qpos[self._qadr[0]]])

    @property
    def joint_pos(self):
        return self._c.data.qpos[self._qadr].copy()

    @property
    def joint_vel(self):
        return self._c.data.qvel[self._dadr].copy()

    @property
    def ctrl(self):
        return np.asarray(self.target, float).copy()

    @property
    def noop_ctrl(self):
        return self.joint_pos if self.fanout == 1 else self.ctrl


class _RobotView:
    def __init__(self, groups):
        self.groups = groups

    def get_move_group(self, name):
        return self.groups[name]


class LinearBotController:
    backend = "linearbot"
    supported_action_spaces = ("absolute_joint_position",)
    REQUIRED = ("base", "arm", "gripper")
    # Encoder base_theta minus the sensor-stack heading (the robot front is base -y).
    heading_offset = LINEARBOT_FRONT_YAW_OFFSET
    OPTIONAL = ("left_arm", "left_gripper", "lift")

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, model, data, *, configuration=None, action_space="absolute_joint_position",
                 native_action_noise=False, dt=.02):
        if data.model is not model:
            raise ValueError("Model and data must refer to the same simulation")
        if action_space not in self.supported_action_spaces:
            raise ValueError("LinearBot controller supports absolute_joint_position only, not " + action_space)
        if native_action_noise:
            raise ValueError("No native action noise model for LinearBot")
        self.model, self.data, self.dt, self.action_space = model, data, dt, action_space
        self.changes = []
        R, L = LINEARBOT_RIGHT, LINEARBOT_LEFT
        g = {
            "base": _MoveGroup(self, R.base_joints, R.base_actuators),
            "arm": _MoveGroup(self, R.arm_joints, R.arm_actuators),
            "gripper": _MoveGroup(self, ("joint7_R", "joint8_R"), ("joint7_R_act", "joint8_R_act"), fanout=2),
            "left_arm": _MoveGroup(self, L.arm_joints, L.arm_actuators),
            "left_gripper": _MoveGroup(self, ("joint7_L", "joint8_L"), ("joint7_L_act", "joint8_L_act"), fanout=2),
            "lift": _MoveGroup(self, ("lift_joint",), ("lift_joint_act",)),
        }
        # Base actuators are world-position servos: hold the commanded pose, not the settled reading.
        g["base"].target = np.array([data.actuator(NS + a).ctrl[0] for a in R.base_actuators])
        self.robot_view = _RobotView(g)
        self.groups = {k: v._actuator_ids for k, v in g.items()}
        self.controllers = {k: g[k] for k in self.REQUIRED}

    def in_travel_posture(self, atol=.05):
        """Both arms folded and the lift at the travel height (head camera calibrated for navigation)."""
        g = self.robot_view.groups
        return bool(np.allclose(g["arm"].joint_pos, LINEARBOT_RIGHT.travel_posture, atol=atol)
                    and np.allclose(g["left_arm"].joint_pos, LINEARBOT_LEFT.travel_posture, atol=atol)
                    and abs(g["lift"].joint_pos[0] - LINEARBOT_TRAVEL_LIFT_M) <= .01)

    def step(self, action):
        if not set(self.REQUIRED) <= set(action) or not set(action) <= set(self.REQUIRED + self.OPTIONAL):
            raise ValueError("Supply base, arm and gripper (optionally left_arm, left_gripper, lift)")
        g = self.robot_view.groups
        checked = {}
        for name, value in action.items():
            value = np.asarray(value, float)
            if value.shape != (g[name].n_actuators,) or not np.isfinite(value).all():
                raise ValueError("Invalid absolute_joint_position action for " + name)
            checked[name] = np.clip(value, g[name].ctrl_range[:, 0], g[name].ctrl_range[:, 1])
        for name, value in checked.items():
            g[name].target = value
        self.apply_targets()

    def apply_targets(self):
        """Write all held targets to the actuators, with the arm servo feed-forward (call once per control step)."""
        d, m = self.data, self.model
        for grp in self.robot_view.groups.values():
            d.ctrl[grp._actuator_ids] = np.repeat(grp.target, grp.fanout)
        for name in ("arm", "left_arm"):
            grp = self.robot_view.groups[name]
            ids, dofs = grp._actuator_ids, grp._dadr
            kp = m.actuator_gainprm[ids, 0]
            d.ctrl[ids] += ((d.qfrc_bias[dofs] - d.qfrc_gravcomp[dofs]) / kp
                            + 5.0 * (grp.target - grp.joint_pos) - 0.16 * grp.joint_vel)

    def get_arm_move_group_ids(self):
        return ["arm", "left_arm"]

    def apply_recorded_command(self, command):
        command = np.asarray(command)
        if command.shape != (self.model.nu,):
            raise ValueError("Recorded command must match model.nu")
        self.data.ctrl[:] = command
