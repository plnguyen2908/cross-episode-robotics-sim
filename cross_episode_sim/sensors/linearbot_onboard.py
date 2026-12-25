"""LinearBot onboard sensors (2026-12-14): native head camera + both wrist cameras.

User decisions (2026-12-14): the navigation view is LinearBot's own top_cam, which rides on the lift; navigate with
both arms tucked at the travel lift height so it serves as a nav camera. Both D405 wrist cameras are recorded because
LinearBot runs two-arm pick/place/carry. Camera extrinsics come from encoder FK through the lift slide (no world poses).

Keys: 'navigation' = top_cam, 'wrist' = right_cam (default arm, so single-arm callers keep working),
'wrist_left' = left_cam. Packet arm/gripper = right arm; packet.extra carries lift and the left arm/gripper.
"""
import mujoco
import numpy as np

from cross_episode_sim.sensors.onboard import OnboardSensorInterface

NS = "robot_0/"


class LinearBotSensorInterface(OnboardSensorInterface):
    CAMERA_NAMES = {"navigation": NS + "top_cam", "wrist": NS + "right_cam", "wrist_left": NS + "left_cam"}
    ARM_NAMES = tuple(f"{NS}joint{i}_R" for i in range(1, 7))
    GRIPPER_NAMES = (NS + "joint7_R", NS + "joint8_R")
    LEFT_ARM_NAMES = tuple(f"{NS}joint{i}_L" for i in range(1, 7))
    LEFT_GRIPPER_NAMES = (NS + "joint7_L", NS + "joint8_L")
    LIFT_NAMES = (NS + "lift_joint",)
    # Open linear gripper measured in the gripper_{L,R} frame: centre (0, .011, .07), half (.116, .089, .084); +1 cm.
    GRIPPER_ENVELOPES = tuple((f"{NS}gripper_{s}", (0., .011, .07), (.126, .099, .094)) for s in "LR")
    FINE_MARGIN_TAG = "/tip_"

    # v8 LinearBot (YAM arms, D405 wrists; user's new asset 2026-12-20): a fixed D435 nav camera on the lift column
    # (nav_cam_1, front, ~2.0 m). It is the navigation view; the lift-borne top_cam becomes the 'head' manipulation view.
    CAMERA_NAMES_V8 = {"navigation": NS + "nav_cam_1", "head": NS + "top_cam", "wrist": NS + "right_cam",
                       "wrist_left": NS + "left_cam"}
    # Open v8 gripper (incl. its D405) measured in the gripper_{L,R} frame: centre (0, -.026, .069), half
    # (.115, .106, .083); +1 cm.
    GRIPPER_ENVELOPES_V8 = tuple((f"{NS}gripper_{s}", (0., -.026, .069), (.125, .116, .093)) for s in "LR")

    def __init__(self, model, data, width=640, height=480, max_depth_m=8.):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, NS + "nav_cam_1") >= 0:
            self.CAMERA_NAMES, self.GRIPPER_ENVELOPES = self.CAMERA_NAMES_V8, self.GRIPPER_ENVELOPES_V8
        super().__init__(model, data, width, height, max_depth_m)
        # The camera chains pass through the lift and both arms: all robot proprioception, never fixture state.
        self._allowed.update(model.joint(n).id for n in self.LEFT_ARM_NAMES + self.LEFT_GRIPPER_NAMES + self.LIFT_NAMES)

    # The head camera rides on the lift. Navigation uses one calibrated mount at the travel lift height (as a real
    # LinearBot does with the lift parked): within NAV_LIFT_TOLERANCE_M of it, the navigation extrinsic is the
    # calibrated travel mount, so servo jitter of the lift (sub-mm) does not look like a recalibration to SLAM.
    # Elsewhere the extrinsic is the live lift-encoder FK (SLAM then refuses it: navigate only at travel height).
    NAV_LIFT_TOLERANCE_M = .005

    # Sensor-stack base frame: x = LinearBot front (base body -y), origin on the floor under the base body (the
    # Franka base frame's origin is on the floor too), i.e. the base body rotated +90 deg about z and raised by the
    # authored base height (robot_0/base sits 0.127 m above its floor contact; linearbot.house.house_model).
    BASE_BODY_HEIGHT_M = .127
    _NAV_FROM_BODY = np.array([[0., -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, BASE_BODY_HEIGHT_M], [0, 0, 0, 1]])

    def _body_transform(self, bid):
        return self._NAV_FROM_BODY @ super()._body_transform(bid)

    def _extrinsic(self, cid):
        if cid != self._cameras["navigation"] or "head" in self._cameras:   # v8 nav camera is base-fixed
            return super()._extrinsic(cid)
        from cross_episode_sim.robot.profile import LINEARBOT_TRAVEL_LIFT_M
        q = self._data.qpos[self._model.joint(self.LIFT_NAMES[0]).qposadr[0]]
        if abs(q - LINEARBOT_TRAVEL_LIFT_M) > self.NAV_LIFT_TOLERANCE_M:
            return super()._extrinsic(cid)
        T = super()._extrinsic(cid).copy()
        axis = self._NAV_FROM_BODY[:3, :3] @ self._model.jnt_axis[self._model.joint(self.LIFT_NAMES[0]).id]
        T[:3, 3] += axis * (LINEARBOT_TRAVEL_LIFT_M - q)   # lift axis is fixed in the base frame (prismatic, on base)
        return T

    def _extra_joints(self):
        return {"lift": self._joints(self.LIFT_NAMES), "left_arm": self._joints(self.LEFT_ARM_NAMES),
                "left_gripper": self._joints(self.LEFT_GRIPPER_NAMES)}
