"""LinearBot embodiment for the sensor (open-source) skill stack (2026-12-14).

A second robot class beside the TidyBot Franka: the house loader picks it by the manifest/argument name 'linearbot'.
Both arms are described by single-arm profiles (robot.profile.LINEARBOT_RIGHT/LEFT); `profile` is the default (right)
arm so code written against one arm still sees a consistent robot. The MJCF is LinearBot's own model, attached
exactly as LinearBot data generation attaches it (cross_episode_sim.linearbot.house.house_model).
"""
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

from cross_episode_sim.robot.embodiment import RobotCapabilities, RobotEmbodiment
from cross_episode_sim.robot.profile import (LINEARBOT_FRONT_YAW_OFFSET, LINEARBOT_LEFT, LINEARBOT_RIGHT,
                                             LINEARBOT_TRAVEL_LIFT_M, validate)

BASE_FRAME_Z = 0.127   # as linearbot.house.house_model


def robot_dir():
    """CES_LINEARBOT_DIR, else the pinned v8 robot from Hugging Face."""
    from cross_episode_sim.robot.linearbot_assets import linearbot_asset_dir
    return Path(linearbot_asset_dir())


class LinearBotEmbodiment(RobotEmbodiment):
    profile = LINEARBOT_RIGHT
    arms = {"right": LINEARBOT_RIGHT, "left": LINEARBOT_LEFT}
    capabilities = RobotCapabilities(navigation=True, holonomic_base=True, arm_planning=True,
                                     physical_grasp=True, door_operation=True)
    travel_lift_m = LINEARBOT_TRAVEL_LIFT_M

    def robot_config(self):
        return None   # not a MolmoSpaces robot

    def add_to_scene(self, spec, namespace="robot_0/"):
        if namespace != "robot_0/":
            raise ValueError("LinearBot's MJCF is authored with the robot_0/ namespace")
        from cross_episode_sim.linearbot.scene import robot_xml
        bot = mujoco.MjSpec.from_string(ET.tostring(robot_xml(robot_dir()), encoding="unicode"))
        # LinearBot's visible meshes are authored in geom group 0, which onboard sensor rendering hides (house
        # collision geometry). Move them to group 2, as linearbot.rendering.render_options does for its videos.
        # Visibility only: contype/conaffinity (collision) are unchanged.
        for g in bot.geoms:
            if g.group == 0:
                g.group = 2
        spec.attach(bot, prefix="", frame=spec.worldbody.add_frame(pos=[0, 0, BASE_FRAME_Z]))

    def validate_model(self, model):
        missing = {arm: m for arm, p in self.arms.items() if (m := validate(p, model))}
        for side in "LR":
            for j in (7, 8):
                try:
                    model.actuator(f"robot_0/joint{j}_{side}_act")
                except (KeyError, ValueError):
                    missing.setdefault("fingers", []).append(f"joint{j}_{side}_act")
        for cam in ("top_cam", "left_cam", "right_cam"):
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "robot_0/" + cam) < 0:
                missing.setdefault("camera", []).append(cam)
        if missing:
            raise ValueError(f"LinearBot embodiment does not match scene: {missing}")

    def initialize(self, model, data, base_pose):
        """base_pose = (x, y, front heading): the robot faces the heading a Franka spawned there would face."""
        ns = "robot_0/"
        base_pose = (base_pose[0], base_pose[1], base_pose[2] + LINEARBOT_FRONT_YAW_OFFSET)
        for joint, value in zip(("base_x", "base_y", "base_theta"), base_pose):
            data.joint(ns + joint).qpos[0] = value
        for p in self.arms.values():
            for joint, value in zip(p.arm_joints, p.travel_posture):
                data.joint(ns + joint).qpos[0] = value
        data.joint(ns + "lift_joint").qpos[0] = self.travel_lift_m
        for side in "LR":
            for j in (7, 8):
                data.joint(f"{ns}joint{j}_{side}").qpos[0] = LINEARBOT_RIGHT.gripper_open
        for aid in range(model.nu):
            if model.actuator_trntype[aid] == 0:  # joint transmission: hold the initial pose
                data.ctrl[aid] = data.qpos[model.jnt_qposadr[model.actuator_trnid[aid, 0]]]
        # base_x/base_y_act drive a site against robot_0/world (site transmission), so they are not covered above;
        # their target is the world position, as linearbot.demo sets it.
        for axis, value in zip(("x", "y", "theta"), base_pose):
            data.actuator(f"{ns}base_{axis}_act").ctrl[0] = value

    def is_finger(self, body_name):
        return any(body_name.endswith(n) for p in self.arms.values() for n in p.finger_bodies)

    def command_gripper(self, data, value, side="right"):
        s = side[0].upper()
        for j in (7, 8):
            data.actuator(f"robot_0/joint{j}_{s}_act").ctrl[0] = value
