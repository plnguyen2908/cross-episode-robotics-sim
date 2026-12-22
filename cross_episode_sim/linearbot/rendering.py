"""Native LinearBot camera bindings for the v4 onboard-stream recorder."""

from cross_episode_sim.robot.observations import onboard_scene_option

CAMERAS = dict(nav="robot_0/top_cam", left_wrist="robot_0/left_cam", right_wrist="robot_0/right_cam")
# v8 LinearBot (user 2026-12-20, /nobackup/le/linearbot_assets.zip): two real nav cameras on the lift column, front
# (nav_cam_1) and rear (nav_cam_2); both recorded (user choice). The top D435 stays as its own stream.
CAMERAS_V8 = dict(nav="robot_0/nav_cam_1", nav_rear="robot_0/nav_cam_2", top="robot_0/top_cam",
                  left_wrist="robot_0/left_cam", right_wrist="robot_0/right_cam")


def render_options(model):
    option = onboard_scene_option()
    option.geomgroup[3:] = 0
    for g in range(model.ngeom):
        if model.geom_group[g] == 0 and model.body(model.geom_bodyid[g]).name.startswith("robot_0/"):
            model.geom_group[g] = 2
    v8 = _has(model, 'robot_0/nav_cam_1')
    return dict(cameras=CAMERAS_V8 if v8 else CAMERAS, scene_option=option)


def _has(model, camera):
    import mujoco
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera) >= 0
