"""Native LinearBot camera bindings for the v4 onboard-stream recorder."""

from cross_episode_sim.robot.observations import onboard_scene_option

CAMERAS = dict(nav="robot_0/top_cam", left_wrist="robot_0/left_cam", right_wrist="robot_0/right_cam")


def render_options(model):
    option = onboard_scene_option()
    option.geomgroup[3:] = 0
    for g in range(model.ngeom):
        if model.geom_group[g] == 0 and model.body(model.geom_bodyid[g]).name.startswith("robot_0/"):
            model.geom_group[g] = 2
    return dict(cameras=CAMERAS, scene_option=option)
