"""Render LinearBot in a benchmark house using the normal scene builder."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from cross_episode_sim.controller.house_scene import make_house
from cross_episode_sim.paths import DATA_DIR
from cross_episode_sim.robot.observations import onboard_scene_option


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path,
                        default=DATA_DIR / "base_episodes/breakfast_three_room/robocasa_scene.xml")
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "YAW"),
                        default=(2.01757, -4.91252, -np.pi / 2))
    parser.add_argument("--azimuth", type=float, default=315., help="External preview camera angle in degrees")
    parser.add_argument("--output", type=Path, default=Path("linearbot_house.png"))
    args = parser.parse_args()
    model, data, _ = make_house(args.scene, [], args.spawn[:2], args.spawn[2], robot="linearbot")
    camera = mujoco.MjvCamera()
    camera.lookat[:] = data.body("robot_0/base").xpos + np.array([0, 0, .8])
    camera.distance = 2.75
    camera.azimuth = args.azimuth
    camera.elevation = -13
    options = onboard_scene_option()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 768)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 640)
    with mujoco.Renderer(model, height=640, width=768) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(renderer.render()).save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
