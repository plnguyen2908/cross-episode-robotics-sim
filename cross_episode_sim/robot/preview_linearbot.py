"""Render LinearBot in a benchmark house using the normal scene builder."""
import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from cross_episode_sim.controller.house_scene import make_house
from cross_episode_sim.paths import DATA_DIR
from cross_episode_sim.robot.observations import onboard_scene_option


def mark_lift_camera(image, renderer, model, data, camera, options):
    """Mark the visible housing using its MuJoCo geom IDs, then render its close-up."""
    housing = model.body("robot_0/top_cam_d435i").id
    meshes = np.flatnonzero((model.geom_bodyid == housing) &
                            (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH))
    renderer.enable_segmentation_rendering()
    try:
        segments = renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    visible = (segments[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & np.isin(segments[..., 0], meshes)
    y, x = np.nonzero(visible)
    if not x.size:
        raise ValueError("Lift camera housing is hidden at this azimuth. Try another --azimuth.")

    camera.lookat[:] = data.camera("robot_0/top_cam").xpos
    camera.distance = .29
    renderer.update_scene(data, camera=camera, scene_option=options)
    inset = Image.fromarray(renderer.render()).resize((192, 160), Image.Resampling.LANCZOS)
    left = 12 if x.mean() > 220 else image.width - inset.width - 12
    image.paste(inset, (left, 12))
    draw = ImageDraw.Draw(image)
    color = "#ffcd54"
    draw.rectangle((left, 12, left + 191, 172), outline=color, width=2)
    draw.rectangle((left, 173, left + 191, 194), fill="#19252b")
    draw.text((left + 8, 177), "Lift camera close-up", fill="white")
    box = (int(x.min()) - 4, int(y.min()) - 4, int(x.max()) + 4, int(y.max()) + 4)
    draw.rectangle(box, outline=color, width=2)
    if left < box[0]:
        draw.line((left + 192, 90, box[0], (box[1] + box[3]) // 2), fill=color, width=2)
    else:
        draw.line((left, 90, box[2], (box[1] + box[3]) // 2), fill=color, width=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path,
                        default=DATA_DIR / "base_episodes/breakfast_three_room/robocasa_scene.xml")
    parser.add_argument("--spawn", type=float, nargs=3, metavar=("X", "Y", "YAW"),
                        default=(2.01757, -4.91252, -np.pi / 2))
    parser.add_argument("--azimuth", type=float, help="External preview camera angle in degrees")
    parser.add_argument("--show-lift-camera", action="store_true", help="Mark the lift camera and show its housing close up")
    parser.add_argument("--output", type=Path, default=Path("linearbot_house.png"))
    args = parser.parse_args()
    model, data, _ = make_house(args.scene, [], args.spawn[:2], args.spawn[2], robot="linearbot")
    camera = mujoco.MjvCamera()
    camera.lookat[:] = data.body("robot_0/base").xpos + np.array([0, 0, .8])
    camera.distance = 2.75
    camera.azimuth = 315.
    if args.show_lift_camera:
        camera.lookat[2] = (data.body("robot_0/base").xpos[2] + data.camera("robot_0/top_cam").xpos[2]) / 2
        camera.distance = 3.
        camera.azimuth = 90.
    if args.azimuth is not None:
        camera.azimuth = args.azimuth
    camera.elevation = -13
    options = onboard_scene_option()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 768)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 640)
    with mujoco.Renderer(model, height=640, width=768) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=options)
        image = Image.fromarray(renderer.render().copy())
        if args.show_lift_camera:
            mark_lift_camera(image, renderer, model, data, camera, options)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        image.save(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
