"""Settings the datagen controller applies to a freshly compiled scene when it starts.

A scene compiled from ``scene.xml`` starts from MuJoCo/asset defaults; the controller then changes a few
robot and solver values at run time (controller/base.py, controller/navigation.py). Applying the same
values here lets evaluation build a saved episode from its ``scene.xml`` alone, without the episode's
compiled ``model.mjb``.

``V4`` is what the fixed-layout v4 datagen ran with (the manipulation/transfer controllers pass
``--soft-finger --base-servo-scale 2 --grip-force 10`` and the fixed atomic interface). Checked on
2026-12-09 against the ``model.mjb`` of all 350 v4 test/dev episodes: these were the only settings that
differed from a fresh compile, with the same values in every episode. The evaluation loader then sets the
per-task grip force on top (evaluation/articulated_scene.GRIP_FORCE_BY_TASK).
"""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ControllerSettings:
    base_servo_scale: float = 1.     # base x/y/theta position servos: stiffness and damping scale
    soft_finger: bool = False        # finger pads: torsional/rolling friction patch (condim 6)
    grip_force: float = 5.           # gripper actuator force limit (N)
    noslip_iterations: int = 0       # fixed atomic interface: suppress soft-contact friction creep
    headlight_ambient: float = .5    # every controller sets this before rendering

    def as_dict(self):
        return asdict(self)


V4 = ControllerSettings(base_servo_scale=2., soft_finger=True, grip_force=10., noslip_iterations=5)


def apply_controller_settings(model, robot='franka_tidybot', settings=V4, namespace='robot_0/'):
    """Apply ``settings`` to a model compiled from scene.xml, as the datagen controller did. Returns a log."""
    from cross_episode_sim.robot.embodiment import embodiment_for
    embodiment = embodiment_for(robot); profile = embodiment.profile
    for name in ('base_x', 'base_y', 'base_theta'):
        aid = model.actuator(namespace+name+'_act').id
        model.actuator_gainprm[aid, 0] *= settings.base_servo_scale
        model.actuator_biasprm[aid, 1:3] *= settings.base_servo_scale
    pads = []
    if settings.soft_finger:
        for gid in range(model.ngeom):
            if embodiment.is_finger(model.body(model.geom_bodyid[gid]).name) and (
                    model.geom_contype[gid] or model.geom_conaffinity[gid]):
                model.geom_condim[gid] = 6
                model.geom_priority[gid] = 1
                model.geom_friction[gid] = [1.0, 0.005, 0.002]
                pads.append(model.geom(gid).name)
    grip = model.actuator(namespace+profile.gripper_actuator).id
    model.actuator_forcerange[grip] = [-settings.grip_force, settings.grip_force]
    model.opt.noslip_iterations = settings.noslip_iterations
    model.vis.headlight.ambient[:] = settings.headlight_ambient
    return dict(settings.as_dict(), finger_pad_geoms=pads)
