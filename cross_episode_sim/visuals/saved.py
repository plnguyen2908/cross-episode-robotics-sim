"""Saved episodes rebuilt in their recorded layout, without action_recording/model.mjb.

``saved_layout_model(source)`` recompiles the episode's own scene.xml with the house compiler (baked visuals
applied, visuals/baked.py), keeps exactly the joints, actuators and element order of the saved model (fixture
joints the saved model froze are frozen again; no stove knobs are removed), and copies every saved physical
parameter and global visual setting by name when model.mjb is given (otherwise the datagen controller
settings are applied). Recorded qpos/ctrl/initial_state.npz therefore index it exactly as
they index the saved model, so offline renderers (video re-render, wrist and navigation memory) can switch to it
without other changes. The dataset folder is only read.
"""
import json
from pathlib import Path

import mujoco
import numpy as np


def saved_joint_bodies(manifest):
    """Bodies whose joints the v4 datagen kept (the recorded layout): bound task objects, dynamic fixtures and
    room doors. Checked 2026-12-09 on all 850 v4 episodes: exactly the joint bodies of their model.mjb."""
    return {b['body'] for b in manifest['bindings']} | set(manifest.get('dynamic_fixtures', []))


def saved_layout_model(source, old=None):
    """Return (model, report) for a saved episode folder from scene.xml + task_manifest.json alone.

    If ``old`` (the saved model.mjb, optional) is given, the layout is checked against it and its physical
    parameters are copied. Otherwise action_recording/layout.json (written by datagen since 2026-12-09) gives the
    joints, the order to check and the controller settings; without it the v4 rule and settings apply.
    """
    from cross_episode_sim.controller.house_scene import make_house
    from cross_episode_sim.visuals.baked import sync_baked_colors
    source = Path(source)
    manifest = json.loads((source/'task_manifest.json').read_text())
    layout_file = source/'action_recording/layout.json'
    layout = json.loads(layout_file.read_text()) if layout_file.exists() else None
    if layout and layout['robot'] == 'linearbot':
        from cross_episode_sim.linearbot.house import house_model, validate_layout
        from cross_episode_sim.robot.linearbot_assets import linearbot_asset_dir
        model, info = house_model(source, linearbot_asset_dir(), baked=True)
        validate_layout(model, layout)
        return model, dict(baked_visuals=info, controller_settings='LinearBot asset and recorded layout')
    keep = saved_joint_bodies(manifest)
    free = [b['body'] for b in manifest['bindings']]
    dynamic = list(dict.fromkeys(free + list(manifest.get('dynamic_fixtures', []))))

    def freeze_like_saved(spec):
        """Delete the joints the recorded model did not have: those not named in layout.json (datagen since
        2026-12-09), else (v4) the fixture joints datagen froze (all but the task's dynamic fixtures and room doors)."""
        named = set(layout['joints']) if layout else None
        for body in spec.bodies:
            if named is None and (body.name in keep or body.name.startswith('room_door_')):
                continue
            for joint in list(body.joints):
                if named is not None:
                    if joint.name not in named:
                        spec.delete(joint)
                elif joint.type != mujoco.mjtJoint.mjJNT_FREE:
                    spec.delete(joint)
    spawn = manifest['robot_spawn']
    robot = manifest.get('robot', 'franka_tidybot')
    model, _, info = make_house(source/'scene.xml', dynamic, spawn[:2], spawn[2] if len(spawn) > 2 else 0.,
                                robot, spec_edit=freeze_like_saved)
    if old is not None:
        from cross_episode_sim.evaluation.articulated_scene import copy_saved_physics
        names = lambda m, n, get: [get(i).name for i in range(n)]
        for what, a, b in (('joints', names(old, old.njnt, old.joint), names(model, model.njnt, model.joint)),
                           ('actuators', names(old, old.nu, old.actuator), names(model, model.nu, model.actuator))):
            if a != b:
                raise RuntimeError(f'{source.name}: rebuilt {what} differ from the saved model')
        if (old.nq, old.nv, old.na, old.nmocap, old.neq) != (model.nq, model.nv, model.na, model.nmocap, model.neq):
            raise RuntimeError(f'{source.name}: rebuilt state sizes differ from the saved model')
        if not np.array_equal(old.jnt_qposadr, model.jnt_qposadr) or not np.array_equal(old.jnt_dofadr, model.jnt_dofadr):
            raise RuntimeError(f'{source.name}: rebuilt joint addresses differ from the saved model')
        copy_saved_physics(old, model)
        settings = 'copied from model.mjb'
    else:
        from cross_episode_sim.controller.runtime_settings import apply_controller_settings, ControllerSettings, V4
        if layout:
            names = lambda n, get: [get(i).name for i in range(n)]
            sizes = {k: int(getattr(model, k)) for k in ('nq', 'nv', 'nu', 'na', 'nmocap', 'neq')}
            if (names(model.njnt, model.joint) != layout['joints'] or names(model.nu, model.actuator) != layout['actuators']
                    or any(sizes[k] != layout[k] for k in sizes)):
                raise RuntimeError(f'{source.name}: rebuilt joints/actuators/sizes differ from action_recording/layout.json')
            settings = apply_controller_settings(model, robot, ControllerSettings(**layout['controller_settings']))
        else:
            settings = apply_controller_settings(model, robot, V4)
    sync_baked_colors(model)
    return model, dict(baked_visuals=info.get('baked_visuals'), controller_settings=settings)


def recorded_model(source):
    """An episode in its recorded layout: action_recording/model.mjb when present (and CES_SCENE_SOURCE allows),
    else rebuilt from scene.xml + task_manifest.json with the current visuals (CES_VISUALS)."""
    from cross_episode_sim.evaluation.articulated_scene import use_saved_mjb
    source = Path(source)
    if use_saved_mjb(source):
        return mujoco.MjModel.from_binary_path(str(source/'action_recording/model.mjb'))
    return saved_layout_model(source)[0]
