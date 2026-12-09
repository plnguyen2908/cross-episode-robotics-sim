"""Saved episodes with baked visuals, as drop-in replacements for action_recording/model.mjb.

``saved_layout_model(source)`` recompiles the episode's own scene.xml with the house compiler (baked visuals
applied, visuals/baked.py), keeps exactly the joints, actuators and element order of the saved model (fixture
joints the saved model froze are frozen again; no stove knobs are removed), and copies every saved physical
parameter and global visual setting by name. Recorded qpos/ctrl/initial_state.npz therefore index it exactly as
they index the saved model, so offline renderers (video re-render, wrist and navigation memory) can switch to it
without other changes. The dataset folder is only read.
"""
import json
from pathlib import Path

import mujoco
import numpy as np


def saved_layout_model(source, old=None):
    """Return (model, report) for a saved episode folder; raises if the layout differs from the saved model."""
    from cross_episode_sim.controller.house_scene import make_house
    from cross_episode_sim.evaluation.articulated_scene import copy_saved_physics
    from cross_episode_sim.visuals.baked import sync_baked_colors
    source = Path(source)
    if old is None:
        old = mujoco.MjModel.from_binary_path(str(source/'action_recording/model.mjb'))
    present = {old.joint(j).name for j in range(old.njnt)}
    manifest = json.loads((source/'task_manifest.json').read_text())
    free = [old.body(int(old.jnt_bodyid[j])).name for j in range(old.njnt)
            if old.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and not old.joint(j).name.startswith('robot')]
    dynamic = list(dict.fromkeys(free + list(manifest.get('dynamic_fixtures', []))))

    def freeze_like_saved(spec):
        """Delete authored fixture joints the saved model did not have (datagen froze them)."""
        for body in spec.bodies:
            for joint in list(body.joints):
                if joint.name and joint.name not in present and joint.type != mujoco.mjtJoint.mjJNT_FREE:
                    spec.delete(joint)
    spawn = manifest['robot_spawn']
    model, _, info = make_house(source/'scene.xml', dynamic, spawn[:2], spawn[2] if len(spawn) > 2 else 0.,
                                manifest.get('robot', 'franka_tidybot'), spec_edit=freeze_like_saved)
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
    sync_baked_colors(model)
    return model, dict(baked_visuals=info.get('baked_visuals'))
