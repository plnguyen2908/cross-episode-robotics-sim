"""Navigation occupancy depends on all articulated fixtures, not just room doors."""
import mujoco


def fixture_signature(model, data):
    return tuple((model.joint(i).name, round(float(data.qpos[model.jnt_qposadr[i]]), 3))
                 for i in range(model.njnt)
                 if model.jnt_type[i] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
                 and not (model.joint(i).name or '').startswith('robot_0/'))
