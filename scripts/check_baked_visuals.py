#!/usr/bin/env python
"""Check baked visuals on one saved episode, loaded through evaluation's load_saved_scene.

1. Physics: the plain and baked loads must have identical physical parameters for every original element,
   and stepping both from the saved initial state with the recorded controls must give bit-identical qpos.
2. Look: a side-by-side video (plain | baked) of the navigation and wrist cameras replaying recorded states.
3. Speed: ms per 640x480 frame for both.

  MUJOCO_GL=egl .venv-sift/bin/python scripts/check_baked_visuals.py <episode> --out check.mp4 --segments 2-24,40-73
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

CAMERAS = ('robot_0/navigation_cam', 'robot_0/wrist_cam')


def load(ep, mode):
    os.environ['CES_VISUALS'] = mode
    from cross_episode_sim.evaluation.articulated_scene import load_saved_scene
    import cross_episode_sim.controller.house_scene as hs
    captured = {}
    orig = hs._make_house

    def spy(*a, **k):
        r = orig(*a, **k); captured['report'] = r[2]; return r
    hs._make_house = spy
    try:
        model, data, report = load_saved_scene(ep)
    finally:
        hs._make_house = orig
    return model, data, captured.get('report', {}).get('baked_visuals')


def physics_check(p, b, pd, bd, steps):
    from cross_episode_sim.evaluation.articulated_scene import _element_maps, _physical_fields
    maps = _element_maps(p, b); diff = []
    for kind, mapping in maps.items():
        if not mapping:
            continue
        src = np.fromiter(mapping.keys(), int); dst = np.fromiter(mapping.values(), int)
        if kind in ('body', 'jnt', 'dof', 'actuator', 'tendon', 'eq') and len(mapping) != {'body': p.nbody, 'jnt': p.njnt, 'dof': p.nv,
                                                                       'actuator': p.nu, 'tendon': p.ntendon, 'eq': p.neq}[kind]:
            diff.append(f'{kind} count')
        for name in _physical_fields(p, kind):
            if name in ('geom_rgba', 'geom_group'):
                continue
            if not np.array_equal(getattr(p, name)[src], getattr(b, name)[dst], equal_nan=True):
                diff.append(name)
    extra = [g for g in range(b.ngeom) if g not in set(maps['geom'].values())]
    bad_extra = [b.geom(g).name for g in extra if b.geom_contype[g] or b.geom_conaffinity[g] or b.geom_rgba[g, 3] < 0]
    masses_equal = np.array_equal(p.body_mass, b.body_mass) and np.array_equal(p.body_inertia, b.body_inertia)
    qd = []
    for _ in range(steps):
        mujoco.mj_step(p, pd); mujoco.mj_step(b, bd)
        qd.append(float(np.abs(pd.qpos - bd.qpos).max()))
    return dict(param_diffs=sorted(set(diff)), extra_geoms=len(extra), colliding_extra=bad_extra,
                body_mass_inertia_equal=bool(masses_equal), steps=steps, max_qpos_diff=max(qd), contacts=(pd.ncon, bd.ncon))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('episode'); ap.add_argument('--out', required=True)
    ap.add_argument('--segments', default='0-20', help='seconds, e.g. 2-24,40-73')
    ap.add_argument('--fps', type=int, default=15); ap.add_argument('--steps', type=int, default=500)
    a = ap.parse_args()
    ep = Path(a.episode).resolve()
    p, pd, _ = load(ep, 'plain'); b, bd, rep = load(ep, 'baked')
    print('baked visuals:', rep, flush=True)
    ph = physics_check(p, b, pd, bd, a.steps)
    ok = not ph['param_diffs'] and not ph['colliding_extra'] and ph['body_mass_inertia_equal'] and ph['max_qpos_diff'] == 0
    print('PHYSICS', 'IDENTICAL' if ok else 'DIFFERS', ph, flush=True)
    # replay recorded states
    p, pd, _ = load(ep, 'plain'); b, bd, _ = load(ep, 'baked')
    saved = mujoco.MjModel.from_binary_path(str(ep/'action_recording/model.mjb'))
    z = np.load(ep/'action_recording/actions.npz'); T, Q = z['time'], z['qpos']

    def index(model):
        src, dst = [], []
        for j in range(saved.njnt):
            k = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, saved.joint(j).name)
            if k < 0:
                continue
            w = {0: 7, 1: 4}.get(int(saved.jnt_type[j]), 1)
            src += range(saved.jnt_qposadr[j], saved.jnt_qposadr[j]+w); dst += range(model.jnt_qposadr[k], model.jnt_qposadr[k]+w)
        return np.array(src), np.array(dst)
    ip, ib = index(p), index(b)
    rp, rb = mujoco.Renderer(p, 480, 640), mujoco.Renderer(b, 480, 640)
    opt = mujoco.MjvOption(); opt.geomgroup[0] = 0; opt.sitegroup[:] = 0
    from cross_episode_sim.robot.cameras import set_onboard_near_clip
    for m in (p, b):
        set_onboard_near_clip(m)
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    times = []
    for seg in a.segments.split(','):
        s, e = map(float, seg.split('-')); times += list(np.arange(s, e, 1/a.fps))
    w = imageio.get_writer(a.out, fps=a.fps, codec='libx264', quality=8, macro_block_size=8)
    ms = {'plain': [], 'baked': []}
    for t in times:
        k = min(int(np.searchsorted(T, t)), len(T)-1)
        rows = []
        for name, m, d, r, (src, dst) in (('plain', p, pd, rp, ip), ('baked', b, bd, rb, ib)):
            d.qpos[dst] = Q[k][src]; mujoco.mj_forward(m, d); views = []
            for cam in CAMERAS:
                t0 = time.perf_counter(); r.update_scene(d, cam, opt); img = r.render(); ms[name].append(time.perf_counter()-t0)
                views.append(img)
            row = Image.fromarray(np.concatenate(views, 1)); ImageDraw.Draw(row).text((8, 6), name, fill=(255, 255, 0))
            rows.append(np.asarray(row))
        w.append_data(np.concatenate(rows, 0))
    w.close()
    print({k: f'{1000*np.median(v):.1f} ms/frame' for k, v in ms.items()}, 'wrote', a.out, len(times), 'frames', flush=True)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
