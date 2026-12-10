#!/usr/bin/env python
"""Fill the baked-visuals cache (cross_episode_sim/visuals/baked.py) for saved episodes.

Phase 1 rebuilds each episode's scene exactly as evaluation does and writes a Blender job for every visible
mesh or box whose bake is not cached yet (deduplicated by content key across episodes). Phase 2 runs Blender
(scripts/blender/*.py) on the given GPUs. Physics is never involved; the dataset is only read.

  .venv-sift/bin/python scripts/bake_visuals.py --dataset runs/all_open_fixed_v4 --gpus 5,6,7
  .venv-sift/bin/python scripts/bake_visuals.py --episodes runs/.../set_table_000071
"""
import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402



def episodes_of(dataset, splits):
    """Every episode a split's videos come from (same rule as scripts/rerender_onboard_videos.py)."""
    out = []
    for split in splits:
        out += [f for f in sorted((Path(dataset)/split/'batches').glob('*/*'))
                if (f/'task_manifest.json').exists() and (f/'action_recording/actions.npz').exists()]
    return out


def collect(args):
    """Worker: rebuild one episode's scene and write its missing jobs. Returns (episode, stats) or an error."""
    ep, cache, work = map(Path, args)
    import mujoco
    from cross_episode_sim.visuals import baked
    from cross_episode_sim.visuals.bake_jobs import write_jobs
    from cross_episode_sim.evaluation.articulated_scene import _rebuild, _saved, use_saved_mjb
    found = {}

    def callback(spec, model, scene):
        n, missing = write_jobs(scene, model, cache, work)
        found.update(n=n, missing=missing)

    try:
        saved = mujoco.MjModel.from_binary_path(str(ep/'action_recording/model.mjb')) if use_saved_mjb(ep) else None
        old = saved if saved is not None else _saved(ep)[0]   # recorded layout, plain visuals (no jobs)
        stats = {}
        with baked.collecting(callback):
            _rebuild(ep, old)                     # evaluation: all fixture joints, two-knob stove
            stats['eval'] = dict(found)
            from cross_episode_sim.visuals.saved import saved_layout_model
            saved_layout_model(ep, saved)         # offline renders: the recorded layout
            stats['saved'] = dict(found)
        return str(ep), stats
    except Exception as exc:  # noqa: BLE001 - report the real reason per episode
        return str(ep), dict(error=f'{type(exc).__name__}: {exc}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset'); ap.add_argument('--splits', default='fine_tuning,test_same_map,test_new_map,dev_same_map,dev_new_map')
    ap.add_argument('--episodes', nargs='*', default=[])
    ap.add_argument('--cache', default=None, help='default: CES_BAKED_DIR or <data>/baked_visuals')
    ap.add_argument('--work', default=None, help='job folder (default: <cache>/_jobs)')
    ap.add_argument('--gpus', default='0'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--blender', default=None, help='Python with bpy (default CES_BLENDER_PYTHON)')
    ap.add_argument('--collect-only', action='store_true')
    a = ap.parse_args()
    from cross_episode_sim.visuals.baked import cache_dir
    from cross_episode_sim.visuals.bake_jobs import dedupe_overlays, run_blender
    cache = Path(a.cache or cache_dir()).resolve(); cache.mkdir(parents=True, exist_ok=True)
    work = Path(a.work or cache/'_jobs').resolve(); (work/'meshes').mkdir(parents=True, exist_ok=True)
    eps = [Path(e).resolve() for e in a.episodes] + (episodes_of(a.dataset, a.splits.split(',')) if a.dataset else [])
    print(f'{len(eps)} episodes -> {cache}', flush=True)
    t = time.time(); errors = []
    os.environ.setdefault('MUJOCO_GL', 'egl')
    with mp.get_context('spawn').Pool(a.procs, maxtasksperchild=20) as pool:
        for k, (ep, st) in enumerate(pool.imap_unordered(collect, [(e, cache, work) for e in eps]), 1):
            if 'error' in st:
                errors.append((ep, st['error'])); print('ERROR', ep, st['error'], flush=True)
            if k % 25 == 0 or k == len(eps):
                print(f'collected {k}/{len(eps)} ({time.time()-t:.0f} s)', flush=True)
    boxes, dropped = dedupe_overlays(work) if (work/'overlays').exists() else (0, 0)
    meshes = sum(1 for p in (work/'meshes').iterdir() if (p/'job.json').exists() and not (cache/f'{p.name}.obj').exists())
    print(f'jobs: {meshes} meshes, {boxes} box overlays; {len(errors)} episode errors', flush=True)
    if a.collect_only:
        return
    gpus = [g for g in a.gpus.split(',') if g]
    from cross_episode_sim.visuals.bake_jobs import blender_python
    blender = a.blender or blender_python()
    if not blender:
        sys.exit('no Blender Python: pass --blender or set CES_BLENDER_PYTHON')
    t = time.time()
    failed = run_blender('bake_meshes.py', work/'meshes', cache, gpus, blender, work)
    if (work/'overlays').exists():
        failed += run_blender('bake_overlays.py', work/'overlays', cache, gpus, blender, work)
    print(f'baked in {time.time()-t:.0f} s; {len(failed)} failed', flush=True)
    for line in failed[:20]:
        print(' ', line)
    sys.exit(1 if failed or errors else 0)


if __name__ == '__main__':
    main()
