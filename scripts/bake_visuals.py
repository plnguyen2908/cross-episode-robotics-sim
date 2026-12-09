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

DEFAULT_BLENDER = os.environ.get('CES_BLENDER_PYTHON', '/nobackup/le/cross-episode-blender-render/.venv-render/bin/python')
OVERLAY_PX_PER_M = {'world': 48, 'body': 256}


def episodes_of(dataset, splits):
    """Every episode a split's videos come from (same rule as scripts/rerender_onboard_videos.py)."""
    out = []
    for split in splits:
        out += [f for f in sorted((Path(dataset)/split/'batches').glob('*/*'))
                if (f/'composite.mp4').exists() and (f/'action_recording/model.mjb').exists()]
    return out


def write_obj(path, verts, faces, uv=None, fuv=None):
    lines = [f'v {x:.9g} {y:.9g} {z:.9g}' for x, y, z in verts]
    if uv is not None:
        lines += [f'vt {u:.9g} {v:.9g}' for u, v in uv]
        lines += [f'f {a+1}/{p+1} {b+1}/{q+1} {c+1}/{r+1}' for (a, b, c), (p, q, r) in zip(faces, fuv)]
    else:
        lines += [f'f {a+1} {b+1} {c+1}' for a, b, c in faces]
    tmp = path.with_suffix('.tmp'); tmp.write_text('\n'.join(lines)+'\n'); tmp.rename(path)


def occluder_entry(scene, g, frame):
    m = scene.m; t = int(m.geom_type[g])
    if frame == 'world':
        pos, mat = scene.d.geom_xpos[g], scene.d.geom_xmat[g]
    else:
        from cross_episode_sim.visuals.baked import _quat_mat
        pos, mat = m.geom_pos[g], _quat_mat(m.geom_quat[g]).reshape(9)
    e = dict(type=t, size=m.geom_size[g].tolist(), pos=list(map(float, pos)), mat=list(map(float, mat)))
    if t == 7:
        i = int(m.geom_dataid[g]); va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]; fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
        e['verts'] = m.mesh_vert[va:va+vn].tolist(); e['faces'] = m.mesh_face[fa:fa+fn].tolist()
    return e


def collect(args):
    """Worker: rebuild one episode's scene and write its missing jobs. Returns (episode, stats) or an error."""
    ep, cache, work = map(Path, args)
    import mujoco
    from cross_episode_sim.visuals import baked
    from cross_episode_sim.evaluation.articulated_scene import _rebuild
    found = {}

    def callback(spec, model, scene):
        jobs = scene.jobs(); found['n'] = len(jobs); missing = [j for j in jobs if not baked._has(cache, j['key'])]
        found['missing'] = len(missing)
        groups = {}
        for job in missing:
            if job['kind'] == 'mesh':
                d = work/'meshes'/job['key']
                if (d/'job.json').exists():
                    continue
                tmp = work/'meshes'/(job['key']+f'.tmp{os.getpid()}'); tmp.mkdir(parents=True, exist_ok=True)
                v, f, uv, fuv = scene.mesh_arrays(job['mesh'])
                write_obj(tmp/'mesh.obj', v, f, uv if job['texture'] is not None else None, fuv)
                if job['texture'] is not None:
                    scene.texture_png(job['texture'], tmp/'texture.png')
                (tmp/'job.json').write_text(json.dumps(dict(key=job["key"], texrepeat=job["texrepeat"], subdiv=job["subdiv"]), default=float))
                try:
                    tmp.rename(d)
                except OSError:   # another worker wrote the same job
                    subprocess.run(['rm', '-rf', str(tmp)])
            else:
                g = job['geom']
                gk = 'world' if job['frame'] == 'world' else f'body{int(model.geom_bodyid[g])}'
                groups.setdefault(gk, dict(frame=job['frame'], boxes=[], near=set()))
                if job['frame'] == 'world':
                    pos, mat = scene.d.geom_xpos[g], scene.d.geom_xmat[g]
                else:
                    pos, mat = model.geom_pos[g], baked._quat_mat(model.geom_quat[g]).reshape(9)
                groups[gk]['boxes'].append(dict(key=job['key'], size=model.geom_size[g].tolist(), pos=list(map(float, pos)),
                                                mat=list(map(float, mat)), drop_bottom=job['drop_bottom']))
                groups[gk]['near'] |= set(job['near'])
        for gk, grp in groups.items():
            occ = [occluder_entry(scene, o, grp['frame']) for o in sorted(grp['near'])]
            out = dict(frame=grp['frame'], offset=baked.OVERLAY_OFFSET, ao_distance=baked.HOUSE_AO_DISTANCE if grp['frame'] == 'world' else baked.PART_AO_DISTANCE,
                       px_per_m=OVERLAY_PX_PER_M[grp['frame']], lift=baked.OVERLAY_LIFT, boxes=grp['boxes'], occluders=occ)
            name = baked._digest(sorted(b['key'] for b in grp['boxes']))
            p = work/'overlays'/f'{name}.json'; p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                tmp = p.with_suffix(f'.tmp{os.getpid()}'); tmp.write_text(json.dumps(out, default=float)); tmp.rename(p)

    try:
        old = mujoco.MjModel.from_binary_path(str(ep/'action_recording/model.mjb'))
        with baked.collecting(callback):
            _rebuild(ep, old)
        return str(ep), found
    except Exception as exc:  # noqa: BLE001 - report the real reason per episode
        return str(ep), dict(error=f'{type(exc).__name__}: {exc}')


def dedupe_overlays(work):
    """Keep each overlay key in one group only (the first one listing it)."""
    seen = set(); removed = 0
    for p in sorted((work/'overlays').glob('*.json')):
        G = json.loads(p.read_text())
        keep = [b for b in G['boxes'] if b['key'] not in seen]
        seen |= {b['key'] for b in keep}
        if not keep:
            p.unlink(); removed += 1
        elif len(keep) < len(G['boxes']):
            G['boxes'] = keep; p.write_text(json.dumps(G))
    return len(seen), removed


def run_blender(script, jobs, cache, gpus, blender, log_dir):
    procs = []
    for w, gpu in enumerate(gpus):
        log = open(log_dir/f'{Path(script).stem}_{w}.log', 'w')
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu))   # nvidia-smi numbering
        procs.append(subprocess.Popen([blender, str(REPO/'scripts/blender'/script), str(jobs), str(cache), f'{w}/{len(gpus)}'],
                                      stdout=log, stderr=subprocess.STDOUT, env=env))
    failed = [f'worker {w} exited with code {p.wait()}' for w, p in enumerate(procs) if p.wait() != 0]
    for w in range(len(gpus)):
        failed += [line.strip() for line in open(log_dir/f'{Path(script).stem}_{w}.log') if line.startswith('FAILED')]
    return failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset'); ap.add_argument('--splits', default='fine_tuning,test_same_map,test_new_map,dev_same_map,dev_new_map')
    ap.add_argument('--episodes', nargs='*', default=[])
    ap.add_argument('--cache', default=None, help='default: CES_BAKED_DIR or <data>/baked_visuals')
    ap.add_argument('--work', default=None, help='job folder (default: <cache>/_jobs)')
    ap.add_argument('--gpus', default='0'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--blender', default=DEFAULT_BLENDER)
    ap.add_argument('--collect-only', action='store_true')
    a = ap.parse_args()
    from cross_episode_sim.visuals.baked import cache_dir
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
    t = time.time()
    failed = run_blender('bake_meshes.py', work/'meshes', cache, gpus, a.blender, work)
    if (work/'overlays').exists():
        failed += run_blender('bake_overlays.py', work/'overlays', cache, gpus, a.blender, work)
    print(f'baked in {time.time()-t:.0f} s; {len(failed)} failed', flush=True)
    for line in failed[:20]:
        print(' ', line)
    sys.exit(1 if failed or errors else 0)


if __name__ == '__main__':
    main()
