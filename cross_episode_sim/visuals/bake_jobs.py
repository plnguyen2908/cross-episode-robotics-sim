"""Blender bake jobs for visuals/baked.py: write them, run Blender, and bake a scene's missing keys on demand.

scripts/bake_visuals.py uses these for whole datasets. ``bake_missing`` lets the scene builder bake a new house
the first time it is loaded (datagen): it needs a Python with Blender's ``bpy`` (CES_BLENDER_PYTHON, default the
Blender venv on this machine) and is skipped with a warning when none is found.
"""
import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BLENDER_SCRIPTS = REPO/'scripts'/'blender'
OVERLAY_PX_PER_M = {'world': 48, 'body': 256}
# Python with bpy (pip install bpy). Without one, scene parts missing from the bake cache stay unbaked.
_DEFAULT_BLENDER = str(REPO/'.venv-render'/'bin'/'python')


def blender_python():
    """Python with bpy, or None."""
    path = os.environ.get('CES_BLENDER_PYTHON', _DEFAULT_BLENDER)
    return path if path and Path(path).exists() else None


def write_obj(path, verts, faces, uv=None, fuv=None):
    lines = [f'v {x:.9g} {y:.9g} {z:.9g}' for x, y, z in verts]
    if uv is not None:
        lines += [f'vt {u:.9g} {v:.9g}' for u, v in uv]
        lines += [f'f {a+1}/{p+1} {b+1}/{q+1} {c+1}/{r+1}' for (a, b, c), (p, q, r) in zip(faces, fuv)]
    else:
        lines += [f'f {a+1} {b+1} {c+1}' for a, b, c in faces]
    tmp = path.with_suffix('.tmp'); tmp.write_text('\n'.join(lines)+'\n'); tmp.rename(path)


def occluder_entry(scene, g, frame):
    from cross_episode_sim.visuals.baked import _quat_mat
    m = scene.m; t = int(m.geom_type[g])
    if frame == 'world':
        pos, mat = scene.d.geom_xpos[g], scene.d.geom_xmat[g]
    else:
        pos, mat = m.geom_pos[g], _quat_mat(m.geom_quat[g]).reshape(9)
    e = dict(type=t, size=m.geom_size[g].tolist(), pos=list(map(float, pos)), mat=list(map(float, mat)))
    if t == 7:
        i = int(m.geom_dataid[g]); va, vn = m.mesh_vertadr[i], m.mesh_vertnum[i]; fa, fn = m.mesh_faceadr[i], m.mesh_facenum[i]
        e['verts'] = m.mesh_vert[va:va+vn].tolist(); e['faces'] = m.mesh_face[fa:fa+fn].tolist()
    return e


def write_jobs(scene, model, cache, work, jobs=None):
    """Write Blender jobs for the scene's bakes missing from ``cache`` into ``work``. Returns (n jobs, n missing)."""
    from cross_episode_sim.visuals import baked
    cache, work = Path(cache), Path(work)
    jobs = scene.jobs() if jobs is None else jobs
    missing = [j for j in jobs if not baked._has(cache, j['key'])]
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
            (tmp/'job.json').write_text(json.dumps(dict(key=job['key'], texrepeat=job['texrepeat'], subdiv=job['subdiv']),
                                                   default=float))
            try:
                tmp.rename(d)
            except OSError:   # another worker wrote the same job
                shutil.rmtree(tmp, ignore_errors=True)
        elif job.get('light'):
            g = job['geom']
            groups.setdefault('light', dict(frame='world', boxes=[], near=set(scene.light_occluders), light=True))
            groups['light']['boxes'].append(dict(key=job['key'], size=model.geom_size[g].tolist(),
                                                 pos=list(map(float, scene.d.geom_xpos[g])),
                                                 mat=list(map(float, scene.d.geom_xmat[g])), drop_bottom=False,
                                                 drop_face=job['drop_face']))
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
    for grp in groups.values():
        occ = [occluder_entry(scene, o, grp['frame']) for o in sorted(grp['near'])]
        if grp.get('light'):
            lights, ceiling = scene.light_setup()
            out = dict(baked.LIGHT, mode='light', frame='world', offset=baked.OVERLAY_OFFSET, boxes=grp['boxes'],
                       occluders=occ, lights=lights, ceiling=ceiling)
        else:
            out = dict(frame=grp['frame'], offset=baked.OVERLAY_OFFSET,
                       ao_distance=baked.HOUSE_AO_DISTANCE if grp['frame'] == 'world' else baked.PART_AO_DISTANCE,
                       px_per_m=OVERLAY_PX_PER_M[grp['frame']], lift=baked.OVERLAY_LIFT, boxes=grp['boxes'], occluders=occ)
        name = baked._digest(sorted(b['key'] for b in grp['boxes']))
        p = work/'overlays'/f'{name}.json'; p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            tmp = p.with_suffix(f'.tmp{os.getpid()}'); tmp.write_text(json.dumps(out, default=float)); tmp.rename(p)
    return len(jobs), len(missing)


def dedupe_overlays(work):
    """Keep each overlay key in one group only (the first one listing it)."""
    seen = set(); removed = 0
    for p in sorted((Path(work)/'overlays').glob('*.json')):
        G = json.loads(p.read_text())
        keep = [b for b in G['boxes'] if b['key'] not in seen]
        seen |= {b['key'] for b in keep}
        if not keep:
            p.unlink(); removed += 1
        elif len(keep) < len(G['boxes']):
            G['boxes'] = keep; p.write_text(json.dumps(G))
    return len(seen), removed


def run_blender(script, jobs, cache, gpus, blender, log_dir):
    """Run one Blender script over a job folder with one worker per GPU (nvidia-smi numbering; None = inherit)."""
    procs = []
    for w, gpu in enumerate(gpus):
        log = open(Path(log_dir)/f'{Path(script).stem}_{w}.log', 'w')
        env = dict(os.environ)
        if gpu is not None:
            env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu))
        procs.append(subprocess.Popen([blender, str(BLENDER_SCRIPTS/script), str(jobs), str(cache), f'{w}/{len(gpus)}'],
                                      stdout=log, stderr=subprocess.STDOUT, env=env))
    failed = [f'worker {w} exited with code {p.wait()}' for w, p in enumerate(procs) if p.wait() != 0]
    for w in range(len(gpus)):
        failed += [line.strip() for line in open(Path(log_dir)/f'{Path(script).stem}_{w}.log') if line.startswith('FAILED')]
    return failed


def bake_missing(scene, model, cache, jobs):
    """Bake this scene's missing keys now (one Blender worker). AO parts are serialised across processes by one cache
    lock (scenes share parts); a scene's light bake only by a lock of its own, so different scenes light-bake in
    parallel on their own GPUs (CUDA_VISIBLE_DEVICES of the caller)."""
    import warnings
    blender = blender_python()
    if blender is None:
        warnings.warn('Baked visuals: no Blender Python (CES_BLENDER_PYTHON) to bake new geometry; it stays plain',
                      RuntimeWarning, stacklevel=3)
        return dict(baked_now=0, reason='no blender')
    from cross_episode_sim.visuals import baked
    cache = Path(cache); started = time.monotonic(); total = 0; failed = []
    parts = [('.bake.lock', [j for j in jobs if not j.get('light')])]
    if any(j.get('light') for j in jobs):
        parts.append((f'.light_{scene.light_key}.lock', [j for j in jobs if j.get('light')]))
    for lock_name, part in parts:
        if all(baked._has(cache, j['key']) for j in part):
            continue
        with open(cache/lock_name, 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)              # another process may be baking the same parts
            work = Path(tempfile.mkdtemp(prefix='bake_', dir=cache))
            try:
                _, missing = write_jobs(scene, model, cache, work, part)
                total += missing
                if missing:
                    gpus = [None]
                    if (work/'meshes').exists():
                        failed += run_blender('bake_meshes.py', work/'meshes', cache, gpus, blender, work)
                    if (work/'overlays').exists():
                        failed += run_blender('bake_overlays.py', work/'overlays', cache, gpus, blender, work)
            finally:
                shutil.rmtree(work, ignore_errors=True)
        if lock_name != '.bake.lock':
            (cache/lock_name).unlink(missing_ok=True)
    if failed:
        warnings.warn(f'Baked visuals: {len(failed)} on-demand bakes failed, e.g. {failed[0]}', RuntimeWarning,
                      stacklevel=3)
    print(f'baked visuals: baked {total} new parts in {time.monotonic()-started:.0f} s', file=sys.stderr, flush=True)
    return dict(baked_now=total, failed=len(failed), seconds=round(time.monotonic()-started, 1))
