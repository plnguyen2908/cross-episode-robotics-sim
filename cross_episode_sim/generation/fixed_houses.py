"""Immutable datagen house bank and privately validated starting poses."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

FILES = ('static_native_scene.xml', 'base_layout.json', 'room_graph.json',
         'base_layout_validation.json', 'resolved_route.json', 'room_doors.json', 'dining_transforms.json')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def portable_digest(path):
    """SHA-256 with this machine's roots written as ${TOKEN}s: equal for a house installed on any machine."""
    from cross_episode_sim.paths import local_roots, portable
    return hashlib.sha256(portable(Path(path).read_text(), local_roots()).encode()).hexdigest()


def house_path(root, split, rooms):
    group = 'test_new_map' if split == 'test_new_map' else 'fine_tuning'
    return Path(root).resolve()/'houses'/group/f'rooms_{rooms}'


def plan_house(path, params):
    from .training_dataset import read, write
    path.mkdir(parents=True, exist_ok=True)
    previous = read(path/'house_config.json')
    if previous is not None and previous != params:
        raise ValueError('Fixed house settings changed: use a new dataset folder')
    write(path/'house_config.json', params)


def observed_floor(scene, output):
    """Private scene-setup geometry, never supplied to learned execution policies."""
    import mujoco
    from types import SimpleNamespace
    from cross_episode_sim.tasks.room_doors import install_room_doors
    from cross_episode_sim.manipulation.locomanip import RoboCasaLocomanip
    spec = mujoco.MjSpec.from_file(str(scene))
    original = spec.compile(); initial = mujoco.MjData(original)
    mujoco.mj_forward(original, initial)
    states = json.loads(Path(scene).with_name('room_doors.json').read_text())
    install_room_doors(spec, states, model=original, data=initial)
    model = spec.compile(); data = mujoco.MjData(model); mujoco.mj_forward(model, data)
    controller = SimpleNamespace(model=model, data=data, bread_bids=set(), output=Path(output))
    nav = RoboCasaLocomanip._base_nav_map(controller)
    return controller, nav


def ensure_house(path):
    """One writer publishes one validated house. Failed episodes cannot replace it."""
    import fcntl
    from .training_dataset import read, write
    from .household_scene import native_house
    from .sampled_house import validate_live_house
    path = Path(path)
    with (path/'.house.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = read(path/'accepted.json')
        if ready:
            # Raw bytes on the machine that built the house; installed copies (scripts/prepare_eval_data.py
            # --datagen) have their paths localized, so they match the portable digests saved with them.
            raw = all(digest(path/name) == sha for name, sha in ready['file_sha256'].items())
            moved = 'portable_sha256' in ready and all(portable_digest(path/name) == sha
                                                       for name, sha in ready['portable_sha256'].items())
            if not raw and not moved:
                raise RuntimeError('An accepted fixed house was modified: '+str(path))
            return ready
        original = read(path/'house_config.json')
        if original is None:
            raise RuntimeError('Missing fixed house plan: '+str(path))
        attempt = 0
        while True:
            candidate = path/'candidates'/f'{attempt:06d}'
            if candidate.exists():
                attempt += 1
                continue
            candidate.mkdir(parents=True)
            params = deepcopy(original)
            params['base_layout']['seed'] = int(np.random.SeedSequence(
                [original['base_layout']['seed'], attempt]).generate_state(1)[0])
            print(f'Fixed house {path.name}: validating candidate {attempt}', flush=True)
            try:
                scene, _ = native_house(candidate, params)
                controller, _ = observed_floor(scene, candidate)
                layout = read(candidate/'room_graph.json')
                validate_live_house(controller, layout, candidate, params['base_layout']['dining_policy'])
            except ValueError as exc:
                # Geometry rejection is resampled BEFORE publishing the fixed house.
                # Missing files, subprocess/import failures and infrastructure errors propagate.
                write(candidate/'rejection.json', dict(reason=str(exc), params=params))
                attempt += 1
                continue
            for name in FILES:
                shutil.copy2(candidate/name, path/name)
            shutil.copy2(candidate/'distance_audit.json', path/'distance_audit.json')
            ready = dict(room_names=[r['name'] for r in layout['rooms']], candidate=str(candidate),
                         file_sha256={name: digest(path/name) for name in FILES},
                         static_validation=True, physical_task_success=False)
            ready['house_id'] = ready['file_sha256']['static_native_scene.xml']
            write(path/'accepted.json', ready)
            return ready


def copy_house(path, output):
    ready = ensure_house(path)
    output = Path(output)
    for name in FILES:
        shutil.copy2(Path(path)/name, output/name)
    shutil.copy2(output/'static_native_scene.xml', output/'scene.xml')
    (output/'fixed_house.json').write_text(json.dumps(dict(source=str(path), **ready), indent=2))
    return output/'scene.xml', json.loads((output/'dining_transforms.json').read_text())


def choose_start(nav, layout, room_index, seed):
    from scipy.ndimage import distance_transform_edt
    room = layout['rooms'][room_index]
    ids = [i for i, name in nav.room_ids_to_name.items() if name == room['floor_body'] or
           room['name'] == 'kitchen' and name == 'floor_backing_room_main']
    scale = float(np.linalg.norm(nav.map_to_world[:2, 0]))
    clearance = distance_transform_edt(nav.occupancy)*scale
    cells = np.argwhere(np.isin(nav.room_map, ids) & (clearance >= .70))
    if not len(cells):
        raise ValueError('No conservative robot starting pose in '+room['name'])
    rng = np.random.default_rng(seed)
    cell = cells[int(rng.integers(len(cells)))]
    xy = (nav.map_to_world @ np.r_[cell, 1.])[:2]
    return [*map(float, xy), float(rng.uniform(-np.pi, np.pi))], room['name']


def spawn_in_room(scene, layout, params, output):
    _, nav = observed_floor(scene, output)
    pose, name = choose_start(nav, layout, params['start_room_index'], params['start_pose_seed'])
    (Path(output)/'robot_start.json').write_text(json.dumps(dict(room=name,
        room_index=params['start_room_index'], pose=pose, clearance_m=.70,
        validation='floor footprint; compiled robot collision validation still required'), indent=2))
    return pose
