"""All-open datasets with per-task successful room-count coverage and scene pairing."""
import argparse
from collections import Counter, deque
from copy import deepcopy
import hashlib
import os
from pathlib import Path

import numpy as np

from . import training_dataset as legacy
from .composite_pilot import TASKS, scene_hash, validate_config

PROTOCOL = 'all_open_v2'
ROOMS = {'fine_tuning': (2, 3, 4, 5), 'test_same_map': (), 'test_new_map': (6, 7)}
BUDGETS = {'fine_tuning': 3600., 'test_same_map': 900., 'test_new_map': 900.}
SPEC = Path(__file__).resolve().parents[2]/'configs/dataset_protocols/all_open_v2.yaml'


def coverage(summary, task):
    return Counter(row['room_count'] for row in summary['episodes'] if row['task'] == task)


def needs_more(summary, task, split, budget):
    return (summary['per_task_seconds'][task] < budget or
            any(coverage(summary, task)[n] < 1 for n in ROOMS[split]) or
            not set(TASKS[task]['procedures']).issubset(summary['coverage'][task]['procedures']))


def next_room(summary, task, split, active=()):
    """Pending attempts balance scheduling but never satisfy successful coverage."""
    counts = coverage(summary, task)
    pending = Counter(c['scene']['base_layout']['room_count'] for c in active if c['task'] == task)
    return min(ROOMS[split], key=lambda n: (counts[n]+pending[n], counts[n], n))


def make_config(split, task, index, seed, rooms, *, parent=None, minimum_distance=6.):
    domain = list(ROOMS).index(split)
    master = int(np.random.SeedSequence([seed, domain, list(TASKS).index(task), index]).generate_state(1)[0])
    # Reuse qualified task defaults, then replace the legacy dataset controls.
    c = legacy.episode_config('train' if split != 'test_new_map' else 'test_multi_room', task, index, seed)
    scene = c['scene']
    scene['seed'] = master
    scene['all_open_dataset'] = True
    scene['room_doors'] = {}
    c['room_route'] = 'default'
    scene['base_layout'].update(profile='two_rooms' if rooms == 2 else 'growth', room_count=rooms,
        seed=master, route='default', room_area=54., loop_probability=.15,
        dining_policy=dict(minimum_distance_m=minimum_distance, farthest=split == 'test_new_map'))
    if parent:
        parent = Path(parent).resolve()
        original = legacy.read(parent/'config.json')
        # Preserve every geometry-affecting scene parameter, not just its seed.
        scene = deepcopy(original['scene'])
        scene['matched_scene'] = str(parent)
        scene['asset_instance_set'] = 'same_category_alternatives'
        scene['appearance'] = {'preset': 'sage_neutral'}
        c['scene'] = scene
        c['parent_episode_id'] = str(parent)
    elif split == 'test_new_map':
        scene['appearance'] = {'preset': 'sage_neutral'}
    c['dataset_protocol'] = PROTOCOL
    c['dataset_split'] = split
    c['episode_id'] = f'{task}_{index:06d}'
    c['dataset_sampling'] = dict(master_seed=master, attempt_index=index,
        procedure_schedule=c['procedure'], route_schedule='default', requested_room_count=rooms)
    c['sampling'] = dict(protocol=PROTOCOL, seed=master, room_count=rooms,
                        parent_episode=c.get('parent_episode_id'))
    c['scene_spec_sha256'] = scene_hash(c)
    validate_config(c)
    from cross_episode_sim.tasks.composites import create_task
    c['instruction'] = create_task(c).make_prompt()
    return c


def accepted(folder, config):
    check = legacy.read(folder/'all_open_validation.json', {})
    distance = legacy.read(folder/'distance_audit.json', {})
    return (config.get('dataset_protocol') == PROTOCOL and check.get('all_room_doors_open') is True
            and check.get('matches_parent_geometry') is True and check.get('matches_parent_start') is True
            and distance.get('valid') is True
            and check.get('room_count') == config['scene']['base_layout']['room_count'])


def collect(root, tasks, budget):
    summary = legacy.summarize(root, episode_filter=accepted)
    for row in summary['episodes']:
        folder = root/row['folder']
        check = legacy.read(folder/'all_open_validation.json')
        row.update(room_count=check['room_count'], static_geometry_fingerprint=check['static_geometry_fingerprint'],
                   parent_episode=check['parent_episode'], distance_audit=str((folder/'distance_audit.json').relative_to(root)))
    summary.update(protocol=PROTOCOL, split=root.name, target_seconds_per_task=budget)
    for task in tasks:
        summary['coverage'][task]['room_counts'] = dict(coverage(summary, task))
        summary['coverage'][task]['required_room_counts'] = list(ROOMS[root.name])
        target = root.parent/'tasks'/task/root.name
        rows = deepcopy([r for r in summary['episodes'] if r['task'] == task])
        for row in rows:
            for key in ('folder', 'layout_image', 'config', 'prompt', 'calls', 'video', 'distance_audit'):
                row[key] = os.path.relpath(root/row[key], target)
        legacy.write(target/'manifest.json', dict(task=task, split=root.name, episodes=rows,
            successful_seconds=summary['per_task_seconds'][task], target_seconds=budget,
            coverage=summary['coverage'][task], complete=not needs_more(summary, task, root.name, budget)))
        ids = {r['id'] for r in rows}
        objects = [dict(r, episodes=sorted(ids.intersection(r['episodes'])))
                   for r in legacy.read(root/'objects.json', []) if ids.intersection(r['episodes'])]
        legacy.write(target/'objects.json', objects)
    legacy.write(root/'manifest.json', summary)
    return summary


def generate(root, tasks, budget, workers, seed, timeout, minimum_distance, prepare_only=False):
    from .continuous_queue import run_continuous_queue
    from .dataset_cleanup import prune_failed_episodes
    from tqdm.auto import tqdm
    split = root.name
    summary = collect(root, tasks, budget)
    pending, active = deque(), {}
    counters = Counter()
    for batch in sorted((root/'batches').glob('round_*')):
        prune_failed_episodes(batch)
        results = legacy.read(batch/'results.json', {})
        for c in legacy.read(batch/'batch_configs.json', []):
            counters[c['task']] = max(counters[c['task']], c['dataset_sampling']['attempt_index']+1)
            if not legacy.completed_result(batch/c['episode_id']) and c['episode_id'] not in results:
                pending.append((batch, c))
    parents = legacy.read(root.parent/'fine_tuning'/'manifest.json', {}).get('episodes', [])
    parents = [r for r in parents if (root.parent/'fine_tuning'/r['folder']/'static_native_scene.xml').exists()]
    if split == 'test_same_map' and any(not any(r['task'] == task for r in parents) for task in tasks):
        if prepare_only:
            print('test_same_map deferred: needs successful fine-tuning parent scenes.', flush=True)
            return summary
        raise ValueError('Generate successful fine-tuning parents for every selected task first')
    batch = root/'batches'/'round_continuous'
    saved = legacy.read(batch/'batch_configs.json', [])
    cursor = 0

    def next_job():
        nonlocal cursor
        if pending:
            job = pending.popleft()
            active[job[1]['episode_id']] = job[1]
            return job
        for offset in range(len(tasks)):
            task = tasks[(cursor+offset) % len(tasks)]
            if not needs_more(summary, task, split, budget):
                continue
            cursor = (tasks.index(task)+1) % len(tasks)
            index = counters[task]
            parent = None
            if split == 'test_same_map':
                options = [r for r in parents if r['task'] == task]
                row = options[index % len(options)]
                rooms = row['room_count']
                parent = root.parent/'fine_tuning'/row['folder']
            else:
                rooms = next_room(summary, task, split, active.values())
            c = make_config(split, task, index, seed, rooms, parent=parent, minimum_distance=minimum_distance)
            counters[task] += 1
            saved.append(c)
            legacy.write(batch/'batch_configs.json', saved)
            active[c['episode_id']] = c
            return batch, c
        return None

    if prepare_only:
        # At least one saved initial candidate for every task/count; no simulator.
        for _ in range(max(workers, len(tasks)*len(ROOMS[split]))):
            if next_job() is None:
                break
        return summary
    with tqdm(total=budget*len(tasks)/60, initial=summary['successful_seconds']/60,
              desc=split+' successful minutes', unit='min') as progress:
        def completed(job, result):
            nonlocal summary
            job_batch, c = job
            active.pop(c['episode_id'])
            if result['success'] and not accepted(job_batch/c['episode_id'], c):
                result.update(success=False, error='all_open_dataset_validation_failed')
            results = legacy.read(job_batch/'results.json', {})
            results[c['episode_id']] = result
            legacy.write(job_batch/'results.json', results)
            prune_failed_episodes(job_batch)
            previous = summary['successful_seconds']
            summary = collect(root, tasks, budget)
            progress.update((summary['successful_seconds']-previous)/60)
            for task in tasks:
                tqdm.write(f"{split}/{task}: {summary['per_task_seconds'][task]/60:.1f}/{budget/60:g} min; "
                           f"successful rooms {dict(coverage(summary, task))}; required {list(ROOMS[split])}")
            tqdm.write(c['episode_id']+(': PASS' if result['success'] else ': FAIL; replacement if quota/coverage incomplete'))
        run_continuous_queue(next_job, lambda job: legacy.run_dataset_episode(job, timeout), completed, workers)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--timeout', type=float, default=7200)
    p.add_argument('--split', choices=['all', *ROOMS], default='all')
    p.add_argument('--tasks', nargs='+', choices=list(TASKS), default=list(TASKS))
    p.add_argument('--minimum-dining-distance', type=float, default=6., help='Shortest furnished floor path in metres')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--collect-only', action='store_true')
    a = p.parse_args()
    if a.workers < 1 or not 0 <= a.seed < 1000000 or a.minimum_dining_distance < 0:
        p.error('Require workers >= 1, seed in [0,1000000), and nonnegative dining distance')
    a.tasks = list(dict.fromkeys(a.tasks))
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output/'.dataset.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    settings = dict(protocol=PROTOCOL, seed=a.seed, tasks=a.tasks, budgets_seconds_per_task=BUDGETS,
                    required_successful_room_counts=ROOMS, minimum_dining_distance_m=a.minimum_dining_distance,
                    protocol_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(),
                    task_defaults={str(path.relative_to(legacy.CONFIGS)): path.read_text()
                                   for split in ('train', 'test_multi_room')
                                   for path in sorted((legacy.CONFIGS/split).glob('*.yaml'))})
    # Normalize tuples to their JSON representation for exact resume comparisons.
    import json
    settings = json.loads(json.dumps(settings))
    prior = legacy.read(a.output/'dataset_config.json')
    if prior is not None and prior != settings:
        p.error('Different saved dataset distribution; use a new output directory')
    legacy.write(a.output/'dataset_config.json', settings)
    if not a.prepare_only and not a.collect_only:
        legacy.configure_runtime()
        from .environment_factory import preflight
        check = preflight(make_config('fine_tuning', a.tasks[0], 0, a.seed, 2,
                                     minimum_distance=a.minimum_dining_distance))
        if not check['ready']:
            p.error('Dataset prerequisite failure: '+'; '.join(check['missing']))
    for split in list(ROOMS) if a.split == 'all' else [a.split]:
        root = a.output/split
        root.mkdir(exist_ok=True)
        summary = collect(root, a.tasks, BUDGETS[split]) if a.collect_only else generate(
            root, a.tasks, BUDGETS[split], a.workers, a.seed, a.timeout, a.minimum_dining_distance, a.prepare_only)
        legacy.write(root/'status.json', dict(complete=not any(needs_more(summary, t, split, BUDGETS[split]) for t in a.tasks),
                                            target_seconds_per_task=BUDGETS[split], coverage=summary['coverage']))
    pools = {s: {r['asset_id'] for r in legacy.read(a.output/s/'objects.json', [])} for s in ROOMS}
    legacy.write(a.output/'asset_overlap.json', dict(shared_asset_ids={s: sorted(pools['fine_tuning'] & pools[s])
        for s in ROOMS if s != 'fine_tuning'}, note='Alternative qualified pools can overlap. Do not claim disjoint object IDs without inspecting this audit.'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
