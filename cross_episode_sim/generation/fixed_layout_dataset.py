"""Fixed houses, mixed scenes, and successful coverage of every starting room."""
import argparse
from collections import Counter, deque
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import all_open_dataset as previous
from . import training_dataset as legacy
from .composite_pilot import TASKS, scene_hash, validate_config
from .fixed_houses import house_path, plan_house
from .task_revisions import DINING_TRANSFERS, goal_keys

PROTOCOL = 'all_open_fixed_v3'
ROOMS = {'fine_tuning': (2, 3, 4, 5), 'test_same_map': (2, 3, 4, 5), 'test_new_map': (6, 7)}
# Successful 1x episode seconds PER TASK, shared across its room counts.
BUDGETS = {'fine_tuning': 5 * 3600., 'test_same_map': 3600., 'test_new_map': 3600.}
SPEC = Path(__file__).resolve().parents[2]/'configs/dataset_protocols/all_open_fixed_v3.yaml'
PREVIOUS_DURATION_SPEC_SHA256 = '40aa3c1ed46e39e9187b99a2968256badc9fce7c49f20b231b0b3e3b2cc2be59'


def duration_increase_only(prior, current):
    """Increasing quotas preserves an existing v3 distribution and its successes."""
    before, after = dict(prior), dict(current)
    old = before.pop('budgets_seconds_per_task', {})
    new = after.pop('budgets_seconds_per_task', {})
    old_hash = before.pop('protocol_sha256', None)
    new_hash = after.pop('protocol_sha256', None)
    return (before == after and prior.get('protocol') == PROTOCOL and
            old_hash in (new_hash, PREVIOUS_DURATION_SPEC_SHA256) and
            set(old) == set(new) == set(ROOMS) and
            all(type(old[k]) in (int, float) and np.isfinite(old[k]) and 0 < old[k] <= new[k] for k in new) and
            any(old[k] < new[k] for k in new))


def seed_for(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def house_parameters(seed, rooms, new_map, minimum_distance):
    c = previous.make_config('test_new_map' if new_map else 'fine_tuning', 'set_table', 0,
                             seed, rooms, minimum_distance=minimum_distance)
    scene = c['scene']
    scene.update(seed=seed_for(seed, int(new_map), rooms, 91), furniture={}, appearance={})
    scene['base_layout'].update(seed=scene['seed'], loop_probability=.5, require_alternate_path=rooms >= 4)
    return scene


def plan_houses(root, seed, minimum_distance):
    for split in ('fine_tuning', 'test_new_map'):
        for rooms in ROOMS[split]:
            path = house_path(root, split, rooms)
            plan_house(path, house_parameters(seed, rooms, split == 'test_new_map', minimum_distance))


def make_config(root, split, task, index, seed, rooms, start_room, parent=None, minimum_distance=6.):
    c = previous.make_config(split, task, index, seed, rooms, minimum_distance=minimum_distance)
    scene = c['scene']
    native = house_parameters(seed, rooms, split == 'test_new_map', minimum_distance)
    for key in ('kitchen_layout', 'kitchen_style', 'base_layout', 'furniture'):
        scene[key] = deepcopy(native[key])
    episode_seed = seed_for(seed, list(ROOMS).index(split), list(TASKS).index(task), rooms, index, 53)
    rng = np.random.default_rng(episode_seed)
    # Scene changes are mixed. No independent quota for each color/theme/asset axis.
    theme = ('warm_home', 'cool_daylight')[index % 2] if split == 'fine_tuning' else 'sage_neutral'
    scene.update(seed=episode_seed, fixed_house=str(house_path(root, split, rooms)),
                 start_room_index=start_room, start_pose_seed=seed_for(episode_seed, 7),
                 allow_start_variation=True, task_revision=DINING_TRANSFERS,
                 asset_instance_set='same_category_alternatives' if index % 2 or split != 'fine_tuning' else 'baseline',
                 appearance=dict(preset=theme, object_rgb=rng.uniform(.2, .85, 3).tolist(),
                                 surface_finish=('matte', 'satin', 'gloss')[index % 3]))
    if parent is not None:
        scene['geometry_reference'] = str(Path(parent).resolve())
        c['parent_episode_id'] = str(Path(parent).resolve())
    if task == 'unpack_and_sort_groceries':
        scene['basket_supports'] = {'purple_basket': 'kitchen_counter', 'orange_basket': 'kitchen_counter'}
    if split != 'fine_tuning':
        # This is only a private oracle validation rollout. Evaluated policies
        # receive the semantic prompt and choose their own actions and routes.
        c['procedure'] = TASKS[task]['procedures'][0]
    c.update(dataset_protocol=PROTOCOL, mixed_scene_id=f'mix_{index:06d}',
             execution_variation=dict(detour_requested=split == 'fine_tuning' and bool(index % 2),
                                      model_chooses=split != 'fine_tuning'),
             oracle_reference_only=split != 'fine_tuning')
    c['goal_keys'] = goal_keys(c, TASKS[task]['goal_keys'])
    c['dataset_sampling'].update(start_room_index=start_room, requested_room_count=rooms)
    c['sampling'] = dict(protocol=PROTOCOL, scene_seed=episode_seed, fixed_house=scene['fixed_house'],
                        controls=['object_instances', 'object_colors', 'theme', 'surface_finish', 'robot_start_pose'])
    c['scene_spec_sha256'] = scene_hash(c)
    from cross_episode_sim.tasks.composites import create_task
    c['instruction'] = create_task(c).make_prompt()
    validate_config(c)
    return c


def room_coverage(summary, task, rooms):
    rows = [e for e in summary['episodes'] if e['task'] == task and e['room_count'] == rooms]
    return len(rows), Counter(e['start_room_index'] for e in rows)


def needs_more(summary, task, split, budget):
    if summary['per_task_seconds'][task] < budget:
        return True
    for rooms in ROOMS[split]:
        count, starts = room_coverage(summary, task, rooms)
        if count < max(5, rooms) or any(starts[i] < 1 for i in range(rooms)):
            return True
    return split == 'fine_tuning' and not set(TASKS[task]['procedures']).issubset(
        summary['coverage'][task]['procedures'])


def next_case(summary, task, split, active=()):
    active = list(active)
    candidates = []
    for rooms in ROOMS[split]:
        count, starts = room_coverage(summary, task, rooms)
        pending = [c for c in active if c['task'] == task and c['scene']['base_layout']['room_count'] == rooms]
        pending_starts = Counter(c['scene']['start_room_index'] for c in pending)
        start = min(range(rooms), key=lambda i: (starts[i]+pending_starts[i], starts[i], i))
        priority = 0 if starts[start]+pending_starts[start] == 0 else 1 if count+len(pending) < max(5, rooms) else 2
        candidates.append((priority, (count+len(pending))/max(5, rooms),
                           sum(c['scene']['base_layout']['room_count'] == rooms for c in active), rooms, start))
    _, _, _, rooms, start = min(candidates)
    return rooms, start


def accepted(folder, config):
    check = legacy.read(folder/'all_open_validation.json', {})
    distance = legacy.read(folder/'distance_audit.json', {})
    return (config.get('dataset_protocol') == PROTOCOL and distance.get('valid') is True and
            all(check.get(key) is True for key in ('all_room_doors_open', 'matches_parent_geometry',
                'matches_parent_start', 'fixed_house_matches', 'starts_in_requested_room')) and
            check.get('room_count') == config['scene']['base_layout']['room_count'] and
            check.get('start_room_index') == config['scene']['start_room_index'] and bool(check.get('scene_identity')))


def collect(root, tasks, budget):
    seen = set()
    def unique(folder, config):
        if not accepted(folder, config):
            return False
        identity = (config['task'], legacy.read(folder/'all_open_validation.json')['scene_identity'])
        if identity in seen:
            return False
        seen.add(identity)
        return True
    summary = legacy.summarize(root, episode_filter=unique)
    for row in summary['episodes']:
        check = legacy.read(root/row['folder']/'all_open_validation.json')
        for key in ('room_count', 'start_room_index', 'start_room', 'scene_identity', 'house_id'):
            row[key] = check[key]
    summary.update(protocol=PROTOCOL, split=root.name)
    for task in tasks:
        details = {}
        for rooms in ROOMS[root.name]:
            count, starts = room_coverage(summary, task, rooms)
            details[str(rooms)] = dict(unique_scenes=count, minimum=max(5, rooms), successful_starts=dict(starts),
                                       missing_start_rooms=[i for i in range(rooms) if not starts[i]])
        summary['coverage'][task]['houses'] = details
        target = root.parent/'tasks'/task/root.name
        episodes = deepcopy([e for e in summary['episodes'] if e['task'] == task])
        for row in episodes:
            for key in ('folder', 'layout_image', 'config', 'prompt', 'calls', 'video'):
                row[key] = os.path.relpath(root/row[key], target)
        legacy.write(target/'manifest.json', dict(task=task, split=root.name, episodes=episodes,
            coverage=details, successful_seconds=summary['per_task_seconds'][task], target_seconds=budget,
            complete=not needs_more(summary, task, root.name, budget),
            model_selects_order_and_route=root.name != 'fine_tuning'))
        ids = {e['id'] for e in episodes}
        legacy.write(target/'objects.json', [dict(r, episodes=sorted(ids.intersection(r['episodes'])))
            for r in legacy.read(root/'objects.json', []) if ids.intersection(r['episodes'])])
    legacy.write(root/'manifest.json', summary)
    return summary


def generate(root, tasks, workers, seed, timeout, minimum_distance, prepare_only=False):
    from .continuous_queue import run_continuous_queue
    from .dataset_cleanup import prune_failed_episodes
    from .dataset_progress import DatasetProgress, progress_counts
    from tqdm.auto import tqdm
    split = root.name; budget = BUDGETS[split]
    summary = collect(root, tasks, budget)
    pending, active, counters, failures = deque(), {}, Counter(), Counter()
    for batch in sorted((root/'batches').glob('round_*')):
        prune_failed_episodes(batch)
        results = legacy.read(batch/'results.json', {})
        for c in legacy.read(batch/'batch_configs.json', []):
            counters[c['task']] = max(counters[c['task']], c['dataset_sampling']['attempt_index']+1)
            if results.get(c['episode_id'], {}).get('success') is False:
                failures[c['task']] += 1
            if not legacy.completed_result(batch/c['episode_id']) and c['episode_id'] not in results:
                pending.append((batch, c))
    parents = legacy.read(root.parent/'fine_tuning'/'manifest.json', {}).get('episodes', [])
    if split == 'test_same_map' and any(not any(e['task'] == t and e['room_count'] == n for e in parents)
                                       for t in tasks for n in ROOMS[split]):
        if prepare_only:
            print('Same-map test deferred until successful fine-tuning parents exist at every room count.', flush=True)
            return summary
        raise ValueError('Same-map tests require successful fine-tuning parents at every task/room count')
    batch = root/'batches'/'round_continuous'; saved = legacy.read(batch/'batch_configs.json', [])
    cursor = 0
    def next_job():
        nonlocal cursor
        if pending:
            job = pending.popleft(); active[job[1]['episode_id']] = job[1]
            return job
        for offset in range(len(tasks)):
            task = tasks[(cursor+offset) % len(tasks)]
            if not needs_more(summary, task, split, budget):
                continue
            cursor = (tasks.index(task)+1) % len(tasks)
            rooms, start = next_case(summary, task, split, active.values())
            parent = None
            if split == 'test_same_map':
                source = next(e for e in parents if e['task'] == task and e['room_count'] == rooms)
                parent = root.parent/'fine_tuning'/source['folder']
            c = make_config(root.parent, split, task, counters[task], seed, rooms, start, parent, minimum_distance)
            counters[task] += 1; saved.append(c); legacy.write(batch/'batch_configs.json', saved)
            active[c['episode_id']] = c
            return batch, c
        return None
    if prepare_only:
        for _ in range(max(workers, len(tasks)*sum(max(5, n) for n in ROOMS[split]))):
            if next_job() is None: break
        return summary
    with DatasetProgress(split, tasks, ROOMS[split], budget, workers,
                         lambda s, t: not needs_more(s, t, split, budget)) as progress:
        def completed(job, result):
            nonlocal summary
            folder, c = job; active.pop(c['episode_id'])
            if result['success'] and not accepted(folder/c['episode_id'], c):
                result.update(success=False, error='fixed_house_or_start_coverage_validation_failed')
            if not result['success']:
                failures[c['task']] += 1
            results = legacy.read(folder/'results.json', {}); results[c['episode_id']] = result
            legacy.write(folder/'results.json', results); prune_failed_episodes(folder)
            summary = collect(root, tasks, budget)
            counts = progress_counts(summary, c['task'], ROOMS[split], budget)
            tqdm.write(f"{c['episode_id']}: {'PASS' if result['success'] else 'FAIL'} | "
                       f"rooms={c['scene']['base_layout']['room_count']} start={c['scene']['start_room_index']} | "
                       f"successful={counts['seconds']/3600:.2f}/{budget/3600:g}h | "
                       f"missing starts={counts['missing']}" +
                       (f" | reason={result.get('error') or 'rollout unsuccessful'}" if not result['success'] else ''))
        run_continuous_queue(next_job, lambda job: legacy.run_dataset_episode(job, timeout), completed, workers,
                             tick=lambda: progress.refresh(summary, active, failures))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--seed', type=int, default=123)
    p.add_argument('--timeout', type=float, default=7200)
    p.add_argument('--minimum-dining-distance', type=float, default=6.)
    p.add_argument('--tasks', choices=list(TASKS), nargs='+', default=list(TASKS))
    p.add_argument('--split', choices=['all', *ROOMS], default='all')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--collect-only', action='store_true')
    a = p.parse_args()
    if a.workers < 1 or not 0 <= a.seed < 1000000 or not np.isfinite(a.minimum_dining_distance) or a.minimum_dining_distance < 0:
        p.error('Invalid worker count, seed, or distance')
    a.tasks = list(dict.fromkeys(a.tasks)); a.output = a.output.resolve(); a.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output/'.dataset.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    settings = dict(protocol=PROTOCOL, seed=a.seed, tasks=a.tasks, minimum_dining_distance=a.minimum_dining_distance,
                    budgets_seconds_per_task=BUDGETS, required_room_counts={k: list(v) for k, v in ROOMS.items()},
                    minimum_unique_scenes='max(5,room_count)', successful_starts_per_room=1,
                    task_revision=DINING_TRANSFERS, protocol_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(),
                    task_defaults={str(path.relative_to(legacy.CONFIGS)): path.read_text()
                                   for group in ('train', 'test_multi_room')
                                   for path in sorted((legacy.CONFIGS/group).glob('*.yaml'))})
    prior = legacy.read(a.output/'dataset_config.json')
    if prior is not None and prior != settings:
        if duration_increase_only(prior, settings):
            archive = a.output/'dataset_config_before_duration_increase.json'
            if not archive.exists(): legacy.write(archive, prior)
            print('Increasing successful duration targets per task: fine-tuning 5h; each test set 1h. '
                  'Keeping saved houses, configurations and successful episodes.', flush=True)
        else:
            p.error('Distribution changed. Use a new output folder; do not resume a random-layout v2 batch as fixed-layout v3.')
    legacy.write(a.output/'dataset_config.json', settings)
    plan_houses(a.output, a.seed, a.minimum_dining_distance)
    if not a.prepare_only and not a.collect_only:
        legacy.configure_runtime()
        from .environment_factory import preflight
        check = preflight(make_config(a.output, 'fine_tuning', a.tasks[0], 0, a.seed, 2, 0))
        if not check['ready']: p.error('; '.join(check['missing']))
    for split in list(ROOMS) if a.split == 'all' else [a.split]:
        root = a.output/split; root.mkdir(exist_ok=True)
        summary = collect(root, a.tasks, BUDGETS[split]) if a.collect_only else generate(
            root, a.tasks, a.workers, a.seed, a.timeout, a.minimum_dining_distance, a.prepare_only)
        legacy.write(root/'status.json', dict(complete=not any(needs_more(summary, t, split, BUDGETS[split]) for t in a.tasks),
                                            coverage=summary['coverage']))
    pools = {s: {r['asset_id'] for r in legacy.read(a.output/s/'objects.json', [])} for s in ROOMS}
    legacy.write(a.output/'asset_overlap.json', {s: sorted(pools['fine_tuning'] & pools[s]) for s in ROOMS if s != 'fine_tuning'})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
