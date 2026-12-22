"""Fixed-layout v4: keeps v3 houses/episodes (four tasks), adds start-location rules, new 3-5 room
new-layout houses, chocolate-bar groceries, episode-count targets and a dev split."""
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

PROTOCOL = 'all_open_fixed_v4'
V3_PROTOCOL = 'all_open_fixed_v3'
ROOMS = {'fine_tuning': (2, 3, 4, 5), 'test_same_map': (2, 3, 4, 5), 'test_new_map': (3, 4, 5),
         'dev_same_map': (2, 3, 4, 5), 'dev_new_map': (3, 4, 5)}
# Successful episodes PER TASK (user totals 500 / 200 / 100 / 25 / 25 over five tasks).
TARGETS = {'fine_tuning': 100, 'test_same_map': 40, 'test_new_map': 20, 'dev_same_map': 5, 'dev_new_map': 5}
BUDGETS = TARGETS  # the generic loop passes this through as the per-task target
DEV = ('dev_same_map', 'dev_new_map')
SAME_MAP = ('test_same_map', 'dev_same_map')
NEW_MAP = ('test_new_map', 'dev_new_map')
KEPT_V3 = {'fine_tuning', 'test_same_map'}
REGENERATED_TASKS = set()
# v3 groceries use the same orange box prop, so they are kept with the prompt
# rewritten to the v4 wording (user, 2026-11-16). Their files are linked except
# config.json and instruction.txt, which are rewritten copies; v3 is never edited.
PROMPT_REWRITTEN_TASKS = {'unpack_and_sort_groceries'}
# Re-rolled new-map houses; each replacement passed scene setup for all five tasks
# (scripts/v4_house_check.py). Rejected: test 5 and dev 5 (no microwave counter),
# test 4 and dev 5 attempt 1 (no room for both grocery baskets).
HOUSE_REROLLS = {('test_new_map', 4): 1, ('test_new_map', 5): 1, ('dev_new_map', 5): 4}
# Chocolate bars were dropped on 2026-11-16 (too long: basket fit and carry-route
# failures); v4 groceries use the authored orange box prop, named in the prompt.
SNACK_MODELS = []
SNACK_LABEL = 'small boxes'
SPEC = Path(__file__).resolve().parents[2]/'configs/dataset_protocols/all_open_fixed_v4.yaml'


def house_path(root, split, rooms):
    group = split if split in NEW_MAP else 'fine_tuning'
    return Path(root).resolve()/'houses'/group/f'rooms_{rooms}'


def import_v3(root, v3_root):
    """Link the kept v3 episodes (four tasks, history + same-layout) into v4 without copying."""
    root, v3_root = Path(root), Path(v3_root).resolve()
    houses = root/'houses'/'fine_tuning'
    if not houses.exists():
        houses.parent.mkdir(parents=True, exist_ok=True)
        houses.symlink_to(v3_root/'houses'/'fine_tuning', target_is_directory=True)
    for split in KEPT_V3:
        batch = root/split/'batches'/'round_v3_import'
        batch.mkdir(parents=True, exist_ok=True)
        configs = []
        for e in legacy.read(v3_root/split/'manifest.json')['episodes']:
            if e['task'] in REGENERATED_TASKS:
                continue
            source = (v3_root/split/e['folder']).resolve()
            config = legacy.read(source/'config.json')
            link = batch/config['episode_id']
            if e['task'] in PROMPT_REWRITTEN_TASKS:
                config = rewrite_v3_prompt(source, link, config)
            elif not link.exists():
                link.symlink_to(source, target_is_directory=True)
            configs.append(config)
        legacy.write(batch/'batch_configs.json', configs)
        legacy.write(batch/'results.json', {c['episode_id']: dict(success=True, imported_from=str(v3_root))
                                            for c in configs})


def rewrite_v3_prompt(source, folder, config):
    """A v4 view of one v3 episode: same files, prompt in v4 wording."""
    from cross_episode_sim.tasks.composites import create_task
    from copy import deepcopy
    new = deepcopy(config)
    new['scene']['snack_label'] = SNACK_LABEL
    new['instruction'] = create_task(new).make_prompt()
    new['prompt_rewritten_from_v3'] = dict(original=config['instruction'], source=str(source))
    folder.mkdir(exist_ok=True)
    for item in source.iterdir():
        link = folder/item.name
        if item.name not in ('config.json', 'instruction.txt') and not link.exists() and not link.is_symlink():
            link.symlink_to(item, target_is_directory=item.is_dir())
    # All split processes import at start: write only when changed, via a
    # private temp file, so simultaneous starts cannot collide.
    for name, text in (('config.json', json.dumps(new, indent=2)), ('instruction.txt', new['instruction'] + '\n')):
        target = folder/name
        try:
            if name == 'config.json' and json.loads(target.read_text()) == new:
                continue
            if name == 'instruction.txt' and target.read_text() == text:
                continue
        except (OSError, ValueError):
            pass
        tmp = folder/f'.{name}.{os.getpid()}.tmp'
        tmp.write_text(text); tmp.replace(target)
    return new


def seed_for(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def house_parameters(seed, rooms, new_map, minimum_distance):
    """new_map: 0 = v3 history houses, 'test_new_map' or 'dev_new_map' = separate unseen houses."""
    c = previous.make_config('test_new_map' if new_map else 'fine_tuning', 'set_table', 0,
                             seed, rooms, minimum_distance=minimum_distance)
    scene = c['scene']
    tag = {0: 0, False: 0, 'test_new_map': 41, 'dev_new_map': 42}[new_map]
    # Re-rolled houses: the first dev 5-room house had no free counter for the
    # meal's microwave (checked 2026-11-15); attempt 1 fits it.
    attempt = HOUSE_REROLLS.get((new_map, rooms), 0)
    house_seed = seed_for(seed, tag, rooms, 91, attempt) if attempt else seed_for(seed, tag, rooms, 91)
    scene.update(seed=house_seed, furniture={}, appearance={})
    scene['base_layout'].update(seed=scene['seed'], loop_probability=.5, require_alternate_path=rooms >= 4)
    return scene


def plan_houses(root, seed, minimum_distance):
    # History/same-map houses are the linked v3 houses; only new-map houses are planned here.
    for split in NEW_MAP:
        for rooms in ROOMS[split]:
            plan_house(house_path(root, split, rooms), house_parameters(seed, rooms, split, minimum_distance))


def make_config(root, split, task, index, seed, rooms, start_room, parent=None, minimum_distance=6.,
                start_policy='v4'):
    base_split = 'test_new_map' if split in NEW_MAP else 'test_same_map' if split in SAME_MAP else 'fine_tuning'
    c = previous.make_config(base_split, task, index, seed, rooms, minimum_distance=minimum_distance)
    scene = c['scene']
    native = house_parameters(seed, rooms, split if split in NEW_MAP else 0, minimum_distance)
    for key in ('kitchen_layout', 'kitchen_style', 'base_layout', 'furniture'):
        scene[key] = deepcopy(native[key])
    # Salted so v4 scenes never repeat a v3 scene seed.
    episode_seed = seed_for(seed, list(ROOMS).index(split), list(TASKS).index(task), rooms, index, 53, 404)
    rng = np.random.default_rng(episode_seed)
    scene.update(seed=episode_seed, fixed_house=str(house_path(root, split, rooms)),
                 start_room_index=start_room, start_pose_seed=seed_for(episode_seed, 7),
                 allow_start_variation=True, task_revision=DINING_TRANSFERS,
                 asset_instance_set='same_category_alternatives' if index % 2 or split != 'fine_tuning' else 'baseline',
                 appearance=dict(surface_finish=('matte', 'satin', 'gloss')[index % 3]))
    rng.uniform(.2, .85, 3)   # the old object_rgb draw, kept so the later draws stay where they were
    # Realistic Blender looks by default (user, 2026-12-21): one sampled look seed drives the real floor/wall/
    # cabinet finishes, light bake, room dressing, real furniture models, added furniture for every room and the
    # approved textured task objects (generation/appearance.py). Replaces the old flat colour themes; a new look
    # is a new distribution, so write new batches to a fresh folder.
    look = seed_for(episode_seed, 17) % 2**31
    scene['appearance']['realistic'] = look
    scene['ground_furniture'] = True
    scene['furnish'] = look
    if parent is not None:
        scene['geometry_reference'] = str(Path(parent).resolve())
        c['parent_episode_id'] = str(Path(parent).resolve())
    if task == 'unpack_and_sort_groceries':
        scene['basket_supports'] = {'purple_basket': 'kitchen_counter', 'orange_basket': 'kitchen_counter'}
        if SNACK_MODELS:
            scene['snack_models'] = list(SNACK_MODELS)
        scene['snack_label'] = SNACK_LABEL
    # 'v4' samples counter/drawer/fridge starts per object; 'open' keeps every object on open surfaces.
    if start_policy == 'v4':
        scene['start_location_policy'] = 'v4'
        scene['start_rules_rev'] = 2  # one drawer cup at most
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
                        controls=['object_instances', 'realistic_look', 'surface_finish', 'robot_start_pose',
                                  'start_locations'])
    c['scene_spec_sha256'] = scene_hash(c)
    from cross_episode_sim.tasks.composites import create_task
    c['instruction'] = create_task(c).make_prompt()
    validate_config(c)
    return c


def room_coverage(summary, task, rooms):
    rows = [e for e in summary['episodes'] if e['task'] == task and e['room_count'] == rooms]
    return len(rows), Counter(e['start_room_index'] for e in rows)


def open_start(config):
    """True when no object covered by the v4 start rules starts in a drawer/fridge.

    Objects that always start in a container by task definition (the meal's
    cold drink in the fridge) do not count against an open-surface start.
    """
    from .composite_scenes import scene_specification, CONTAINER_KIND
    chosen = scene_specification(config).get('start_locations', {})
    return not any(s in CONTAINER_KIND for s in chosen.values())


def episode_count(summary, task):
    return sum(e['task'] == task for e in summary['episodes'])


def needs_more(summary, task, split, budget, active=0):
    """More episodes are needed only while accepted + running stays below the target.

    Main splits also continue until house/start-room coverage is met (that is
    reached long before the per-task targets). Dev never exceeds its target;
    its open-surface episode is placed inside the target by next_job.
    """
    if episode_count(summary, task) + active < budget:
        return True
    if split in DEV or episode_count(summary, task) >= budget:
        return False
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
    if config['scene'].get('snack_models'):
        return False  # chocolate-bar groceries were dropped on 2026-11-16
    imported = config.get('dataset_protocol') == V3_PROTOCOL and folder.parent.name == 'round_v3_import'
    return ((config.get('dataset_protocol') == PROTOCOL or imported) and distance.get('valid') is True and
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
        row['open_start'] = open_start(legacy.read(root/row['config']))
        row['source_protocol'] = legacy.read(root/row['config']).get('dataset_protocol')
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
    def missing_parents():
        rows = legacy.read(root.parent/'fine_tuning'/'manifest.json', {}).get('episodes', [])
        return rows, [(t, n) for t in tasks for n in ROOMS[split]
                      if not any(e['task'] == t and e['room_count'] == n for e in rows)]
    parents, missing = missing_parents()
    if split in SAME_MAP and missing:
        if prepare_only:
            print('Same-map split deferred until successful fine-tuning parents exist at every room count.', flush=True)
            return summary
        # Same-map scenes reuse a history episode per task and room count. Wait for the
        # history process (run in parallel) to produce them instead of failing.
        import time
        while missing:
            print(f'{split}: waiting for history episodes at {missing}', flush=True)
            time.sleep(300)
            parents, missing = missing_parents()
    batch = root/'batches'/'round_continuous'; saved = legacy.read(batch/'batch_configs.json', [])
    cursor = 0
    def next_job():
        nonlocal cursor
        def running(task):
            return sum(1 for x in active.values() if x['task'] == task)
        while pending:
            job = pending.popleft()
            # Re-check queued configs: never run one for a task already at target.
            if not needs_more(summary, job[1]['task'], split, budget, running(job[1]['task'])):
                tqdm.write(f"{job[1]['episode_id']}: skipped, {job[1]['task']} already at target")
                continue
            active[job[1]['episode_id']] = job[1]
            return job
        for offset in range(len(tasks)):
            task = tasks[(cursor+offset) % len(tasks)]
            if not needs_more(summary, task, split, budget, running(task)):
                continue
            cursor = (tasks.index(task)+1) % len(tasks)
            rooms, start = next_case(summary, task, split, active.values())
            parent = None
            if split in SAME_MAP:
                source = next(e for e in parents if e['task'] == task and e['room_count'] == rooms)
                parent = root.parent/'fine_tuning'/source['folder']
            policy = 'v4'
            if split in DEV and not any(e.get('open_start') for e in summary['episodes'] if e['task'] == task) \
                    and not any(x['task'] == task and open_start(x) for x in active.values()):
                policy = 'open'
            c = make_config(root.parent, split, task, counters[task], seed, rooms, start, parent, minimum_distance,
                            start_policy=policy)
            counters[task] += 1; saved.append(c); legacy.write(batch/'batch_configs.json', saved)
            active[c['episode_id']] = c
            return batch, c
        return None
    if prepare_only:
        for _ in range(max(workers, len(tasks)*sum(max(5, n) for n in ROOMS[split]))):
            if next_job() is None: break
        return summary
    import contextlib
    class _Quiet:
        def refresh(self, *a): pass
    with contextlib.nullcontext(_Quiet()) as progress:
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
                       f"successful={episode_count(summary, c['task'])}/{budget} episodes | "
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
    p.add_argument('--import-v3', type=Path, default=Path('runs/all_open_fixed_v3'),
                   help='v3 dataset whose four-task history/same-layout episodes are kept')
    p.add_argument('--collect-only', action='store_true')
    a = p.parse_args()
    if a.workers < 1 or not 0 <= a.seed < 1000000 or not np.isfinite(a.minimum_dining_distance) or a.minimum_dining_distance < 0:
        p.error('Invalid worker count, seed, or distance')
    a.tasks = list(dict.fromkeys(a.tasks)); a.output = a.output.resolve(); a.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    # One process per split: separate splits (e.g. new-map tests next to history) may run in parallel.
    lock = (a.output/f'.dataset.{a.split}.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if a.split == 'all':
        others = [s for s in ROOMS if (a.output/f'.dataset.{s}.lock').exists()]
        for s in others:
            probe = (a.output/f'.dataset.{s}.lock').open('a')
            try: fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(probe, fcntl.LOCK_UN)
            except BlockingIOError: p.error(f'Split {s} is already running in another process')
    settings = dict(protocol=PROTOCOL, seed=a.seed, tasks=a.tasks, minimum_dining_distance=a.minimum_dining_distance,
                    successful_episodes_per_task=TARGETS, required_room_counts={k: list(v) for k, v in ROOMS.items()},
                    minimum_unique_scenes='max(5,room_count) (main splits)', successful_starts_per_room='1 (main splits)',
                    kept_from=str(a.import_v3.resolve()), snack_models=SNACK_MODELS, snack_label=SNACK_LABEL, start_location_policy='v4',
                    task_revision=DINING_TRANSFERS, protocol_sha256=hashlib.sha256(SPEC.read_bytes()).hexdigest(),
                    task_defaults={str(path.relative_to(legacy.CONFIGS)): path.read_text()
                                   for group in ('train', 'test_multi_room')
                                   for path in sorted((legacy.CONFIGS/group).glob('*.yaml'))})
    prior = legacy.read(a.output/'dataset_config.json')
    if prior is not None and prior != settings:
        p.error('Distribution changed. Use a new output folder.')
    if prior is None:
        # Several split processes start together: write via a private temp file.
        tmp = a.output/f'dataset_config.json.{os.getpid()}.tmp'
        tmp.write_text(json.dumps(settings, indent=2)); tmp.replace(a.output/'dataset_config.json')
    import_v3(a.output, a.import_v3)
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
    tmp = a.output/f'asset_overlap.json.{os.getpid()}.tmp'
    tmp.write_text(json.dumps({s: sorted(pools['fine_tuning'] & pools[s]) for s in ROOMS if s != 'fine_tuning'}, indent=2))
    tmp.replace(a.output/'asset_overlap.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
