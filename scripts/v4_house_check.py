"""Check that a fixed v4 house can host every task: scene setup only (no physics).

For each task and a few seeds, builds the starting scene in the given house and
reports OK/FAIL with the setup error. A house is usable only if every task has
at least one seed that sets up (tasks fail per seed for object placement; a task
that fails on all seeds means the house cannot host it, e.g. no counter room for
the microwave or for both grocery baskets).

Usage: python scripts/v4_house_check.py <split> <rooms> <house_dir> [seeds=3]
Run with ROBOCASA_DIR, MUJOCO_GL=egl and a GPU (CUDA_VISIBLE_DEVICES/MUJOCO_EGL_DEVICE_ID).
"""
import json
import sys
import tempfile
from pathlib import Path

TASKS = ['set_table', 'clear_and_store', 'prepare_and_serve_meal', 'unpack_and_sort_groceries', 'warm_two_pots']


def check(split, rooms, house, seeds=3):
    from cross_episode_sim.generation import fixed_layout_dataset_v4 as v4
    from cross_episode_sim.generation.composite_pilot import scene_hash
    from cross_episode_sim.generation.composite_scenes import scene_specification
    from cross_episode_sim.generation.episode_setup import initialize_environment
    root = Path('runs/all_open_fixed_v4')
    result = {}
    for task in TASKS:
        rows = []
        for k in range(seeds):
            c = v4.make_config(root, split, task, 970 + k, 123, rooms, k % rooms)
            c['scene']['fixed_house'] = str(Path(house).resolve())
            c['scene_spec_sha256'] = scene_hash(c)
            with tempfile.TemporaryDirectory(dir='/nobackup/le/v4check_runs') as t:
                try:
                    env, _ = initialize_environment(c, scene_specification(c), Path(t))
                    env.close()
                    rows.append('OK')
                except Exception as exc:
                    rows.append('FAIL: ' + str(exc)[:110])
            if rows[-1] == 'OK':
                break  # one good seed is enough to show the house can host the task
        result[task] = rows
    usable = all(any(r == 'OK' for r in rows) for rows in result.values())
    return usable, result


if __name__ == '__main__':
    split, rooms, house = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    usable, result = check(split, rooms, house, seeds)
    print(json.dumps(dict(split=split, rooms=rooms, house=house, usable=usable, tasks=result)), flush=True)
