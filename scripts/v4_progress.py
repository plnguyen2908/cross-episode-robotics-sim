"""Read-only v4 generation progress: successes per task vs target, failures, running.

Usage: python scripts/v4_progress.py [runs/all_open_fixed_v4] [--watch SECONDS]
Counts finished successful episodes (kept v3 + new), not wall time.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross_episode_sim.generation.fixed_layout_dataset_v4 import TARGETS  # noqa: E402

TASKS = ['set_table', 'clear_and_store', 'prepare_and_serve_meal', 'unpack_and_sort_groceries', 'warm_two_pots']
SHORT = {'set_table': 'set table', 'clear_and_store': 'clear+store', 'prepare_and_serve_meal': 'meal',
         'unpack_and_sort_groceries': 'groceries', 'warm_two_pots': 'pots'}


def read(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def bar(done, total, width=24):
    filled = min(width, int(width * done / max(total, 1)))
    return '#' * filled + '.' * (width - filled)


def report(root):
    lines = []
    for split, per_task in TARGETS.items():
        ok, failed, configs = Counter(), Counter(), {}
        for batch in sorted((root / split / 'batches').glob('round_*')):
            for c in read(batch / 'batch_configs.json', []):
                configs[c['episode_id']] = c['task']
            results = read(batch / 'results.json', {})
            for eid, task in configs.items():
                folder = batch / eid
                accepted = (not read(folder / 'config.json', {}).get('scene', {}).get('snack_models') and
                            read(folder / 'report.json', {}).get('success') is True and
                            (folder / 'all_open_validation.json').exists())
                if accepted:
                    ok[task] += 1
                elif eid in results and not results[eid].get('success'):
                    failed[task] += 1
        import subprocess
        live = subprocess.run(['pgrep', '-af', '[c]omposite_pilot --worker'], capture_output=True, text=True).stdout
        running = sum(1 for e in configs if f'{split}/batches/round_continuous/{e}/' in live)
        total = sum(min(ok[t], per_task) for t in TASKS)
        lines.append(f'{split:15s} [{bar(total, per_task * 5)}] {total}/{per_task * 5}'
                     f'   failed {sum(failed.values())}   running now {running}')
        for t in TASKS:
            lines.append(f'    {SHORT[t]:12s} [{bar(ok[t], per_task, 16)}] {ok[t]:3d}/{per_task}   failed {failed[t]}')
    return '\n'.join(lines)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    root = Path(args[0] if args else 'runs/all_open_fixed_v4')
    watch = float(sys.argv[sys.argv.index('--watch') + 1]) if '--watch' in sys.argv else None
    while True:
        text = report(root)
        if watch:
            print('\033[2J\033[H' + time.strftime('%H:%M:%S') + '\n' + text, flush=True)
            time.sleep(watch)
        else:
            print(text)
            break
