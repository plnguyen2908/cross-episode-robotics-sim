"""Terminal-only reporting; successful data and coverage remain authoritative."""
from collections import Counter
from tqdm.auto import tqdm


def progress_counts(summary, task, rooms, budget):
    episodes = [e for e in summary['episodes'] if e['task'] == task]
    starts = scenes = 0
    missing = []
    for n in rooms:
        rows = [e for e in episodes if e['room_count'] == n]
        seen = {int(e['start_room_index']) for e in rows}
        starts += len(seen.intersection(range(n)))
        scenes += min(len(rows), max(5, n))
        absent = sorted(set(range(n)) - seen)
        if absent:
            missing.append(f"{n}r:" + ','.join(map(str, absent)))
    seconds = summary['per_task_seconds'].get(task, 0.)
    return dict(seconds=seconds, credited_seconds=min(seconds, budget), successes=len(episodes),
                starts=starts, start_target=sum(rooms), scenes=scenes,
                scene_target=sum(max(5, n) for n in rooms), missing='; '.join(missing) or 'none')


class DatasetProgress:
    """Refresh on the coordinator, including while long episodes are running."""
    def __init__(self, split, tasks, rooms, budget, workers, is_complete):
        self.tasks, self.rooms, self.budget = tasks, rooms, budget
        self.workers, self.is_complete = workers, is_complete
        self.bars = []
        # No ETA: duration completion alone does not imply coverage completion.
        fmt = '{desc}: {percentage:3.0f}%|{bar:12}| [{elapsed}] {postfix}'
        for label, total in [(split + ' duration quota', budget * len(tasks)),
                             *((task, budget) for task in tasks)]:
            self.bars.append(tqdm(total=total, desc=label, position=len(self.bars),
                                  bar_format=fmt, mininterval=1, dynamic_ncols=True))

    def refresh(self, summary, active, failures):
        jobs = Counter(c['task'] for c in active.values())
        counts = {t: progress_counts(summary, t, self.rooms, self.budget) for t in self.tasks}
        done = sum(self.is_complete(summary, t) for t in self.tasks)
        overall = self.bars[0]
        overall.n = sum(c['credited_seconds'] for c in counts.values())
        overall.set_postfix_str(f"tasks={done}/{len(self.tasks)} done | jobs={len(active)}/{self.workers} "
                                f"| kept={sum(c['successes'] for c in counts.values())} "
                                f"fail={sum(failures[t] for t in self.tasks)}", refresh=False)
        for task, bar in zip(self.tasks, self.bars[1:]):
            c = counts[task]
            state = 'done' if self.is_complete(summary, task) else (
                'coverage remaining' if c['seconds'] >= self.budget else 'collecting')
            bar.n = c['credited_seconds']
            bar.set_postfix_str(
                f"{c['seconds']/3600:.2f}/{self.budget/3600:g}h | kept={c['successes']} "
                f"fail={failures[task]} jobs={jobs[task]} | scenes={c['scenes']}/{c['scene_target']} "
                f"starts={c['starts']}/{c['start_target']} | {state}", refresh=False)
        for bar in self.bars:
            bar.refresh()

    def close(self):
        for bar in reversed(self.bars):
            bar.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
