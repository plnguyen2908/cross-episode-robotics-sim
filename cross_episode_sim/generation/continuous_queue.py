"""Continuously refill a shared worker pool; no task lanes or batch barriers."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def run_continuous_queue(next_job, run, completed, workers, *, tick=None, tick_interval=5.):
    """Callbacks run on the coordinator except `run`, which runs in worker threads."""
    if workers < 1:
        raise ValueError('workers must be positive')
    if tick is not None and tick_interval <= 0:
        raise ValueError('tick_interval must be positive')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {}
        while True:
            while len(active) < workers:
                job = next_job()
                if job is None:
                    break
                active[pool.submit(run, job)] = job
            if tick is not None:
                tick()
            if not active:
                return
            done, _ = wait(active, timeout=tick_interval if tick is not None else None,
                           return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                # Infrastructure exceptions stop scheduling; ordinary rollout
                # failures must be returned as explicit result dictionaries.
                completed(job, future.result())
