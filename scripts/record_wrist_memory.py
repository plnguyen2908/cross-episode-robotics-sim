"""OFFLINE recording step (run once, like the navigation visual memory in visual_memory_balanced_v4): the history robot's
onboard WRIST RGB-D camera at the moments the manipulation memory looks at, rendered from each history episode's recorded
run through the same onboard sensor model (= what the wrist camera recorded during the demonstration; a real robot
records it directly). User decision 2026-11-27: the memory reads only recorded robot data (commands, joints, SLAM poses)
and recorded onboard camera frames (navigation + wrist, RGB + depth) - never the past scene, object poses/shapes or
contacts at test time. This script is the only place that opens the history episodes' scene recordings.

Frames kept per history episode (10 Hz windows):
  pick         [close-1.2 s, close-0.4 s]   (pre-grasp wrist check, 0.8 s before the fingers close)
  place        [start, start+0.3 s]         (the held object in the hand at the start of the place)
  push_button  [touch-1.2 s, touch-0.4 s]   (touch = the past arm's farthest reach, from its commands)
Output: <out>/<episode>.h5 with time, rgb, depth_m, robot_mask, T_base_optical (per frame), K.

  python scripts/record_wrist_memory.py --out $DATA/memory/wrist_memory [--episodes ...]
(MEMORY_HISTORY_ROOT / MEMORY_ACTIONS_ROOT select the history plan and recorded commands; evaluation/memory_paths.py)
2026-12-06: re-recorded with robot.cameras.ONBOARD_NEAR_CLIP_M (the wrist view no longer sees through the gripper).
2026-12-09: re-recorded with Blender-baked visuals (--visuals baked, the default; same look as the v4 videos).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
WINDOWS = dict(pick=(-1.2, -.4), place=(0., .3), push_button=(-1.2, -.4))
STEP_S = .1


def press_touch_k(pr, seg):
    """absolute command index of the past arm's farthest reach in a press segment (its own commands, FK)"""
    a, b = seg['action_range']; P0 = pr.hand(a)[1]; best = (-1., a)
    for k in range(a, b, 25):
        p = (pr.base_rel(a, k)@np.r_[pr.hand(k)[1], 1.])[:3]; d = float(np.linalg.norm(p-P0))
        if d > best[0]:best = (d, k)
    return best[1]


def wanted_times(pr):
    out = []
    for seg in pr.mem['skills']:
        sk = seg['skill']
        if sk == 'pick':
            kc = pr.closed_k(seg)
            if kc is None:continue
            t_ref = float(pr.ctime[kc])
        elif sk == 'place':t_ref = float(pr.ctime[seg['action_range'][0]])
        elif sk == 'push_button':t_ref = float(pr.ctime[press_touch_k(pr, seg)])
        else:continue
        lo, hi = WINDOWS[sk]
        out += [round(t_ref+x, 3) for x in np.arange(lo, hi+1e-6, STEP_S)]
    return sorted(set(out))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True); p.add_argument('--episodes', nargs='*')
    p.add_argument('--visuals', choices=('baked', 'plain'), default='baked',
                   help='baked (default, 2026-12-09): the saved layout with Blender-baked visuals, as the videos')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    import h5py, mujoco
    from scripts.test_location_matrix import PLAN
    from cross_episode_sim.sensors.onboard import OnboardSensorInterface
    from cross_episode_sim.navigation.memory_object_match import PastRobot
    for ep in (a.episodes or list(PLAN)):
        dst = a.out/f'{ep}.h5'
        if dst.exists():print('skip', ep, flush=True);continue
        w0 = time.monotonic(); src = Path(PLAN[ep]['source'])/'action_recording'
        m = mujoco.MjModel.from_binary_path(str(src/'model.mjb'))
        if a.visuals == 'baked':
            from scripts.rerender_onboard_videos import load_model
            m, _ = load_model(src.parent, 'baked')
        d = mujoco.MjData(m)
        with np.load(src/'actions.npz') as z:T, Q = z['time'].copy(), z['qpos'].copy()
        pr = PastRobot(ep, m); times = wanted_times(pr)
        rgb, depth, mask, Tbo, tt = [], [], [], [], []
        with OnboardSensorInterface(m, d) as s:
            for t in times:
                d.qpos[:] = Q[min(np.searchsorted(T, t), len(T)-1)]; mujoco.mj_forward(m, d)
                c = s.capture(camera_keys=('wrist',)).cameras['wrist']
                rgb.append(c.rgb); depth.append(np.asarray(c.depth_m, np.float32)); mask.append(np.asarray(c.robot_mask, bool))
                Tbo.append(np.asarray(c.T_base_optical)); tt.append(t); K = np.asarray(c.K)
        tmp = dst.with_suffix('.tmp')
        with h5py.File(tmp, 'w') as f:
            f['time'] = np.asarray(tt); f['K'] = K; f['T_base_optical'] = np.asarray(Tbo)
            kw = dict(compression='gzip', compression_opts=4, chunks=True)
            f.create_dataset('rgb', data=np.asarray(rgb), **kw); f.create_dataset('depth_m', data=np.asarray(depth), **kw)
            f.create_dataset('robot_mask', data=np.asarray(mask), **kw)
            f.attrs['source'] = 'onboard wrist camera rendered from the recorded run (offline recording step)'
            f.attrs['windows'] = json.dumps(WINDOWS)
        tmp.rename(dst)
        print('recorded', ep, len(tt), 'frames', f'{dst.stat().st_size/1e6:.0f} MB', f'{time.monotonic()-w0:.0f} s', flush=True)
    return 0


if __name__ == '__main__':raise SystemExit(main())
