"""Re-render a dataset's onboard videos (composite.mp4, head_camera.mp4) from each episode's recorded states.

No physics: each frame sets the recorded qpos (action_recording/actions.npz, every 2 ms physics step) and renders
the same panels with the same encoder settings datagen used (tasks.history_views.render_history_views; libx264,
yuv420p, 25 fps). The current renderer settings apply, e.g. robot.cameras.ONBOARD_NEAR_CLIP_M (2026-12-06: the
wrist camera no longer sees through the gripper housing). Outputs go to OUT/<split>/batches/<round>/<episode>/,
or with --in-place replace the episode's own videos (the real files behind any symlink; the old videos can be
re-rendered exactly from the same recording with --visuals plain). Each episode gets onboard_rerender.json;
episodes already rendered with the requested --visuals are skipped.

Default --visuals baked (2026-12-09): the saved layout is rebuilt with Blender-baked visuals
(cross_episode_sim/visuals/saved.py; same joints, physics and colours; with bakes off it renders pixel-identical
to model.mjb). Every bake must be in the cache (scripts/bake_visuals.py), otherwise the episode fails.

  python scripts/rerender_onboard_videos.py --dataset runs/all_open_fixed_v4 --split fine_tuning --out OUT [--gpu 2]
  python scripts/rerender_onboard_videos.py --dataset runs/all_open_fixed_v4 --split fine_tuning --in-place --shard 0/16
  python scripts/rerender_onboard_videos.py ... --check 0,3000   # compare frames with the saved video, write nothing
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FPS = 25


def episodes(dataset, split):
    for folder in sorted((dataset/split/'batches').glob('*/*')):
        if (folder/'composite.mp4').exists() and (folder/'action_recording/actions.npz').exists():
            yield folder


def frame_count(video):
    import imageio.v2 as imageio
    with imageio.get_reader(video) as reader:
        return reader.count_frames()


def writer(path):
    import imageio.v2 as imageio
    return imageio.get_writer(str(path), fps=FPS, codec='libx264', pixelformat='yuv420p',
                              output_params=['-movflags', '+faststart'])


def load_model(folder, visuals):
    """The saved model, or (default) the same layout rebuilt with baked visuals (visuals/saved.py)."""
    import mujoco
    old = mujoco.MjModel.from_binary_path(str(folder/'action_recording/model.mjb'))
    if visuals == 'plain':
        return old, None
    os.environ['CES_VISUALS'] = 'baked'
    from cross_episode_sim.visuals.saved import saved_layout_model
    model, report = saved_layout_model(folder, old)
    bv = report['baked_visuals'] or {}
    if bv.get('missing') or bv.get('mode') != 'baked':
        raise RuntimeError(f'baked visuals incomplete for {folder.name}: {bv} (run scripts/bake_visuals.py first)')
    return model, bv


def render(folder, out, check=None, visuals='baked'):
    import mujoco
    import numpy as np
    from cross_episode_sim.robot.cameras import ONBOARD_NEAR_CLIP_M
    from cross_episode_sim.tasks.history_views import render_history_views
    rec = folder/'action_recording'
    m, baked_report = load_model(folder, visuals); d = mujoco.MjData(m)
    with np.load(rec/'actions.npz') as z:
        T, Q = z['time'].copy(), z['qpos'].copy()
    n = frame_count(folder/'composite.mp4')
    expected = int(np.floor(T[-1]*FPS+1e-6))+1
    if abs(n-expected) > 1:
        raise ValueError(f'{folder.name}: video has {n} frames, recording spans {expected} at {FPS} fps')
    opt = mujoco.MjvOption(); opt.geomgroup[0] = 0; opt.sitegroup[:] = 0  # datagen's onboard render option
    renderer = mujoco.Renderer(m, height=480, width=640)
    c = SimpleNamespace(renderer=renderer, data=d, profile=SimpleNamespace(namespace='robot_0/'), render_scene_option=opt)
    raw = []
    c.record_camera_frames = lambda frames: raw.append(frames[-1])  # head_camera.mp4 = the wrist RGB, as in datagen

    def frame(i):
        k = min(int(np.searchsorted(T, i/FPS-1e-9)), len(T)-1)
        d.qpos[:] = Q[k]; d.qvel[:] = 0; d.time = T[k]; mujoco.mj_forward(m, d)
        raw.clear(); composite = render_history_views(c, record_raw=True)
        return composite, raw[-1]

    if check is not None:
        import imageio.v2 as imageio
        with imageio.get_reader(folder/'composite.mp4') as reader:
            for i in check:
                mine = frame(i)[0].astype(float); orig = np.asarray(reader.get_data(i)).astype(float)
                diff = np.abs(mine-orig)
                print(f'{folder.name} frame {i}: nav row mean abs diff {diff[:480].mean():.2f}, '
                      f'wrist row {diff[480:].mean():.2f} (video compression alone gives ~1.5-2)', flush=True)
        renderer.close(); return None
    if out is None:  # in place: next to the real files behind any symlink
        dst = [Path(os.path.realpath(folder/'composite.mp4')), Path(os.path.realpath(folder/'head_camera.mp4'))]
    else:
        out.mkdir(parents=True, exist_ok=True); dst = [out/'composite.mp4', out/'head_camera.mp4']
    tmp = [x.with_name(x.name+'.rerender_tmp.mp4') for x in dst]
    start = time.monotonic()
    with writer(tmp[0]) as wc, writer(tmp[1]) as wh:
        for i in range(n):
            composite, wrist = frame(i)
            wc.append_data(composite); wh.append_data(wrist)
    renderer.close()
    os.replace(tmp[0], dst[0]); os.replace(tmp[1], dst[1])
    meta = dict(source=str(folder.resolve()), frames=n, fps=FPS, near_clip_m=ONBOARD_NEAR_CLIP_M, visuals=visuals,
                baked_visuals=baked_report,
                physics=False, state_sampling='recorded qpos at the first physics step at or after each frame time',
                wall_seconds=round(time.monotonic()-start, 1))
    meta['files'] = [str(x) for x in dst]
    (Path(os.path.realpath(folder)) if out is None else out).joinpath('onboard_rerender.json').write_text(json.dumps(meta, indent=2))
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--split', default='fine_tuning')
    p.add_argument('--out', type=Path, help='output root (or --in-place)')
    p.add_argument('--in-place', action='store_true', help="replace the dataset's own composite.mp4 / head_camera.mp4")
    p.add_argument('--episodes', nargs='*', help='episode folder names (default: all in the split)')
    p.add_argument('--shard', default='0/1', help='i/n: this process renders every n-th episode starting at i')
    p.add_argument('--gpu', help='EGL device for rendering')
    p.add_argument('--check', help='comma list of frame indices: compare with the saved video and exit')
    p.add_argument('--visuals', choices=('baked', 'plain'), default='baked',
                   help='baked (default): rebuild the saved layout with Blender-baked visuals; plain: the saved model')
    a = p.parse_args()
    if a.gpu is not None:
        os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ['MUJOCO_EGL_DEVICE_ID'] = a.gpu
    if not a.check and bool(a.out) == a.in_place:p.error('give exactly one of --out or --in-place')
    i, n = map(int, a.shard.split('/'))
    todo = [f for f in episodes(a.dataset, a.split) if not a.episodes or f.name in a.episodes][i::n]
    check = [int(x) for x in a.check.split(',')] if a.check else None
    for k, folder in enumerate(todo):
        out = None if a.in_place or a.check else a.out/a.split/'batches'/folder.parent.name/folder.name
        done = (Path(os.path.realpath(folder)) if out is None else out)/'onboard_rerender.json'
        if check is None and done.exists() and json.loads(done.read_text()).get('visuals', 'plain') == a.visuals:
            continue
        try:
            meta = render(folder, out, check, a.visuals)
            if meta:print(f'[{k+1}/{len(todo)}] {folder.parent.name}/{folder.name}: {meta["frames"]} frames in '
                          f'{meta["wall_seconds"]:.0f} s', flush=True)
        except Exception as exc:
            print(f'[{k+1}/{len(todo)}] {folder.parent.name}/{folder.name}: FAILED {type(exc).__name__}: {exc}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
