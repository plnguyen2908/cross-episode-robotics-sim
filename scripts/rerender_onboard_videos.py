"""Render each episode's onboard camera streams from its recorded states (format of 2026-12-09, docs/onboard_streams.md):
nav_rgb.mp4, wrist_rgb.mp4 (H.264, 25 fps, frame i at t = i/25 s of action_recording/actions.npz) and
nav_depth.mkv, wrist_depth.mkv (lossless metric depth, uint16 mm in FFV1, 5 fps: depth frame j = RGB frame 5j),
plus onboard_streams.json with the verified frame counts.

No physics: each frame sets the recorded qpos (every 2 ms physics step) on the episode rebuilt in its recorded
layout from scene.xml + task_manifest.json (visuals/saved.py; model.mjb not needed) and renders both onboard
cameras with the current renderer settings (e.g. robot.cameras.ONBOARD_NEAR_CLIP_M). Default --visuals baked:
every Blender bake must be in the cache (scripts/bake_visuals.py), otherwise the episode fails.
Outputs go to OUT/<split>/batches/<round>/<episode>/, or with --in-place into the episode folder (the real
folder behind any symlink). --delete-old then deletes composite.mp4, head_camera.mp4 and model.mjb once the
streams are verified. Episodes whose onboard_streams.json has the requested --visuals are skipped.

  python scripts/rerender_onboard_videos.py --dataset runs/all_open_fixed_v4 --split fine_tuning --out OUT [--gpu 2]
  python scripts/rerender_onboard_videos.py --dataset runs/all_open_fixed_v4 --split fine_tuning --in-place --delete-old --shard 0/24
  python scripts/rerender_onboard_videos.py ... --check 0,3000   # compare RGB with the old composite.mp4, write nothing
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def episodes(dataset, split):
    for folder in sorted((dataset/split/'batches').glob('*/*')):
        if (folder/'task_manifest.json').exists() and (folder/'action_recording/actions.npz').exists():
            yield folder


def load_model(folder, visuals):
    """The episode in its recorded layout (visuals/saved.py, from scene.xml + task_manifest.json), with baked or
    plain visuals. model.mjb, when present, is only used to check the layout and copy its parameters
    (CES_SCENE_SOURCE=scene ignores it); plain visuals with model.mjb present render the saved model itself."""
    import mujoco
    from cross_episode_sim.evaluation.articulated_scene import use_saved_mjb
    old = mujoco.MjModel.from_binary_path(str(folder/'action_recording/model.mjb')) if use_saved_mjb(folder) else None
    if visuals == 'plain' and old is not None:
        return old, None
    os.environ['CES_VISUALS'] = visuals
    from cross_episode_sim.visuals.saved import saved_layout_model
    model, report = saved_layout_model(folder, old)
    bv = report['baked_visuals'] or {}
    if visuals == 'baked' and (bv.get('missing') or bv.get('mode') != 'baked'):
        raise RuntimeError(f'baked visuals incomplete for {folder.name}: {bv} (run scripts/bake_visuals.py first)')
    return model, bv


from cross_episode_sim.recording.onboard_streams import (  # noqa: E402  (shared with datagen)
    FPS, STREAMS, DEPTH_SCALE, DEPTH_EVERY, OLD_FILES, DepthWriter, read_depth, packets, verify_streams,
    render_streams)


def delete_old(folder):
    """Delete the episode's composite.mp4, head_camera.mp4 and model.mjb (the real files behind symlinks; user
    decision 2026-12-09: the onboard streams + scene.xml replace them). Returns freed bytes."""
    freed = 0
    for name in OLD_FILES:
        path = folder/name
        if path.exists():
            real = Path(os.path.realpath(path)); freed += real.stat().st_size
            real.unlink()
            if path.is_symlink():path.unlink()
    return freed


def render(folder, out, check=None, visuals='baked'):
    import mujoco
    import numpy as np
    from cross_episode_sim.robot.observations import render_onboard_observations
    rec = folder/'action_recording'
    m, baked_report = load_model(folder, visuals); d = mujoco.MjData(m)
    with np.load(rec/'actions.npz') as z:
        T, Q = z['time'].copy(), z['qpos'].copy()
    n = int(np.floor(T[-1]*FPS+1e-6))+1          # one frame every 1/25 s of the recording, frame i at t = i/25
    opt = mujoco.MjvOption(); opt.geomgroup[0] = 0; opt.sitegroup[:] = 0  # datagen's onboard render option
    renderer = mujoco.Renderer(m, height=480, width=640)
    profile = SimpleNamespace(namespace='robot_0/')

    def frame(i):
        k = min(int(np.searchsorted(T, i/FPS-1e-9)), len(T)-1)
        d.qpos[:] = Q[k]; d.qvel[:] = 0; d.time = T[k]; mujoco.mj_forward(m, d)
        return render_onboard_observations(renderer, d, profile, opt)

    if check is not None:
        import imageio.v2 as imageio
        with imageio.get_reader(folder/'composite.mp4') as reader:
            for i in check:
                o = frame(i); orig = np.asarray(reader.get_data(i)).astype(float)
                nav = np.abs(o['navigation_rgb'].astype(float)-orig[:480, :640]).mean()
                wr = np.abs(o['wrist_rgb'].astype(float)-orig[480:, :640]).mean()
                print(f'{folder.name} frame {i}: nav RGB mean abs diff {nav:.2f}, wrist RGB {wr:.2f} vs composite.mp4 '
                      f'(video compression alone gives ~1.5-2; the panel title bar adds a little)', flush=True)
        renderer.close(); return None
    renderer.close()
    base = Path(os.path.realpath(folder)) if out is None else out
    options = {}
    if (rec/'layout.json').exists() and json.loads((rec/'layout.json').read_text())['robot'] == 'linearbot':
        from cross_episode_sim.linearbot.rendering import render_options
        options = render_options(m)
    meta = render_streams(m, T, Q, base, **options, visuals=visuals, baked_visuals=baked_report,
                          scene='scene.xml + task_manifest.json (visuals/saved.py); model.mjb not needed')
    meta = dict(source=str(folder.resolve()), **meta)
    (base/'onboard_streams.json').write_text(json.dumps(meta, indent=2))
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
    p.add_argument('--delete-old', action='store_true',
                   help='with --in-place: after the streams are written and verified, delete composite.mp4, '
                        'head_camera.mp4 and action_recording/model.mjb (following symlinks)')
    p.add_argument('--min-free-gb', type=float, default=40., help='stop when the dataset disk has less free space')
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
        done = (Path(os.path.realpath(folder)) if out is None else out)/'onboard_streams.json'
        import shutil
        free = shutil.disk_usage(os.path.realpath(folder)).free/1e9
        if check is None and free < a.min_free_gb:
            print(f'STOP: {free:.0f} GB free < {a.min_free_gb:.0f} GB', flush=True); return 2
        if check is None and done.exists() and json.loads(done.read_text()).get('visuals', 'plain') == a.visuals:
            if a.delete_old and a.in_place and any((folder/x).exists() for x in OLD_FILES):
                verify_streams(Path(os.path.realpath(folder)), json.loads(done.read_text()))
                print(f'[{k+1}/{len(todo)}] {folder.parent.name}/{folder.name}: deleted old files, '
                      f'{delete_old(folder)/1e9:.2f} GB', flush=True)
            continue
        try:
            meta = render(folder, out, check, a.visuals)
            freed = delete_old(folder) if meta and a.delete_old and a.in_place else 0
            if meta:print(f'[{k+1}/{len(todo)}] {folder.parent.name}/{folder.name}: {meta["frames"]} frames in '
                          f'{meta["wall_seconds"]:.0f} s' + (f', deleted old files {freed/1e9:.2f} GB' if freed else ''), flush=True)
        except Exception as exc:
            print(f'[{k+1}/{len(todo)}] {folder.parent.name}/{folder.name}: FAILED {type(exc).__name__}: {exc}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
