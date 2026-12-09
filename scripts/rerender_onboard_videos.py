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
FPS = 25


def episodes(dataset, split):
    for folder in sorted((dataset/split/'batches').glob('*/*')):
        if (folder/'task_manifest.json').exists() and (folder/'action_recording/actions.npz').exists():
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


STREAMS = ('nav_rgb.mp4', 'nav_depth.mkv', 'wrist_rgb.mp4', 'wrist_depth.mkv')
DEPTH_SCALE = 1000   # depth files: uint16 millimetres; 0 = no return (beyond 65.535 m or invalid)
DEPTH_EVERY = 5      # depth at 5 fps (user, 2026-12-09): depth frame j = RGB frame 5j, t = j/5 s


class DepthWriter:
    """Lossless 16-bit depth video (FFV1 gray16le in Matroska), one frame per call, metres in."""
    def __init__(self, path, width=640, height=480, fps=FPS//DEPTH_EVERY):
        import subprocess, imageio_ffmpeg
        self.proc = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-y', '-f', 'rawvideo',
                                      '-pix_fmt', 'gray16le', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
                                      '-c:v', 'ffv1', '-level', '3', '-g', '1', '-slices', '4', '-slicecrc', '1',
                                      '-f', 'matroska', str(path)], stdin=subprocess.PIPE)

    def append(self, depth_m):
        import numpy as np
        mm = np.rint(np.nan_to_num(depth_m, nan=0., posinf=0.)*DEPTH_SCALE)
        mm[(mm < 0) | (mm > 65535)] = 0
        self.proc.stdin.write(mm.astype('<u2').tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():raise RuntimeError('ffmpeg depth encoder failed')


def read_depth(path, width=640, height=480):
    """Frames (N, H, W) float32 metres from a depth file written by DepthWriter (0 -> nan)."""
    import subprocess, imageio_ffmpeg, numpy as np
    raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo',
                          '-pix_fmt', 'gray16le', '-'], capture_output=True, check=True).stdout
    mm = np.frombuffer(raw, '<u2').reshape(-1, height, width).astype(np.float32)
    mm[mm == 0] = np.nan
    return mm/DEPTH_SCALE


OLD_FILES = ('composite.mp4', 'head_camera.mp4', 'action_recording/model.mjb', 'model.mjb')   # model.mjb: datagen's copy (usually a hard link)


def packets(path):
    import subprocess, imageio_ffmpeg
    probe = os.path.join(os.path.dirname(imageio_ffmpeg.get_ffmpeg_exe()), 'ffprobe')
    probe = probe if os.path.exists(probe) else 'ffprobe'
    out = subprocess.run([probe, '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                          'stream=nb_read_packets', '-of', 'csv=p=0', str(path)], capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def verify_streams(base, meta):
    """Frame counts of the four files match the recording (raises otherwise)."""
    want = {'nav_rgb.mp4': meta['frames'], 'wrist_rgb.mp4': meta['frames'],
            'nav_depth.mkv': meta['depth_frames'], 'wrist_depth.mkv': meta['depth_frames']}
    got = {name: packets(base/name) for name in want}
    if got != want:
        raise RuntimeError(f'{base.name}: stream frame counts {got} != {want}')
    return got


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
    from cross_episode_sim.robot.cameras import ONBOARD_NEAR_CLIP_M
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
    base = Path(os.path.realpath(folder)) if out is None else out
    base.mkdir(parents=True, exist_ok=True)
    dst = [base/name for name in STREAMS]
    tmp = [x.with_name('.tmp_'+x.name) for x in dst]
    start = time.monotonic()
    nav_rgb, wrist_rgb = writer(tmp[0]), writer(tmp[2])
    nav_depth, wrist_depth = DepthWriter(tmp[1]), DepthWriter(tmp[3])
    try:
        for i in range(n):
            o = frame(i)
            nav_rgb.append_data(o['navigation_rgb']); wrist_rgb.append_data(o['wrist_rgb'])
            if i % DEPTH_EVERY == 0:
                nav_depth.append(o['navigation_depth_m']); wrist_depth.append(o['wrist_depth_m'])
    finally:
        nav_rgb.close(); wrist_rgb.close(); nav_depth.close(); wrist_depth.close(); renderer.close()
    for t, x in zip(tmp, dst):os.replace(t, x)
    meta = dict(source=str(folder.resolve()), frames=n, fps=FPS, frame_time='frame i shows t = i/25 s of actions.npz',
                files=list(STREAMS), rgb='H.264 yuv420p 640x480',
                depth_fps=FPS//DEPTH_EVERY, depth_frames=(n+DEPTH_EVERY-1)//DEPTH_EVERY,
                depth_frame_time=f'depth frame j = RGB frame {DEPTH_EVERY}j, t = j/{FPS//DEPTH_EVERY} s',
                depth=f'FFV1 gray16le 640x480 lossless, uint16 millimetres (metres = value/{DEPTH_SCALE}), 0 = no return; '
                      'read with scripts/rerender_onboard_videos.read_depth',
                cameras=dict(nav='robot_0/navigation_cam', wrist='robot_0/wrist_cam'),
                near_clip_m=ONBOARD_NEAR_CLIP_M, visuals=visuals, baked_visuals=baked_report,
                scene='scene.xml + task_manifest.json (visuals/saved.py); model.mjb not needed',
                physics=False, state_sampling='recorded qpos at the first physics step at or after each frame time',
                wall_seconds=round(time.monotonic()-start, 1))
    meta['verified_frames'] = verify_streams(base, meta)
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
