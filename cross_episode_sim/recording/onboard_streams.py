"""Onboard camera streams of an episode (format of 2026-12-09, docs/onboard_streams.md).

nav_rgb.mp4, wrist_rgb.mp4: H.264 yuv420p 640x480, 25 fps; frame i shows t = i/25 s of action_recording/actions.npz.
nav_depth.mkv, wrist_depth.mkv: lossless FFV1 gray16le 640x480, uint16 millimetres (0 = no return), 5 fps;
depth frame j = RGB frame 5j. onboard_streams.json: timing, formats and the verified frame counts.

Rendered from recorded joint positions only (no physics): datagen renders them from its own model after the
episode (env/household.py), scripts/rerender_onboard_videos.py from a saved episode rebuilt from scene.xml.
"""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

FPS = 25
STREAMS = ('nav_rgb.mp4', 'nav_depth.mkv', 'wrist_rgb.mp4', 'wrist_depth.mkv')
DEPTH_SCALE = 1000   # uint16 millimetres; 0 = no return (beyond 65.535 m or invalid)
DEPTH_EVERY = 5      # depth at 5 fps (user, 2026-12-09)
WIDTH, HEIGHT = 640, 480
# Files the streams replace (user decision 2026-12-09); the folder's model.mjb was usually a hard link.
OLD_FILES = ('composite.mp4', 'head_camera.mp4', 'action_recording/model.mjb', 'model.mjb')


def _ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def rgb_writer(path):
    import imageio.v2 as imageio
    return imageio.get_writer(str(path), fps=FPS, codec='libx264', pixelformat='yuv420p',
                              output_params=['-movflags', '+faststart'])


class DepthWriter:
    """Lossless 16-bit depth video (FFV1 gray16le in Matroska), one frame per call, metres in."""
    def __init__(self, path, width=WIDTH, height=HEIGHT, fps=FPS//DEPTH_EVERY):
        import subprocess
        self.proc = subprocess.Popen([_ffmpeg(), '-loglevel', 'error', '-y', '-f', 'rawvideo',
                                      '-pix_fmt', 'gray16le', '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
                                      '-c:v', 'ffv1', '-level', '3', '-g', '1', '-slices', '4', '-slicecrc', '1',
                                      '-f', 'matroska', str(path)], stdin=subprocess.PIPE)

    def append(self, depth_m):
        mm = np.rint(np.nan_to_num(depth_m, nan=0., posinf=0.)*DEPTH_SCALE)
        mm[(mm < 0) | (mm > 65535)] = 0
        self.proc.stdin.write(mm.astype('<u2').tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait():raise RuntimeError('ffmpeg depth encoder failed')


def read_depth(path, width=WIDTH, height=HEIGHT):
    """Frames (N, H, W) float32 metres from a depth file written by DepthWriter (0 -> nan)."""
    import subprocess
    raw = subprocess.run([_ffmpeg(), '-loglevel', 'error', '-i', str(path), '-f', 'rawvideo',
                          '-pix_fmt', 'gray16le', '-'], capture_output=True, check=True).stdout
    mm = np.frombuffer(raw, '<u2').reshape(-1, height, width).astype(np.float32)
    mm[mm == 0] = np.nan
    return mm/DEPTH_SCALE


def packets(path):
    import subprocess
    probe = os.path.join(os.path.dirname(_ffmpeg()), 'ffprobe')
    probe = probe if os.path.exists(probe) else 'ffprobe'
    out = subprocess.run([probe, '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries',
                          'stream=nb_read_packets', '-of', 'csv=p=0', str(path)], capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def verify_streams(base, meta):
    """Frame counts of the four files match the recording (raises otherwise)."""
    want = {'nav_rgb.mp4': meta['frames'], 'wrist_rgb.mp4': meta['frames'],
            'nav_depth.mkv': meta['depth_frames'], 'wrist_depth.mkv': meta['depth_frames']}
    got = {name: packets(Path(base)/name) for name in want}
    if got != want:
        raise RuntimeError(f'{Path(base).name}: stream frame counts {got} != {want}')
    return got


def render_streams(model, times, qpos, out, *, namespace='robot_0/', visuals=None, baked_visuals=None, scene=None):
    """Write the four streams + onboard_streams.json into ``out`` from recorded (time, qpos) samples.

    ``model`` must have the recorded layout (qpos indexes it). Frame i shows the first sample at or after
    t = i/25 s. Uses its own MjData and renderer; returns the metadata written."""
    import mujoco
    from cross_episode_sim.robot.cameras import ONBOARD_NEAR_CLIP_M
    from cross_episode_sim.robot.observations import render_onboard_observations, onboard_scene_option
    T, Q = np.asarray(times, float), np.asarray(qpos, float)
    if Q.ndim != 2 or Q.shape[1] != model.nq or len(T) != len(Q) or not len(T):
        raise ValueError(f'recorded qpos {Q.shape} does not match the model (nq={model.nq}) / {len(T)} times')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    d = mujoco.MjData(model)
    n = int(np.floor(T[-1]*FPS+1e-6))+1
    opt = onboard_scene_option()
    profile = SimpleNamespace(namespace=namespace)
    dst = [out/name for name in STREAMS]
    tmp = [x.with_name('.tmp_'+x.name) for x in dst]
    start = time.monotonic()
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    nav_rgb, wrist_rgb = rgb_writer(tmp[0]), rgb_writer(tmp[2])
    nav_depth, wrist_depth = DepthWriter(tmp[1]), DepthWriter(tmp[3])
    try:
        for i in range(n):
            k = min(int(np.searchsorted(T, i/FPS-1e-9)), len(T)-1)
            d.qpos[:] = Q[k]; d.qvel[:] = 0; d.time = T[k]; mujoco.mj_forward(model, d)
            o = render_onboard_observations(renderer, d, profile, opt)
            nav_rgb.append_data(o['navigation_rgb']); wrist_rgb.append_data(o['wrist_rgb'])
            if i % DEPTH_EVERY == 0:
                nav_depth.append(o['navigation_depth_m']); wrist_depth.append(o['wrist_depth_m'])
    finally:
        nav_rgb.close(); wrist_rgb.close(); nav_depth.close(); wrist_depth.close(); renderer.close()
    for t, x in zip(tmp, dst):os.replace(t, x)
    meta = dict(frames=n, fps=FPS, frame_time='frame i shows t = i/25 s of actions.npz',
                files=list(STREAMS), rgb=f'H.264 yuv420p {WIDTH}x{HEIGHT}',
                depth_fps=FPS//DEPTH_EVERY, depth_frames=(n+DEPTH_EVERY-1)//DEPTH_EVERY,
                depth_frame_time=f'depth frame j = RGB frame {DEPTH_EVERY}j, t = j/{FPS//DEPTH_EVERY} s',
                depth=f'FFV1 gray16le {WIDTH}x{HEIGHT} lossless, uint16 millimetres (metres = value/{DEPTH_SCALE}), '
                      '0 = no return; read with cross_episode_sim.recording.onboard_streams.read_depth',
                cameras=dict(nav=namespace+'navigation_cam', wrist=namespace+'wrist_cam'),
                near_clip_m=ONBOARD_NEAR_CLIP_M, visuals=visuals, baked_visuals=baked_visuals, scene=scene,
                physics=False, state_sampling='recorded qpos at the first physics step at or after each frame time',
                wall_seconds=round(time.monotonic()-start, 1))
    meta['verified_frames'] = verify_streams(out, meta)
    (out/'onboard_streams.json').write_text(json.dumps(meta, indent=2))
    return meta


def render_episode_streams(model, folder, **kw):
    """Streams of a just-recorded episode folder from its action_recording/actions.npz."""
    with np.load(Path(folder)/'action_recording/actions.npz') as z:
        return render_streams(model, z['time'], z['qpos'], folder, **kw)


def episode_video(folder, report=None):
    """The episode's video: report.json's 'video' when that file exists, else nav_rgb.mp4 (v4 episodes whose
    report still names the deleted composite.mp4). None if neither exists."""
    folder = Path(folder)
    if report is None:
        try:
            report = json.loads((folder/'report.json').read_text())
        except (OSError, ValueError):
            report = {}
    for name in (report.get('video'), 'nav_rgb.mp4'):
        if name and (folder/name).is_file():
            return folder/name
    return None
