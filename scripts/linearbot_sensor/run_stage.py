"""One LinearBot sensor stage: dock + pick, or dock + place, continuing from a saved stage folder.

Continuation in: a harness checkpoint (physics) and the previous stage's observed map / semantic memory / SLAM poses.
Continuation out: the same map files, the new physics checkpoint, and one more SLAM pose = the last saved pose composed
with the base motion this stage COMMANDED (the robot's odometry; the LinearBot skills dock from their own looks and do
not run SLAM). The pick's perception of the held object is saved for the place.
PRIVATE (truth, report['private'] only, never read by a skill): which bodies touch the fingers, how high they are.
"""
import argparse, json, pickle, shutil, sys, time, traceback
from pathlib import Path

import mujoco
import numpy as np

from cross_episode_sim.runtime import artifacts
from cross_episode_sim.runtime.episode import load_checkpoint
from cross_episode_sim.linearbot.sensor_skills import LinearBotSensorSkills
from cross_episode_sim.linearbot.sensor_docking import LinearBotApproach
from cross_episode_sim.robot.profile import LINEARBOT_FRONT_YAW_OFFSET

MAP_FILES = ('summary.json', 'configuration.json', 'navigation_map.npz', 'occupied_sources.npz', 'floor_observations.npz',
             'inherited_support_poses.npy', 'semantic_memory.json', 'localization_points.npy')

p = argparse.ArgumentParser()
p.add_argument('--start', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
p.add_argument('--mode', choices=['pick', 'place'], required=True); p.add_argument('--label', required=True)
p.add_argument('--side', default='auto'); p.add_argument('--held', type=Path, default=None); p.add_argument('--also', type=Path, default=None)   # pick: what the other hand holds; place: the second object
p.add_argument('--dock-label', default=None, help='place: what to dock in front of (default: no docking)')
a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
m, d = load_checkpoint(a.start)
skills = LinearBotSensorSkills(m, d, a.output)
robot = {i for i in range(m.nbody) if m.body(i).name.startswith('robot_0/')}


def odom():
    b = np.asarray(skills.group('base').target, float)
    return b[:2].copy(), float(b[2] - LINEARBOT_FRONT_YAW_OFFSET)


def private():
    tips = {m.body(f'robot_0/tip_{k}_{s}').id for k in ('left', 'right') for s in 'RL'}
    held = {}
    for c in d.contact[:d.ncon]:
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        for t, o in ((b1, b2), (b2, b1)):
            if t in tips and o not in robot:
                root = m.body_rootid[o]
                held[m.body(root).name] = round(float(d.xpos[root][2]), 3)
    return dict(finger_contacts=held)


o0, y0 = odom(); t0 = float(d.time); wall = time.time()
report = dict(mode=a.mode, label=a.label, start=str(a.start))
try:
    dock = LinearBotApproach(skills)
    if a.also is not None:
        with open(a.also, 'rb') as f:
            skills._also = pickle.load(f)
    if a.mode == 'pick':
        dev = dock.approach(a.label, centred=a.side == "both", search_turns=9); report['approach'] = dev
        if not dev.get('success'):
            raise RuntimeError('approach failed: ' + str(dev.get('reason')))
        ev = skills.pick_both(a.label) if a.side == 'both' else skills.pick(a.label, side=a.side)
        report['skill'] = ev
    else:
        from cross_episode_sim.linearbot.sensor_place import LinearBotPlace
        with open(a.held, 'rb') as f:
            skills._held = pickle.load(f)
        if a.dock_label:
            # the receptacle's top height as this robot observed it during exploration (its own semantic memory)
            top_z = None
            try:
                mem = json.load(open(a.start / 'semantic_memory.json'))
                zs = [float(t['position'][2]) for t in mem.get('tables', []) + mem.get('furniture', []) if t.get('label') == a.dock_label]
                top_z = float(np.median(zs)) if zs else None
            except (OSError, ValueError, KeyError):
                pass
            report['expected_top_z'] = top_z
            # ... and where it is: that map position seen from the last estimated pose
            xy = None
            try:
                P_ = np.load(a.start / 'slam/estimated_base_poses.npy'); P_ = np.linalg.inv(P_[np.isfinite(P_).all(axis=(1, 2))][-1])
                at = [(P_ @ np.r_[np.asarray(t['position'], float)[:3], 1.])[:2] for t in mem.get('tables', []) + mem.get('furniture', [])
                      if t.get('label') == a.dock_label and len(t['position']) == 3]
                xy = min(at, key=np.linalg.norm) if at else None
            except (OSError, ValueError, KeyError, NameError):
                pass
            report['expected_xy'] = None if xy is None else np.round(xy, 3).tolist()
            dev = dock.approach(a.dock_label, search_turns=6, max_steps=20, fixed_target=True, expected_top_z=top_z, expected_xy=xy); report['approach'] = dev
            if not dev.get('success'):
                raise RuntimeError('approach failed: ' + str(dev.get('reason')))
        ev = LinearBotPlace(skills).place(expected_top_z=report.get("expected_top_z")); report['skill'] = ev
        if ev.get('success') and skills._also:
            # the other hand's object, from the same place at the table; dock again only when nothing is in reach there
            skills._held, skills._also = skills._also, None; report['first_skill'] = ev
            ev = LinearBotPlace(skills).place(expected_top_z=report.get('expected_top_z'))
            if not ev.get('success') and a.dock_label and skills._held and \
                    str(ev.get('reason', '')).startswith('no '):
                report['second_first_try'] = ev
                dev = dock.approach(a.dock_label, search_turns=6, max_steps=20, fixed_target=True, expected_top_z=report.get('expected_top_z')); report['approach_2'] = dev
                if dev.get('success'):
                    ev = LinearBotPlace(skills).place(expected_top_z=report.get('expected_top_z'))
            report['skill'] = ev
        if a.dock_label and ev.get('success'):
            # leave the receptacle the way the dock came in (tree 87): the transit undock could not verify a route
            # from a table-corner dock (set-table t10)
            skills._held = None; report['back_out'] = dock.back_out()
    report['success'] = bool(report['skill'].get('success'))
except Exception as exc:
    report.update(success=False, reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())

# what the hands still hold (each record is the pick's own perception): held.pkl, and held_other.pkl with one in each hand
for name, h in zip(('held.pkl', 'held_other.pkl'), skills.held_all()):
    with open(a.output / name, 'wb') as f:
        pickle.dump(h, f)

# continuation: physics checkpoint, map files, SLAM pose advanced by the commanded base motion
o1, y1 = odom()
c, s = np.cos(-y0), np.sin(-y0)
dxy = np.array([[c, -s], [s, c]]) @ (o1 - o0); dyaw = y1 - y0
D = np.eye(4); D[:2, :2] = [[np.cos(dyaw), -np.sin(dyaw)], [np.sin(dyaw), np.cos(dyaw)]]; D[:2, 3] = dxy
for name in MAP_FILES:
    if (a.start / name).exists():
        shutil.copy2(a.start / name, a.output / name)
shutil.copytree(a.start / 'slam', a.output / 'slam')
poses = np.load(a.start / 'slam/estimated_base_poses.npy')
last = poses[np.isfinite(poses).all(axis=(1, 2))][-1]
np.save(a.output / 'slam/estimated_base_poses.npy', np.concatenate([poses, (last @ D)[None]]))
cp = a.output / 'private_checkpoint'; cp.mkdir()
artifacts.save_model(m, str(cp / 'model.mjb'), None); spec = mujoco.mjtState.mjSTATE_INTEGRATION
state = np.empty(mujoco.mj_stateSize(m, spec)); mujoco.mj_getState(m, d, state, spec); artifacts.save_array(cp / 'state.npy', state)
report.update(odometry_delta=dict(xy=np.round(dxy, 3).tolist(), yaw_deg=round(float(np.degrees(dyaw)), 1)),
              sim_s=round(float(d.time) - t0, 2), wall_s=round(time.time() - wall, 1), private=private())
skills.save_video(a.output / 'video.mp4')
(a.output / 'report.json').write_text(json.dumps(report, indent=2, default=lambda o: np.asarray(o).tolist()))
print(json.dumps({k: report.get(k) for k in ('mode', 'success', 'reason', 'sim_s', 'odometry_delta', 'private')}), flush=True)
skills.close()
sys.exit(0 if report['success'] else 1)
