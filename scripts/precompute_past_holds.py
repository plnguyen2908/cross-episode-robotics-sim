"""OFFLINE, run once after record_wrist_memory.py: the past robot's hold of each carried object, measured exactly as
WristObjectMatch.past_hold does at test time (recorded pre-grasp wrist RGB-D + the past robot's commands, FK on the
robot model; no scene state). Saves <wrist_memory>/past_holds.json {episode: {segment_id: [x,y,z] | null}} so the eval
does not spend ~5 s per remembered place re-measuring it (5-room store houses ran over the 60 s memory budget).
  python precompute_past_holds.py <episode> [<episode> ...]  -> writes <wrist_memory>/past_holds/<episode>.json
  python precompute_past_holds.py --merge                     -> merges them into past_holds.json"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
import cross_episode_sim.navigation.memory_object_match as M
from cross_episode_sim.evaluation.memory_paths import wrist_root
R = wrist_root(); out = R/'past_holds'; out.mkdir(exist_ok=True)
if sys.argv[1] == '--merge':
    allh = {p.stem: json.loads(p.read_text()) for p in sorted(out.glob('*.json'))}
    (R/'past_holds.json').write_text(json.dumps(allh, indent=1, sort_keys=True)); print('merged', len(allh)); raise SystemExit
import mujoco
from scripts.test_location_matrix import PLAN
m = None
for ep in sys.argv[1:]:
    if (out/f'{ep}.json').exists():continue
    if m is None:  # robot model only (FK of the robot's own joints; identical robot in every scene)
        m = mujoco.MjModel.from_binary_path(str(Path(PLAN[ep]['source'])/'action_recording/model.mjb'))
        om = M.WristObjectMatch(SimpleNamespace(model=m, data=mujoco.MjData(m)))
    t = time.monotonic(); pr = om._past(ep); res = {}
    for seg in pr.mem['skills']:
        if seg['skill'] not in ('pick', 'place'):continue
        try:h = om.past_hold(dict(episode=ep, segment=seg['segment_id'])); res[seg['segment_id']] = [float(x) for x in h]
        except (LookupError, StopIteration):res[seg['segment_id']] = None
    (out/f'{ep}.json').write_text(json.dumps(res)); print(ep, len(res), round(time.monotonic()-t), 's', flush=True)
