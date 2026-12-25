# LinearBot with onboard sensors only

The open-source sensor skills (explore, drive, dock, pick, place), ported to the
v8 LinearBot (two YAM arms, D405 wrist cameras, lift, holonomic base) as its own
robot class. The Franka keeps its own code paths. Execution uses only camera
images, joint encoders and the robot's estimated map; simulator truth is used to
restore a saved stage, to score it, and in `report['private']`.

## Run it

Two bowls and a cup go from the kitchen counter to the dining table in two trips:
a bowl and the cup together, one in each hand, then the other bowl.

```bash
bash scripts/start_eval_services.sh --gpus 0,1 --out runs/services &   # wait until it is ready
export SERVICE_ENDPOINTS_FILE=$PWD/runs/services/endpoints.json
bash scripts/linearbot_sensor/run_two_arm_dinner.sh runs/lb_dinner EPISODE_DIR RENDER_GPU MODEL_GPU
```

`EPISODE_DIR` is a generated LinearBot episode with `bowl_01`, `bowl_02` and
`cup_01` on the kitchen counter (we used `linearbot_dinner_service` from
`scripts/demo100_configs.py`). The two GPUs must differ. The script prints one
line per stage, then `TRUTH` (where each object ended) and `SCORE ... PASS|FAIL`.
Each stage saves its report, video and end state, so a rerun continues after the
last stage that passed. The robot model downloads from Hugging Face unless
`CES_LINEARBOT_DIR` is set.

## Where the code is

| File | What it does |
| --- | --- |
| `cross_episode_sim/linearbot/sensor_skills.py` | Finding objects, grasp choice, picking with one or both hands |
| `cross_episode_sim/linearbot/sensor_docking.py` | Driving up to a counter or table, choosing where to park |
| `cross_episode_sim/linearbot/sensor_place.py` | Placing, checking the release, freeing a stuck cup |
| `cross_episode_sim/linearbot/sensor_arm.py`, `sensor_dual.py` | cuRobo planning for one arm and for both |
| `cross_episode_sim/linearbot/sensor_fixture.py` | Drawers, doors and appliances |
| `cross_episode_sim/robot/linearbot_embodiment.py`, `control/linearbot_controller.py`, `sensors/linearbot_onboard.py` | Robot class, controller, cameras |
| `cross_episode_sim/navigation/`, `slam/` | Shared exploration, mapping and driving, with LinearBot settings |
| `scripts/linearbot_sensor/` | The run above, one stage at a time, and the private scoring |

## Results so far

The last seven full runs from zero (explore first, one code version per run, scored at the end), 2026-12-24 and 25:

| House | Passed | Failed |
| --- | --- | --- |
| 3 rooms | 2 of 4 | parked with no free table top in reach; stuck cup thrown on the floor |
| 5 rooms | 1 of 3 | search for the cup ran out of steps; stuck cup |

Each passing run did all 10 stages on the first try. These runs were on successive
versions while failures were being fixed. The last two changes (straighter routes,
and turning the wrist after a cup pick) were tested from saved states only, not yet
in a full run from zero.

## Known problems

- **A cup can get stuck on the inner finger.** While the base turns, a held cup
  slowly slides outward in the hand. If the fingers close along that direction, the
  inner one wedges into the cup's wall. After a wall pinch the robot now turns its
  wrist so they close at least 60 degrees off it: on the worst recorded pick the
  force after a 5-room carry fell from 144 N to 5 N and the cup came off at once.
  When that turn cannot be planned the old risk remains; the release then wiggles
  the wrist, closes and reopens, and moves the hand sideways, which frees a light
  jam but not always a hard one. Turning the base faster is worse: at 0.25 rad/s
  the cup fell during the drive, so a carry turns at 0.10 rad/s (`LB_HELD_YAW`).
- Parking at the table sometimes takes about 90 s.
- Nothing notices an object that falls during a drive.
- The scorer also accepts a cup lying on its side; `TRUTH` marks it `(TIPPED)`.
