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

Full runs from zero (explore first, scored at the end), 2026-12-24 and 25:

| House | Commit `beda585` | Earlier versions | Failures in the earlier versions |
| --- | --- | --- | --- |
| 3 rooms | 1 of 1 | 2 of 4 | parked with no free table top in reach; stuck cup thrown on the floor |
| 5 rooms | 1 of 1 | 1 of 3 | search for the cup ran out of steps; stuck cup |

Each passing run did all 10 stages on the first try. One run per house on the released code shows that it works, not how
often. The earlier runs were on successive versions while failures were being fixed.

## Connect a real robot

Settings, speeds and safety notes are in the README under
[LinearBot on a real robot](../README.md#linearbot-on-a-real-robot).

**Tested so far:** the code below drove a second simulator standing in for the robot: lift, both grippers, one arm and
the base. Swapping in camera images was tested with a made-up image. No real robot, and no full task, has been run this way.

Your driver needs three functions:

| Function | What it does |
| --- | --- |
| `robot.read()` | Returns `{joint name: (position, velocity)}` for `base_x`, `base_y`, `base_theta`, `lift_joint`, `joint1_L` to `joint8_L` and `joint1_R` to `joint8_R`. Joints 7 and 8 are the two fingers. Units: metres and radians |
| `robot.send(targets)` | Takes position targets for `base` (3 values), `arm` (right, 6), `left_arm` (6), `gripper` (right, 1), `left_gripper` (1) and `lift` (1). The robot must hold the last target until the next one |
| `robot.image(key)` | Returns `rgb` (480x640x3, uint8) and `depth` (480x640, float32, metres, 0 where there is no reading), undistorted and aligned. Keys: `navigation` = `nav_cam_1`, `head` = `top_cam`, `wrist` = `right_cam`, `wrist_left` = `left_cam`, `rear` = `nav_cam_2` |

The base position comes from wheel odometry. Do not reset it between stages of one run.

```python
import time
import mujoco, numpy as np
import cross_episode_sim.robot.embodiment                      # import this first
from cross_episode_sim.robot.linearbot_embodiment import LinearBotEmbodiment

NS, DT = 'robot_0/', .02

def mirror():
    """LinearBot alone in an empty world: used for geometry, never stepped."""
    bot, spec = LinearBotEmbodiment(), mujoco.MjSpec()
    spec.option.timestep = .002
    bot.add_to_scene(spec)
    m = spec.compile(); d = mujoco.MjData(m)
    bot.validate_model(m); bot.initialize(m, d, (0., 0., 0.)); mujoco.mj_forward(m, d)
    return m, d

def read_robot(m, d, robot):
    """Encoders -> mirror. robot.read() returns {joint name: (position, velocity)}."""
    for name, (q, v) in robot.read().items():
        j = m.joint(NS + name)
        d.qpos[j.qposadr[0]], d.qvel[j.dofadr[0]] = q, v
    mujoco.mj_forward(m, d)

def hold_here(m, d):
    """Make the robot's current position the target. Call once at the very start, or the robot jumps."""
    for name in ('base_x', 'base_y', 'base_theta', 'lift_joint', *(f'joint{i}_{s}' for s in 'LR' for i in range(1, 9))):
        d.actuator(NS + name + '_act').ctrl[0] = d.joint(NS + name).qpos[0]

def robot_step(m, d, robot, ctrl):
    """One 20 ms control step; replaces mujoco.mj_step in the two places below."""
    end = time.monotonic() + DT
    robot.send({k: g.target.copy() for k, g in ctrl.robot_view.groups.items()})
    time.sleep(max(0., end - time.monotonic()))
    d.time += DT
    read_robot(m, d, robot)
```

Then change four places:

| File | Change |
| --- | --- |
| `cross_episode_sim/linearbot/sensor_skills.py`, `tick` | Replace the `mujoco.mj_step(...)` line with `robot_step(self.m, self.d, robot, self.ctrl)` |
| `cross_episode_sim/control/onboard_base.py`, `step` | Replace the loop around `mujoco.mj_step` with one `robot_step(self.model, self.data, robot, self.controller)` |
| `cross_episode_sim/sensors/onboard.py`, `capture` | Replace the lines that render `rgb` and `depth` with `rgb, depth = robot.image(key)`. Keep the lines after them. Set `self._K` to your calibrated values |
| `scripts/demo_semantic_navigation.py` | Replace `model,data,doors=setup(...)` with `model,data=mirror();doors=[]`, then call `read_robot` and `hold_here`. Start with both arms tucked and the lift at 0.49 m |

- Each stage is its own process and reloads the model from the previous stage. In `scripts/test_fixed_map_transit.py` and
  `scripts/linearbot_sensor/run_stage.py`, connect to the robot and call `read_robot` right after `load_checkpoint`.
  Do not call `hold_here` there: it would relax the grip on a held object.
- `d.time` counts control steps, not real time, as in simulation. The time budgets in the code depend on this.
- The arm controller adds a gravity term to the simulated motors. `robot_step` sends the plain targets, so the real arm
  needs its own gravity compensation.
- When placing, the lift lowers until the arm joints give way by 3 mm (`lower_until_contact` in `sensor_place.py`). A
  stiffer real arm presses harder before that happens, so test it with something soft first.
- To try one skill without exploring, save `mirror()` as a start folder (`private_checkpoint/model.mjb` and `state.npy`,
  as at the end of `run_stage.py`) and call `LinearBotApproach.approach` and `LinearBotSensorSkills.pick` from Python.
  `run_stage.py` itself also expects the map files from exploration.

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
