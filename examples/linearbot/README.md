# LinearBot skill demos

The LinearBot version has explicit hand selection. The original Franka skills use their existing entry points. The five tasks and the alternative heavy-carry episode are isolated oracle demonstrations in a MuJoCo lab with two work surfaces 1.6 m apart. They use known object and station poses, numerical arm IK, the native LinearBot actuators and physical contacts. Full-house navigation, randomized layouts and sensor-only execution need separate qualification.

## Two-room house datagen

Run an oracle LinearBot episode using the objects, furniture and open kitchen–dining doorway of a saved house.
House transfers choose hands from the object's simulated mass and longest dimension. The default uses both
hands at 1.0 kg or 25 cm and above. These are datagen thresholds. For lighter, smaller objects, the scene seed
selects the first preferred hand and subsequent transfers alternate. If a physical transfer fails, the oracle
restores the state before the attempt and tries the other hand. Large cookware keeps both hands, with alternate
docks and rim grasps available. Rejected attempts and their reasons are saved in `report.json` under
`hand_trials`. The accepted action recording is continuous. The stove knobs use the right hand.
For controlled bowl comparisons, use `--bowl-hand left`, `right`, or `both`.
The private household scorer checks the final
object supports, exact requested contents and empty hands. The stove task also checks heating time, distinct
burners and their final switch states.

```bash
export MUJOCO_GL=egl
export CES_LINEARBOT_DIR=/nobackup2/le/linearbot_model
export CES_BAKED_DIR=/nobackup3/le/baked_visuals
source_dir=/nobackup/le/cross-episode-robotics-sim/runs/all_open_fixed_v4/fine_tuning/batches/round_v3_import
for episode in set_table_000006 warm_two_pots_000000; do
  python -m cross_episode_sim.linearbot.house "$source_dir/$episode" --output "runs/linearbot_house/$episode" || break
done
```

The house runner saves the source scene XML, task manifest, physics-step recording and named joint/actuator
layout. Successful episodes render three separate RGB-D streams. The lift camera uses the `nav` prefix and the
wrists use `left_wrist` and `right_wrist`. Each RGB video is 640×480 H.264 at 25 fps. Each depth stream is
lossless FFV1 at 5 fps in millimetres. `onboard_streams.json` records and verifies all six frame counts.
`--no-video` runs a physics-only pilot. Navigation in these two examples uses the saved portal and task
bindings as an oracle. The automatic hand policy passed one saved house episode per task:

| House episode | Verified transfers | Pick / place duration (simulated seconds) |
| --- | --- | --- |
| Set Table, 000006 | Right bowl, left bowl, right cup, left cup, all delivered to the dining table | Pick 10.60–12.30, place 6.90–10.18 |
| Warm Two Pots, 000000 | Both grippers on each 28.8 cm pan from counter to burner and from burner to dining table | Pick 11.62–15.96, place 4.02–5.08 |

The loaded pans use the common vertical slide for set-down. Pickup from the stove uses a lower
lift setting to clear the overhead microwave. The longest pan pick included arm tracking and grip
confirmation. Four knob turns took 21.44–24.16 s including contact acquisition. The 30 s heating
wait is explicit. Long cross-room navigation included undocking, doorway traversal and approach.
The skill reports give per-call tracking and readiness times. These timings cover the tested houses.

## Ten-family datagen

Use the repository generation entry point for new station-lab episodes. From the repository root on waiv6:

```bash
export CES_LINEARBOT_DIR=/nobackup2/le/linearbot_model
.venv-sift/bin/python -m cross_episode_sim.generation linearbot all \
  --seed 0 --episodes 3 --output runs/linearbot_station_batch
```

Use a family name in place of `all` for a single family. Add `--video` to render three onboard views after execution. Distribution and Restocking accept `--quantity 1` or `--quantity 2` per desk. Use a fresh output path or fresh seeds. Each family/seed directory is created exclusively so rerunning cannot overwrite a recording.

| Family | Implemented station episode |
|---|---|
| Setup | Set a dining station with an upright mug and drinking cup. |
| Reset | Return two swapped objects to the stations observed in the reference. Each episode includes a reference lift-camera image for each station. |
| Cooking | Lift a stockpot with both hands, place it on the hotplate, depress its spring-loaded on button, heat for the requested interval, and switch it off. Heating is a timer gated on continuous pot contact and switch state. |
| Serving | Deliver a prepared apple and an upright drinking cup to the dining station. |
| Sorting | Separate mixed fruit and drinkware onto the orange and blue grouping surfaces. |
| Storage | Return the mug and apple to their designated open shelves. |
| Distribution | Deliver the specified additional quantity to each desk. Existing cups contribute to the baseline count. |
| Restocking | Inspect each desk and take just its deficit from supply. |
| Collection | Gather drinkware from two desks at the returns counter. |
| Cleaning | Grasp a brush, sweep three physical crumbs off the worktop into a catch bin, and put the brush down. The scorer requires brush contact with each crumb and final support inside the bin. |

The [family specifications](../../cross_episode_sim/linearbot/families.py) define the prompts, fixtures, objects and goals. [StationSkills](../../cross_episode_sim/linearbot/execution.py) grounds the episode into a list of operations, then runs the same `SkillSequence` executor used by Franka. The `transfer` operation composes approach, pick, loaded navigation and place. Grasp selection is left, right or both as supported by the object. These station recipes use oracle state. Whole-house routing, hinged storage and new layouts require separate integration and qualification.

```python
from cross_episode_sim.linearbot.families import make_episode
from cross_episode_sim.linearbot.execution import StationSkills

episode = make_episode("restocking", seed=1, quantity=2)
skills = StationSkills(episode, robot_dir="/nobackup2/le/linearbot_model")
plan = skills.plan()
skills.execute(plan)
print(skills.checks())
```

Every episode saves its specification, composite plan, MuJoCo scene, 50 Hz actuator commands and resulting joint states, and a report with measured semantic checks and per-call timing. Read `report.json` before consuming an episode. `scene.xml` references the installed robot/object meshes. For deterministic replay with the same MuJoCo build and assets, initialize the saved scene with `initial_qpos`, call `mj_forward`, and apply each `action` for a 20 ms interval.

### Physical qualification

Seeds 0–2 passed for all ten families in the station lab. Episode duration ranged from 20.48 to 112.70 simulated seconds. Measured call durations on these 30 episodes:

| Skill | Simulated seconds |
|---|---|
| Navigate | 0–12.50 (zero when already at station) |
| Pick | 5.26–16.08 |
| Place | 3.98–12.04 |
| Raise empty wrist over standing objects before lateral travel | 1.24–2.74 |
| Sweep | 8.14–8.22 |
| Push button | 6.22–6.70 |
| Requested heating wait | 5–10 |

The 16.08 s two-hand stockpot pick used 13.80 s of arm tracking and 0.12 s confirming grip. The recipes have no tuck/untuck calls. Per-call readiness measurements include base settling, arm tracking, grasp confirmation, finger opening and release settling. The station controller uses IK and waypoint interpolation. Collision-checked whole-house planning and automatic retiming/backoff for arbitrary layouts remain open.

## Run an original demo

From the repository root on waiv6:

```bash
export CES_LINEARBOT_DIR=/nobackup2/le/linearbot_model
export MUJOCO_GL=egl
task=make_smoothie
.venv-sift/bin/python -m examples.linearbot.demo "$task" \
  --output "runs/linearbot_skill_demos/$task" --video
```

The demo uses MuJoCo, NumPy and SciPy. Video export uses FFmpeg with libx264. The stockpot, egg, apple and drinkware use the repository’s MolmoSpaces object bundles. The smoothie also requires the repository's RoboCasa Blender008 fixture assets and MolmoSpaces Apple_29 asset bundle. Set `ROBOCASA_DIR` and `CES_DATA_DIR` when these live outside the repository defaults. The asset locations are the same ones used by the existing blender and MolmoSpaces fixtures.

## Hand-specific skills

[recipes.py](../../cross_episode_sim/linearbot/recipes.py) defines the task programs and their typed skill contract. [demo.py](../../cross_episode_sim/linearbot/demo.py) implements `LinearBotSkillInterface`.

| Call | Behavior |
| --- | --- |
| `pick(item, hand=...)` | Close and verify bilateral fingertip contact for each selected gripper, then verify physical lift. |
| `place(item, destination, hand=...)` | Move the held object, open the selected grippers, retract, and check physical support or containment. |
| `open(fixture, hand=...)` | Grasp and lift the removable lid. The selected hand keeps holding it for subsequent calls. |
| `close(fixture, hand=...)` | Return the held lid, release it and check support. |
| `navigate(station)` | Drive the shared mobile base to the named station. A loaded rack follows a turning route. |
| `hold(item, target, hand=...)` | Reposition a held item while retaining the grasp. |
| `steady(item, hand=...)` | Pinch a supported object without lifting it. |

The values for `hand` are `"left"`, `"right"`, and `"both"`. A two-hand pick uses two distinct grasp points on the same payload. The rectangular rack and storage box each have a continuous 26 mm thick lip along each short end. Each gripper straddles its end wall, and the grasp check requires fingertip contacts on opposite faces of that rim. The storage-case lid provides a center grip and a pair of side grips for testing all three modes. The RoboCasa blender lid has one handle. These examples implement removable lids. Hinged appliance doors and sliding drawers require their own fixture motion.

## Validated examples

Times below are simulated seconds for one fixed initial scene per task. The physics runs at 500 Hz and records controls at 50 Hz. Readiness times and inclusive skill durations are in each episode's `report.json`. The nested pick or place inside open or close is included in the parent duration.

| Task name | Episode | Seconds |
| --- | --- | ---: |
| `run_dish_return` | Right hand loads a handled drinking cup (MolmoSpaces Mug_2). Both hands carry the loaded rack through turns. Right hand places the cup upright on the kitchen drying counter. Peak rack tilt during carry was 1.48°. | 63.64 |
| `move_heavy_storage_box` | Both hands lift and deliver the box. The assembled simulated mass is 3.324 kg. A separate trial for each single hand failed the lift check at the same starting pose. | 29.82 |
| `carry_stockpot` (alternative for task 2) | Both hands lift a 4.86 kg stockpot by its side handles. The base carries it to a second counter. Both single-hand control trials failed to lift it. | 32.76 |
| `clear_activity_table` | The bin, egg and apple start on the same activity table. The left hand lifts the 105 g bin, the base moves sideways, and the left hand lowers the opening to tabletop height just beyond the edge. The right hand drops in an egg and an apple. The left hand delivers the loaded bin to the shelf. Both objects remain inside. | 69.72 |
| `exchange_used_items` | The left hand retrieves a clean green tumbler from a blue woven storage basket (RoboCasa Lightwheel Basket037) and holds it while the right picks up a used stemmed glass. The tumbler takes the vacated spot, and the glass goes to the return area on the supply counter. | 60.02 |
| `make_smoothie` | The right hand picks an apple at the fruit station and carries it to the blender. The left hand lifts and holds the lid while the right releases the apple. The right wrist withdraws sideways before the left hand reseats the lid. The goal is a loaded, closed blender. | 43.96 |

In the bin demo, replaying all 34,860 physics steps produced zero right-gripper contacts with the bin. During loading, the left fingers maintained bilateral contact, the bin cleared the furniture and the center of its rim stayed at 77.2–78.4 cm beside the 78 cm tabletop.

Two calls exceeded 15 s. The stockpot lift took 16.08 s and placing the clean tumbler took 15.14 s (13.80 s of tracking each). The recipes introduce no tuck/untuck or redocking calls. These pilots use waypoint interpolation and physical validation. Collision-aware free-space trajectory planning and automatic retiming/backoff across new layouts remain open.

### Component and control trials

```bash
for hand in left right both; do
  .venv-sift/bin/python -m examples.linearbot.demo case_lid_check \
    --check-hand "$hand" --output "runs/linearbot_skill_demos/check_$hand"
done
```

Each mode completed an open–close cycle. For the single-arm heavy-box controls, run `move_heavy_storage_box --box-hand left` or `--box-hand right` with its own output directory. A failed physical trial writes its report and exits with a nonzero status.

### Episode output

- `report.json` contains the outcome, failure reason, skill calls, hand assignments, timing, release checks and carry tilt.
- `episode.npz` contains the initial configuration and the 50 Hz actuator commands, resulting positions and end-of-step timestamps.
- Successful station demos with `--video` export separate `nav`, `left_wrist` and `right_wrist` RGB and metric depth files at 1× playback speed.
