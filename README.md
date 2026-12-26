# Cross-Episode Robotics Sim

A MuJoCo household simulator and demonstration generator for long tasks: a robot drives through a furnished
house, office or classroom, opens drawers and appliances, and moves objects between rooms. Everything happens in
one continuous physics scene, and an independent checker decides success.

- **Two robots:** a Franka FR3 arm on a TidyBot++ base, and LinearBot (two YAM arms on a lift, holonomic base).
- **Realistic scenes:** furnished 2-5 room layouts with Blender-baked lighting and textured objects.
- **Fixed skills:** tasks are sequences of 16 [atomic skills](#atomic-skills-and-videos) such as `navigate`, `pick`
  and `open_drawer`.
- **Onboard cameras** as the recorded robot observations: RGB and metric depth. The demonstrations themselves are
  planned with full knowledge of the simulated scene.

| I want to... | Go to |
| --- | --- |
| Install and load a scene | [Installation](#installation), then [Realistic scenes](#realistic-blender-baked-scenes) |
| Generate demonstrations | [Generate demonstrations](#generate-demonstrations) |
| Run LinearBot from its own cameras | [docs/linearbot_sensor_skills.md](docs/linearbot_sensor_skills.md) |
| Set up the real LinearBot | [LinearBot on a real robot](#linearbot-on-a-real-robot) |
| Evaluate a planner on the 300 test episodes | [docs/household_evaluation.md](docs/household_evaluation.md) (separate setup) |
| Download the recorded dataset | [plnguyen2908/cross-episodic-sim](https://huggingface.co/datasets/plnguyen2908/cross-episodic-sim) |
| Add a task or change a skill | [Code ownership](#code-ownership-and-extension-points) |

**Read before changing execution:** [AGENTS.md](AGENTS.md),
[mandatory motion defaults](docs/human_like_motion.md#mandatory-defaults) and
[onboard observation requirements](docs/onboard_observations.md).

## Installation

Two Python 3.11 environments are used, because RoboCasa pins `mujoco==3.3.1` while the
simulator here uses `mujoco==3.5.0`. The RoboCasa environment is only needed to download its
assets and to regenerate starting scenes.

Run these from the root of this checkout. robosuite and robocasa are cloned into `external/`
(git-ignored); cloning them directly into the root would shadow the installed packages on import.

```bash
# RoboCasa at the tested commit, with the three-room house patch (environment: robocasa)
python3.11 -m venv ~/.venvs/robocasa && source ~/.venvs/robocasa/bin/activate
git clone https://github.com/ARISE-Initiative/robosuite external/robosuite
git -C external/robosuite checkout 5ce6643
git clone https://github.com/robocasa/robocasa external/robocasa
git -C external/robocasa checkout 4f8a298
git -C external/robocasa apply "$PWD/third_party/robocasa/three_room_house.patch"
pip install -e external/robosuite -e external/robocasa
python -m robocasa.scripts.setup_macros
python -m robocasa.scripts.download_kitchen_assets      # ~23 GB on disk
deactivate

# This package (environment: sim; needs a CUDA GPU for cuRobo)
python3.11 -m venv ~/.venvs/sim && source ~/.venvs/sim/bin/activate
pip install -r requirements-lock.txt -e ".[dev]"     # exact versions the demos were validated with
export ROBOCASA_DIR="$PWD/external/robocasa/robocasa"   # the inner package directory
python scripts/install_data.py                           # starting scenes, grasp registry (~500 MB)
# Check the actual local asset installation before launching a long example:
python -c 'from cross_episode_sim.manipulation.molmo_objects import assets_root; print(assets_root())'
# MolmoSpaces downloads robot models and object assets (~20 GB) on first use into ~/.cache;
# to put them elsewhere, set these before the first run:
#   export MLSPACES_CACHE_DIR=/big/disk/molmo-spaces-resources
#   export MLSPACES_ASSETS_DIR=/big/disk/molmospaces-assets

export MUJOCO_GL=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

See [installation and troubleshooting](docs/installation.md). Asset downloads and
scene authoring must finish before judging controller failures. Set
`CES_ROBOCASA_PYTHON` if the separate RoboCasa interpreter is not discovered; set
`PYTHON=/path/to/sim/bin/python` when invoking shell launchers outside the sim environment.

### Realistic (Blender-baked) scenes

New scenes use realistic object looks, the office/classroom layouts and baked room lighting. Install them after the
steps above, in the `sim` environment (about 1.8 GB, no Hugging Face login; needs `zstd`):

```bash
python scripts/prepare_eval_data.py --root /big/disk/ces_data --datagen-only
```

**Installed before December 25, 2026?** Run it again. The first download lacked the room lighting of most new scenes.

A scene that the download does not cover bakes itself once, the first time it loads (one took 6 minutes), if Blender
is available. Without Blender it still loads, but those parts stay plain and the room has no baked lighting:

```bash
python3.11 -m venv ~/.venvs/blender
~/.venvs/blender/bin/pip install bpy==4.2.0 --extra-index-url https://download.blender.org/pypi/
export CES_BLENDER_PYTHON=~/.venvs/blender/bin/python
```

To check a scene, look for `"missing": 0` under `baked_visuals` in its `controller_report.json`. If you draw scenes
with your own MuJoCo viewer, hide geom group 0: it holds the red and green collision shapes.

## Generate demonstrations

### House, office and classroom tasks

`scripts/demo100_configs.py` writes one config per demonstration: 100 task entries (half for each robot), three
scenes each. Then build and run one:

```bash
python scripts/demo100_configs.py runs/demo100_configs

# Franka: builds the scene and runs the task.
python -m cross_episode_sim.generation.composite_pilot --worker \
  --config runs/demo100_configs/franka_art_desk_0.json --output runs/art_desk_0

# LinearBot: build the scene, then run the task in it.
python -m cross_episode_sim.generation.composite_pilot --worker \
  --config runs/demo100_configs/linearbot_soup_station_0.json --output runs/soup_station_0
cp runs/demo100_configs/linearbot_soup_station_0.json runs/soup_station_0/config.json
python -m cross_episode_sim.linearbot.household runs/soup_station_0 --output runs/soup_station_0_run
```

`report.json` in the output folder says whether the task succeeded and, if not, why. The LinearBot model
([public](https://huggingface.co/datasets/plnguyen2908/linearbot-assets)) downloads on first use; `CES_LINEARBOT_DIR`
points to a local copy instead. More LinearBot commands: [examples/linearbot](examples/linearbot/README.md).

Do not edit a generated config by hand: it carries a checksum of its scene.

**Robot speed:** the simulated bases are faster than the real robots by default. Set `CES_REAL_ROBOT_LIMITS=1` for
the real speed limits.

### The five benchmark tasks

| Task key | Goal | Supported procedure variation |
| --- | --- | --- |
| `set_table` | Serve the requested bowls and cups at the dining table | Complete each setting, or bowls then cups |
| `clear_and_store` | Put vessels in appropriate cabinet/drawer storage | Finish one storage unit, or open both before storing and closing |
| `prepare_and_serve_meal` | Microwave a meal and retrieve/serve refrigerated items | Retrieve the other items during heating, or before heating |
| `unpack_and_sort_groceries` | Drinks into the purple basket, snacks into the orange basket | Drinks first or snacks first; baskets stay at their initial supports |
| `warm_two_pots` | Warm two graspable vessels on separate burners, then switch off | Start the first burner early, or place both vessels before starting |

Heating is a **duration predicate, not simulated heat transfer**. The prompt states
the minimum (normally 30 simulated seconds). The private evaluator counts only
qualifying appliance-on time with the object properly placed; the planner can
wait or do other work. There is no public “ready” signal. Atomic knob/button
qualification does not require waiting through a heating task.

### Generate the five benchmark tasks

```bash
# Preview sampled configurations without physics or rendering.
python -m cross_episode_sim.generation.composite_pilot \
  --suite randomized --write-configs /tmp/composite_configs

# Check dependencies/assets; this does not validate physical task success.
bash scripts/generate_composite_variations.sh --preflight

# One task, one sampled example.
bash scripts/generate_composite_variations.sh \
  --task set_table --count-per-task 1 --workers 1

# Default: 7 sampled attempts per task, 35 total; unique output folder.
bash scripts/generate_composite_variations.sh --workers 8

# A new reproducible distribution/batch.
bash scripts/generate_composite_variations.sh \
  --seed 123 --count-per-task 100 --workers 8

# Preserve successes and saved configurations; retry failed/unfinished examples.
bash scripts/generate_composite_variations.sh \
  --resume runs/YOUR_BATCH --workers 8

# Custom per-task sampling specification.
bash scripts/generate_composite_pilot.sh \
  --sampling-yaml configs/composite_sampling/randomized/set_table.yaml --workers 1
```

Eight workers share an **episode queue**, not one GPU per task. Each running
example leases an idle visible GPU through execution and rendering. Restrict the
pool with `CUDA_VISIBLE_DEVICES`; fewer available GPUs or pending examples means
fewer active workers. GPU assignments are printed and saved. Progress includes a
tqdm batch bar and episode-specific `[step/total]` skill stages.

**Counts are attempts, not guaranteed successes.** Failures stop that episode;
other queued episodes continue. `--timeout` bounds each episode (default 7200 wall
seconds). Rendering follows physics, so “goal passed; rendering video” is not yet
a completed video. Resume does not regenerate successful videos or adopt new YAML
settings. Use a fresh batch for those changes.

The shell variation launcher defaults to `--suite randomized`. The Python module
and `generate_composite_pilot.sh` retain the legacy `pilot` default unless a suite
or sampling YAML is supplied. `--suite variations` explicitly selects the older
fixed coverage suite. Do not confuse those suites with random subset sampling.

Edit the [per-task YAMLs](configs/composite_sampling/randomized) to control counts,
seeds, room counts, subset sizes and parameter distributions. See
[randomized generation](docs/randomized_composites.md) and
[YAML schema](docs/composite_sampling.md). Sampling supported procedures does not
synthesize arbitrary valid permutations, and asset pools are qualified selections,
not every installed asset. Train/test splits must still be designed explicitly.

## What each example saves

| Artifact | Use |
| --- | --- |
| `config.json`, `instruction.txt`, `oracle_plan.json` | Reproduction settings, task prompt, intended atomic order |
| `skill_calls.json`, `run.log` | Actual calls, arguments, outcomes, timings and planning/contact diagnostics |
| `report.json`, `physics_result.json` | Measured outcome; physics completion and rendering status |
| `scene.xml`, `task_manifest.json`, `initial_state.npz` | Authored scene, task bindings and initial physical state (no compiled `model.mjb` since December 9, 2026) |
| `base_layout.json`, `room_graph.json`, `resolved_route.json` | Accepted house and route decisions |
| `scene_setup_attempts.json`, `rejected_setups/`, `rejected_trials/` | Rejected setup/physical attempts, when produced |
| `gpu_assignment.json`, `house_overview.png` | Worker GPU and diagnostic 3D house view |
| `trace.json`, `action_recording/` | Recorded state/action evidence; consult export conventions before training |
| `nav_rgb.mp4`, `nav_depth.mkv`, `wrist_rgb.mp4`, `wrist_depth.mkv`, `onboard_streams.json` | Onboard camera streams, metric depth in millimetres ([format](docs/onboard_streams.md)); LinearBot has `nav`, `nav_rear`, `top`, `left_wrist` and `right_wrist` |

Oracle generation may restore checkpoints after rejected trials and retain the
successful physical branch. A recovered demo is not evidence of single-attempt
online-policy success. Keep rejection provenance when reporting reliability.
Machine-local `runs/` links in engineering notes are not portable GitHub assets.

## Robot observations

On the Franka robot, exactly **two physical onboard RGB-D cameras** provide observations:

- `robot_0/navigation_cam`: base-fixed mast behind the arm.
- `robot_0/wrist_cam`: wrist-mounted camera.

LinearBot records five: `nav` (front) and `nav_rear` on the lift column, `top`, `left_wrist` and `right_wrist`.

New episodes save each camera as its own stream: RGB video and lossless metric depth, described in
`onboard_streams.json` ([format](docs/onboard_streams.md)). Fixed room and overhead cameras are for
diagnostics only, never planner/VLA inputs. `house_overview.png` is a diagnostic
3D view, not an extra robot observation.

Keep mast collision geometry enabled. Camera changes require saved-trajectory
clearance checks and fresh composite physics tests, not just an initial-tuck render.
Older saved videos retain their original camera conventions.

## LinearBot on a real robot

**Status:** the camera-only skills (explore, drive, dock, pick, place) have run in simulation only. This repository has
no driver for the real robot. You write one that reads the joints, sends position targets and returns camera images,
then connect it in four places. The code is in [Connect a real robot](docs/linearbot_sensor_skills.md#connect-a-real-robot).
The skills keep a MuJoCo model of the robot alone, updated from the real joint readings, to work out where the arms and
cameras are.

### What to configure

| Setting | Simulated value | Where |
| --- | --- | --- |
| Robot model | v8: two YAM arms, D405 wrist cameras, lift | `CES_LINEARBOT_DIR` = your folder with `linearbot_holobase.xml` |
| Joint zeros and signs | Arms at 0 rad = tucked. Each finger -0.0475 m = open, 0 = closed. Lift 0.16 to 1.16 m, travels at 0.49 m | Convert in your driver; the values are in `cross_episode_sim/robot/profile.py` |
| Base frame | The robot's front is the model's -y axis, so `base_theta` = front heading + 90 degrees | Convert in your driver |
| Camera intrinsics | 640x480. Focal length 625 px (`nav_cam_1`, `nav_cam_2`, `top_cam`), 433 px (`left_cam`, `right_cam`) | `self._K` in `cross_episode_sim/sensors/onboard.py` |
| Camera positions | From the robot model | Your measured camera poses in `linearbot_holobase.xml` |
| Base speed, exploring | 0.4 m/s, 0.6 rad/s; 0.5 rad/s when looking around | `speed`, `yaw_speed` in `cross_episode_sim/navigation/house_exploration.py`; `yaw_speed` in `local_scan.py` beside it |
| Base speed, between rooms | 0.52 m/s, 0.75 rad/s; carrying 0.30, 0.45; carrying by the rim 0.22, 0.10 | `sp_,yw_` in `scripts/test_fixed_map_transit.py` |
| Base speed, docking | Same three pairs, as averages; the peak is 1.5 times higher | `LinearBotApproach` in `cross_episode_sim/linearbot/sensor_docking.py` |
| Lift speed | 0.2 m/s | `move_lift` in `cross_episode_sim/linearbot/sensor_skills.py` |
| Arm speed | 0.32 rad/s (joints 1-3), 0.12 rad/s (joints 4-6), worked out from the simulated motors | `joint_speed_limits` in `sensor_skills.py` |
| Grip on a cup's rim | Finger target 3 mm past contact, which is 12 N with the simulated finger motor | `LB_CUP_HOLD_N` (target = value / 4000 m); tune it on the real hand |
| Grip on everything else | Fingers told to close fully; the simulated motor stops at 20 N | Set the force limit in your gripper driver |

**Set the speeds before the first drive.** `CES_REAL_ROBOT_LIMITS=1` does **not** slow these skills; it only affects
demonstration generation. For comparison, our real-robot teleoperation used 0.25 m/s, 0.78 rad/s, 0.15 m/s² and
0.5 rad/s² for the base and 0.1 m/s for the lift. Limit speed in your driver as well.

### Differences to expect

- **The skills stop to think.** Simulated time stands still while the models run. In one 3-room run, exploring took
  211 s of robot time but 35 minutes of real time. Send position targets that the robot holds, so it waits safely; do
  not send it speeds that keep running.
- **Hitting something does not stop a motion.** The skills record tracking errors and carry on. Use a hardware
  emergency stop and set force limits in the motor drivers.
- **Real depth is worse.** Simulated depth has no noise. The skills also ignore lens distortion, so undistort the images
  and align depth to colour first.
- **There is no simulator truth.** `private_checkpoint`, `TRUTH` and `SCORE` say nothing about the real room. Check the
  result yourself.

### Suggested order

1. Read joints only: move each joint by hand and check that the model moves the same way.
2. Check the cameras: a table seen by the front, head and wrist cameras should be at the same place and height.
3. With the arms empty and the speeds low, move one joint, then the lift, each gripper and the base.
4. Pick one bowl from a counter, starting right in front of it. Then place it.
5. Explore one room, then drive between rooms, then run the full task.

## Atomic skills and videos

Trajectory construction: [Motion shaping toward human-like demonstrations](docs/human_like_motion.md).
Optimize internal navigation, posture changes, and readiness first; then apply
trajectory smoothing/interpolation. See the [component audit and validation](docs/atomic_component_optimization.md)
for separate component-only and smoothed commands and local review videos.

Post-generation interpolation of recorded actions: [Smooth Action replay](docs/action_replay.md).
Composite generation preserves successful sources: [workflow and current validation](docs/composite_optimized_defaults.md).
Optional live motion experiments (not generation defaults): [timing setup and validation](docs/smooth_action.md).

The fixed public vocabulary has **16 functions**, including generic waiting.
Each link below opens a separate successful physical demonstration. Opening and
closing are separate clips; all clips preserve normal playback speed.

| Atomic function | Purpose | Video |
|---|---|---|
| `navigate` | Approach a target; transport a held object when a destination is supplied. | [Watch navigate](docs/videos/atomic/navigate.mp4) |
| `pick` | Grasp and lift an object using top grasps first, then physically checked side or angled rim grasps if top candidates fail. | [Watch pick](docs/videos/atomic/pick.mp4) |
| `place` | Place the held object, release it, and withdraw. | [Watch place](docs/videos/atomic/place.mp4) |
| `open_door` | Open a hinged fixture using checked handle/contact motions and local repositioning. | [Watch open_door](docs/videos/atomic/open_door.mp4) |
| `close_door` | Close a hinged fixture using checked handle/contact motions. | [Watch close_door](docs/videos/atomic/close_door.mp4) |
| `open_drawer` | Open a drawer with a top-down handle grasp. | [Watch open_drawer](docs/videos/atomic/open_drawer.mp4) |
| `close_drawer` | Close a drawer with a top-down handle grasp. | [Watch close_drawer](docs/videos/atomic/close_drawer.mp4) |
| `open_lid` | Open a hinged lid or remove a detachable lid. | [Watch open_lid](docs/videos/atomic/open_lid.mp4) |
| `close_lid` | Close a hinged lid or reseat a detachable lid. | [Watch close_lid](docs/videos/atomic/close_lid.mp4) |
| `push_button` | Press a button and withdraw. | [Watch push_button](docs/videos/atomic/push_button.mp4) |
| `turn_lever` | Turn a rotary lever to the requested state. | [Watch turn_lever](docs/videos/atomic/turn_lever.mp4) |
| `push_lever` | Push a sliding lever and withdraw. | [Watch push_lever](docs/videos/atomic/push_lever.mp4) |
| `rotate_knob` | Rotate a knob to the requested state. | [Watch rotate_knob](docs/videos/atomic/rotate_knob.mp4) |
| `insert` | Insert an already-held object into a receptacle and release. | [Watch insert](docs/videos/atomic/insert.mp4) |
| `slide_oven_rack` | Slide an oven rack in or out when its path is clear. | [Watch slide_oven_rack](docs/videos/atomic/slide_oven_rack.mp4) |
| `wait` | Advance simulated time; does not require an empty hand. | [Watch wait](docs/videos/atomic/wait.mp4) |

**Validation (13 October 2026):** all 16 functions have successful physical demos
in their tested scenes. These selected successes are not a dataset-wide success
rate or a guarantee for every object/layout. The linked October 13 clips demonstrate native
cabinet/oven fixtures. Later room-door execution is validated in the randomized
batch below; these older clips are not evidence of its latest timing or cameras.
A removable lid can remain held after opening. Waiting advances simulation time;
it does not independently heat objects or mark a task successful.

The [video provenance manifest](docs/videos/atomic/manifest.json) records the source
run, call arguments, and duration for every clip. Videos are downloadable from their
GitHub file pages if the browser does not play them inline.

The active direction uses these fixed capabilities for new composite tasks and
later VLA training. Coffee pouring and portafilter operations are legacy workflows,
not additional functions in this fixed vocabulary.

## Code ownership and extension points

| Layer | Entry points | Contract |
| --- | --- | --- |
| Sampling and workers | [composite_pilot.py](cross_episode_sim/generation/composite_pilot.py), [sampling configs](configs/composite_sampling/randomized) | Choose configurations, lease GPUs, resume, collect results |
| Scene setup | [episode_setup.py](cross_episode_sim/generation/episode_setup.py), [composite_scenes.py](cross_episode_sim/generation/composite_scenes.py), [household_scene.py](cross_episode_sim/generation/household_scene.py), [household_native_scene.py](cross_episode_sim/generation/household_native_scene.py) | Construct the scene once, allocate objects and save setup evidence |
| Composite policies | [base.py](cross_episode_sim/tasks/composites/base.py), [task subclasses](cross_episode_sim/tasks/composites) | Implement `make_prompt()` and `make_plan()`; call atomics, do not construct scenes or judge success |
| Atomic API | [fixed_interface.py](cross_episode_sim/skills/fixed_interface.py), [atomic.py](cross_episode_sim/skills/atomic.py) | Fixed vocabulary, argument/precondition checks and physical postconditions |
| Simulator adapter | [household.py](cross_episode_sim/env/household.py) | Maintain persistent state and bind atomic behaviors to the scene |
| Motion and contact | [control](cross_episode_sim/control), [navigation](cross_episode_sim/navigation), [manipulation](cross_episode_sim/manipulation), [fixtures](cross_episode_sim/fixtures) | Checked trajectories, actuator commands, grasp and fixture interaction |
| Independent evaluation | [composite_goals.py](cross_episode_sim/evaluation/composite_goals.py), [heating_duration.py](cross_episode_sim/evaluation/heating_duration.py) | Measure goal predicates and qualifying appliance time independently of recipe completion |
| Training/evaluation utilities | [policy guide](docs/policies.md), [data package](cross_episode_sim/data) | Export and policy adapters; verify support for the intended task and action representation |

### Adding or modifying a task

1. Add the task-specific prompt and ordered recipes under `tasks/composites/`,
   inheriting the shared policy initialization. Reuse the fixed interface.
2. Declare scene requirements in datagen: object pools, receptacles, appliances,
   room requirements and parameters. Atomic skills must not spawn/reset scenes.
3. Implement independent physical goal predicates. Generic prompt categories must
   not accidentally become one hidden required instance ID. Preserve explicit
   semantic constraints such as correct storage type or basket color.
4. Add sampling controls and validate their combinations, including closed-door
   routes, transformed furniture, object fit and grasp feasibility.
5. Test schema/plan/setup/goal logic, then run representative physical examples.
   Include sequential use: isolated atomic success does not guarantee a composite.
6. Inspect videos, measured timings, reports and rejected trials. Document any
   remaining limits before launching a large batch.

See [adding a task](docs/adding_a_task.md) and [composite ownership/timing](docs/composite_pilot.md)
for details. Some older pages describe earlier pilot snapshots; the current
randomized suite and dated physical evidence above take precedence for batch status.

## Development and validation

```bash
# Focused interface, composition, setup and timing checks.
pytest -q tests/test_composite_tasks.py tests/test_composite_pilot.py \
  tests/test_episode_setup.py tests/test_heating_duration.py

# Relevant regression checks for the latest basket/carry fixes.
pytest -q tests/test_remaining_batch_recovery.py tests/test_carry_posture.py

# Broader checks when appropriate for the change.
pytest
ruff check .
ruff format --check .
```

Unit tests establish geometry/state/control logic, not real rollout success.
For motion changes, run a standalone atomic test and a representative composite,
check physical postconditions and inspect the video. Never fix a failure by
teleporting objects, disabling collisions, weakening success checks or accelerating
playback. Save the exact configuration, failed stage and rejected-attempt evidence.

If a batch fails, distinguish **scene setup**, **navigation/IK**, **grasp retention**,
**placement/withdrawal**, **task goal**, and **rendering** before changing policy.
A failed planning candidate is not itself a failed episode. Check `skill_calls.json`
and the final report. Resume preserves successful examples, so do not delete the
batch just to retry a failure.

## Documentation map

| Guide | Contents |
| --- | --- |
| [Household evaluation](docs/household_evaluation.md) | Test episodes, GPT / Qwen planner, memory, Slurm, results, cost |
| [LinearBot from its own cameras](docs/linearbot_sensor_skills.md) | Sensor-only explore, drive, pick, place |
| [Baked visuals](docs/baked_visuals.md) | How the Blender look is made, cached and loaded |
| [Onboard streams](docs/onboard_streams.md) | Video and depth files of each episode |
| [Installation](docs/installation.md) | Asset setup, environments and troubleshooting |
| [Randomized composites](docs/randomized_composites.md) | Current generation defaults, validation, retries and artifacts |
| [Variation pipeline](docs/composite_variation_pipeline.md) | Three diagrams, route composition and exact smoothing functions |
| [Sampling YAML](docs/composite_sampling.md) | Control subsets and distributions |
| [Base layouts](docs/base_layout_sampling.md) | Room growth and static validation scope |
| [Fixed atomic skills](docs/fixed_atomic_skills.md) | Interface and qualification context |
| [Human-like motion](docs/human_like_motion.md) | Mandatory defaults and implementation gaps |
| [Onboard observations](docs/onboard_observations.md) | Camera geometry and RGB-D conventions |
| [Latest recovery evidence](docs/batch_failure_recovery_2026_10_22.md) | Resumed 35/35 batch, fixes and remaining timing gap |
| [Policies and export](docs/policies.md) | Existing model adapters and training utilities |
| [Architecture](docs/architecture.md) | Broader package structure and controller stack |
| [Project notes](docs/project_notes.md) | Older README sections: project direction, generation diagrams, SLAM default, legacy workflows |

## Acknowledgments

Built on [RoboCasa](https://github.com/robocasa/robocasa), [RoboSuite](https://github.com/ARISE-Initiative/robosuite),
[MolmoSpaces](https://github.com/allenai/molmospaces) (robot models, object assets, planners),
[cuRobo](https://github.com/NVlabs/curobo) and [MuJoCo](https://github.com/google-deepmind/mujoco).
The TidyBot++ base model comes from [tidybot2](https://github.com/jimmyyhwu/tidybot2) (MIT) and
the espresso machine from [MoonlakeAI sim-env-builder](https://github.com/MoonlakeAI/sim-env-builder)
(Apache-2.0); their license files ship with the assets.

## License

Apache-2.0, see [LICENSE](LICENSE).
