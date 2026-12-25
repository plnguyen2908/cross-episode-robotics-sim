# Project notes

Sections moved out of the main README on December 25, 2026, unchanged. They describe earlier stages of the
project; dates and numbers are from when they were written. Start with the [README](../README.md).

## Sensor pipeline SLAM default

The sensor-only pipeline uses **CUDA SIFT + CUDA RGB-D fusion**, eight OpenCV
CPU threads, and every supplied observation (no new frame skipping). Run it with
`.venv-sift/bin/python`; prepare that environment with
`bash scripts/setup_gpu_slam.sh` after the existing sensor dependencies are installed.
The shell pipeline launchers select this interpreter by default; `SENSOR_PYTHON`
can override it. Full-pipeline entry points `scripts/run_sensor_set_table.py` and
`scripts/qualify_sensor_set_table.py` should also be launched with this interpreter.

`CUDA_VISIBLE_DEVICES` chooses the physical GPU; `CUDA:0` is the first visible
GPU. Missing CUDA dependencies produce an error, not a silent CPU fallback.
Explicit CPU diagnostics require both `CROSS_SIM_MAPPING_DEVICE=CPU:0` and
`CROSS_SIM_RGBD_FEATURES=opencv`. DA3 is an explicit experimental backend.
See [SLAM measurements, limitations and overrides](rgbd_slam_optimization.md).
The full set-table runner now uses [exploration-first execution](exploration_first_pipeline.md):
observe the dining destination empty-handed, retain the map, then execute transfers.
Optional [semantic furniture navigation](semantic_furniture_navigation.md) labels
receptacles during exploration, routes to their observed viewpoints with frozen-map
A*, and hands nearby object search to One-Ring. Physical qualification is documented there.

## Qualified controller backend: MolmoSpaces

Absolute-position replay now uses **MolmoSpaces native controllers** for the
base, arm and gripper. All five composite replay checks passed.
[Setup, function interface, qualification scope and commands](molmospaces_controllers.md).
The full native-environment migration is separate and remains unfinished.

## Project direction and current status

The intended dataset is a **shared corpus of past training episodes**, with held-out
composite tasks or out-of-distribution settings for evaluation. It is not a fixed
package of specially selected history videos attached to every test example.
Memory models may later learn from or retrieve that corpus.

| Workstream | Current implementation | Next milestone |
| --- | --- | --- |
| Benchmark and composite data | Five tasks, configurable procedures, randomized houses/objects/furniture/appearance, physical goal checks, recorded demonstrations | Define reproducible training/test splits and measure reliability across new samples |
| Atomic skills and VLA training | Fixed 16-function oracle interface, physical atomic demos, shared motion components, dataset/policy utilities | Validate a synchronized training action/observation contract; train and evaluate VLA baselines |
| Memory and planning | Intended planner queries memory, decomposes a task into subtasks and ordered skills; skills can be executed by a VLA | First establish VLA generalization baselines; memory learning/retrieval is later work |

A single planner can produce both the subtask decomposition and ordered skill
calls. “Bag of skills” describes the fixed capabilities available to the planner;
it does not remove execution order or physical preconditions. Current generation
uses oracle recipes and simulator-aware controllers, not a trained memory model.

**Latest saved-batch evidence:** `composite_pilot_k8yxo0si` has **35/35 successful
reports**, including the two repaired grocery runs and finalized videos. See
[recovery evidence](batch_failure_recovery_2026_10_22.md). This is a resumed
batch with fixes, not a first-attempt success rate or a guarantee for unseen houses.
Some door calls still take about 60 simulated seconds, exceeding the 5–15 s target.

**Read before changing execution:** [AGENTS.md](../AGENTS.md),
[mandatory motion defaults](human_like_motion.md#mandatory-defaults), and
[onboard observation requirements](onboard_observations.md).

## Generation logic

Sample the base-house seed and room count **before** task variations. Default
YAMLs sample 5–7 rooms: exactly one kitchen and dining room, at least one bedroom.
The selected native kitchen then determines how the house geometry is fitted.
Validate doors and furnished circulation before and after scene changes.

The original six controls are **execution order, object instances, kitchen layout,
furniture translation, furniture rotation, and door/route choice**. Furniture
instances and appearance extend that pool. The original case is the empty subset,
not a seventh control. Any subset can be sampled, including one control; selected
values can still equal baseline values. Task-defining sorting colors are protected.

```mermaid
flowchart TD
    L[Sample base house with constrained room growth<br/>Exactly 1 kitchen + 1 dining; at least 1 bedroom] --> V[Validate room geometry, door sweeps<br/>and paths through furnished rooms]
    V --> S[Save base layout + seed]
    S --> A[Task baseline + YAML]
    A --> B[Sample a subset of variation controls]
    B --> C[1. Execution order]
    B --> D[2. Object instances<br/>3. Kitchen layout<br/>4. Furniture translation<br/>5. Furniture rotation<br/>Additional: furniture instances]
    B --> E[6. Door and route choice]
    B --> AP[Appearance: coordinated wall / floor palette<br/>Furniture and object colors + lighting]
    C --> F[Build ordered atomic-skill plan]
    D --> G[Build scene geometry]
    E -->|Door-opening behavior| F
    E -->|Initial door states| G
    G --> Q[Recheck changed geometry:<br/>door sweeps, paths and task feasibility]
    Q --> R[Apply appearance controls<br/>Preserve task-defining object colors]
    AP --> R
    R --> H[For each atomic skill: plan motion in scene]
    F --> H
    H --> O[Optimize components, smooth timing<br/>and interpolate motion commands]
    O --> P[Execute in physics and check skill result]
    P --> I[Check task success; save metadata, actions<br/>and 2×2 RGB-D video: navigation above wrist]
```

Static scene checks do not prove that the loaded robot can reach every target.
Failed layout candidates and physical attempts remain recorded. The generator
never silently substitutes the old three-room house when house sampling fails.

### Execution order and doors are composed together

The procedure creates the task calls. The route choice determines both initial
door states and any required opening prefix on the accepted room graph. A* finds
motion paths through the resulting physical scene; it does not invent door-opening
calls. The stove task stays in the kitchen and omits the door-route control.

```mermaid
flowchart TD
    A[1. Selected execution order] --> B[Task builds its ordered atomic calls]
    B --> C[Task sequence T]

    D[6. Joint door and route choice] --> E[Set initial door states in scene]
    D --> F{Open the direct shortcut?}
    F -->|Yes| G[Resolve closed doors on sampled route<br/>Prefix P: navigate and open each leaf<br/>in route traversal order]
    F -->|No: default or detour| H[Empty prefix P]

    G --> J[Combine: P followed by T]
    H --> J
    C --> J
    J --> K[Execute each atomic call in order]
    E --> K
    K --> L[Each navigate call plans through<br/>the currently available physical space]
```

### Motion optimization inside every atomic call

Optimize internal navigation, posture changes and pauses first, then construct
checked motion segments and retime/interpolate their commands. This applies to
fixture-local repositioning too. The next skill receives the actual resulting
physical state. This is not video acceleration or only a post-generation replay.

```mermaid
flowchart TD
    A[Atomic skill + measured physical state] --> B[Optimize internal components:<br/>checked posture retention, route shortcuts,<br/>adaptive readiness instead of idle holds]
    B --> C[Construct and collision-check<br/>task-specific motion segments / waypoints]
    C --> D{Motion type}
    D -->|Arm motion| E[joint_commands:<br/>linear joint-path interpolation<br/>with quintic timing]
    E --> F[bounded_joint_durations:<br/>enforce command speed and acceleration bounds]
    D -->|Navigation| G[forward_route + BaseSegment.pose:<br/>checked forward turn/drive segments<br/>with quintic timing]
    G --> H[navigation_segments + route_durations:<br/>retime using distance, turns and remaining budget]
    D -->|Gripper, contact feedback, explicit wait| I[Keep event-specific control<br/>and required verification]
    F --> J[Execute commands in physics]
    H --> J
    I --> J
    J --> K[Check tracking, contact, grip and skill success]
    K --> L[Record executed actions and state<br/>Continue to next skill on success]
```

The default arm path uses **piecewise-linear joint interpolation with quintic
timing**, not a Hermite spline across every skill. Navigation uses checked forward
turn/drive geometry with quintic timing. The timing function is
`10u³ − 15u⁴ + 6u⁵`. See [functions and interpolation details](composite_variation_pipeline.md#functions-used-by-the-current-default).

The nominal command grid is 50 Hz; retained path knots and bounded timing can
change intervals. Do not assume recordings already satisfy a particular VLA's
uniform action-rate convention. Preserve grasp/release verification, contact
feedback and explicit waits. Omit tuck/redocking only after swept collision
checks; faster execution must pass physics, with backoff on failure. Record actual
per-call duration and exceptions. See [motion policy and implementation gaps](human_like_motion.md).

## LinearBot preview in the evaluation environment

The scene builder uses the LinearBot implementation in the MolmoSpaces fork pinned in `pyproject.toml`. The legacy evaluation environment pins a different MolmoSpaces revision. To run the preview in that environment, expose the project fork for this command:

```bash
git clone https://github.com/cortexairobot/molmospaces.git external/molmospaces-linearbot
git -C external/molmospaces-linearbot checkout d03a259e5df4ab0079e93b0d03216754dee0b627
PYTHONPATH="$PWD/external/molmospaces-linearbot:$PWD" MUJOCO_GL=egl .venv-sift/bin/python -m cross_episode_sim.robot.preview_linearbot --output linearbot_house.png
```

Add `--show-lift-camera` to the preview command to mark the lift camera and render a close-up of its housing. LinearBot uses its three authored cameras. `robot_0/top_cam` is attached to the lift carriage, and `robot_0/left_cam` and `robot_0/right_cam` are attached to their respective grippers. The two-view observation renderer reads the top and right cameras directly. The left camera is available by name in MuJoCo. The household smoke test covers asset loading, rendering and actuator motion. Full navigation, manipulation and composite rollouts on LinearBot still need qualification.

## Legacy workflows

Breakfast/espresso, paired history/current generation, and earlier Qwen/EQA
experiments remain in the repository for provenance. They are not the current
five-task benchmark definition or evidence of completed memory/VLA training.
Coffee pouring and portafilter operations are outside the fixed public skill set.
See [legacy tasks](tasks.md), [history design](history_task_design.md),
[generation interfaces](generation_interfaces.md), and
[Qwen results](qwen_test_set_v1_results.md).

The [project page](https://plnguyen2908.github.io/cross-episode-robotics-sim/) includes
older previews, some accelerated; do not use their playback duration to measure
current physical motion. Current composite videos play at normal speed.

## Training/test duration pilot

The [training/test driver](train_test_dataset.md) targets **60 successful
training minutes per task in two rooms**, plus **30 testing minutes per task** split between new
variations in two rooms and 5–7-room houses. Training requires successful room-door
opening and open-route examples, plus both supported procedures per task.
Each split saves layout previews, actual object inventories, configs, prompts,
executed sequences, videos, duration/coverage summaries and an asset-overlap audit.

```bash
bash scripts/generate_train_test.sh --output runs/train_test_v1 --prepare-only
bash scripts/generate_train_test.sh --output runs/train_test_v1 --workers 8
```

The two-room profile has passed static furnished-scene validation, not full robot
rollout qualification. Quotas count whole successful episodes; totals can exceed
the targets. Replacement sampling has no round limit. See the guide for resume and remaining OOD limits.

Per-task fine-tuning/test indices are saved under `tasks/TASK/SPLIT/manifest.json`,
with a task-specific object inventory. For five tasks the targets total **5 hours
training and 2.5 hours testing**; all tasks share the same GPU worker pool.


### M2T2 skill interface migration

The M2T2 skill interface (`cross_episode_sim.skills.m2t2_interface.M2T2SkillInterface`) has a continuous skill dispatcher and an initial set-table navigation adapter. See [the interface contract, navigation stages, and migration status](sensor_skill_interface.md). Exploration, navigation, pick and place are wired into the continuous set-table runtime. A fresh two-person set-table episode passed through the interface (17 public calls,33 backend stages): [result and timings](m2t2_interface_run57.md). Broader scene qualification and fixture-handler integration remain incomplete. The oracle/datagen rollback interface remains separate.
