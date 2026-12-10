# All-open fine-tuning and evaluation protocol

**Superseded for new batches:** [fixed-layout v3](fixed_layout_dataset_v3.md)
adds fixed houses, mixed scene coverage, a successful start in every room, and
the revised grocery/pot transfers. `generate_all_open_dataset.sh` now selects v3;
use a new output folder. The v2 implementation remains available explicitly as
`python -m cross_episode_sim.generation.all_open_dataset` for legacy configs.

User decision: November 8, 2026. This is the next dataset design, superseding
the earlier two-room-only fine-tuning and closed-shortcut/detour split recipe
for **new datasets**. Existing datasets and their evaluation results remain
unchanged. Machine-readable specification:
[all_open_v2.yaml](../configs/dataset_protocols/all_open_v2.yaml).

**Implementation status:** dedicated generator implemented, with scheduler,
configuration, geometry and resume tests. A complete v2 physical dataset has
not been generated or qualified yet. The generator accepts only physically
successful episodes that also pass its scene audits. The legacy command still
uses its earlier distribution; use the new command below. The YAML records the
protocol contract, not an input to the legacy variation sampler.

| Split | Rooms | Geometry | Other variation |
| --- | --- | --- | --- |
| Fine-tuning | 2–5, balanced across counts | Multiple houses; dining farther from the kitchen | Limited object and appearance distribution; supported procedures |
| Test: same map | Inherit a successful fine-tuning house | Identical layout, furniture and fixture geometry/poses | Different task-object instances, colors, materials, themes and visual styles |
| Test: new map | 6–7 | Held-out houses; dining is the farthest reachable room from the kitchen | New furniture configurations and held-out object/appearance variations |

All **inter-room** doors start fully open, with both leaves open for double
doors. This does not force appliance/cabinet doors, drawers or lids open: their
states remain part of the task. No room-door opening coverage quota applies to
this protocol. Open skills remain in the atomic interface for other experiments.

Existing duration targets are retained: **60 successful minutes of fine-tuning
per task, plus 15 minutes per task in each test split** (30 test minutes total).
These are simulated/video durations, not wall-time limits. Retain whole episodes,
one shared queue across tasks, up to the requested GPU worker count, failure replacement,
mandatory motion optimization and synchronized onboard views.

**Required coverage:** each task must retain at least **one successful episode
at each of 2, 3, 4 and 5 rooms** in fine-tuning. Crossing 60 minutes does not
finish a task while a room count is missing. Failed attempts do not count;
in-flight attempts only balance scheduling. New-map tests similarly cover both
6 and 7 rooms. Supported procedure coverage is also retained. These conditions
can make totals exceed the duration target; already-running episodes finish.

## Run and resume

Run from the repository in the existing simulation environment:

```bash
bash scripts/generate_all_open_dataset.sh --output runs/all_open_v2 --workers 8
```

Run the **same command** to resume. Use a new output folder for a different
distribution. To inspect configs before generating physics/videos:

```bash
bash scripts/generate_all_open_dataset.sh --output runs/all_open_v2 --workers 8 --prepare-only
```

The default runs all five tasks, finishing fine-tuning before the two test
splits. `--tasks set_table` selects only that task in a separate output folder.
`--split fine_tuning`, `--split test_same_map`, or `--split test_new_map` selects
one split. Same-map generation requires successful fine-tuning parents.
`--collect-only` refreshes manifests without generating. Workers lease idle
visible GPUs; `CUDA_VISIBLE_DEVICES` restricts eligible devices. Eight workers
can run independent episodes of the same task; there are no task-specific GPU
lanes. No maximum attempt count is imposed. Infrastructure errors stop the
driver; physical failures generate replacements while coverage or time is missing.

Each episode has its own config, prompt, skill-call sequence, actions, onboard
RGB-D video, layout image, inventory, static geometry fingerprint, initial door
angles, and `distance_audit.json`. Per-task indices live at
`tasks/TASK/SPLIT/manifest.json`; split manifests report successful room counts.
Same-map configs record their parent directory, so keep the fine-tuning source
folders available during generation. These local generation references are not
a portable dataset-export format. Failed payloads are pruned after worker exit,
retaining failure summaries and seeds; successful episodes are preserved.

## Distance and room assignment

Use shortest traversable floor-path distance in metres, with the navigation
footprint and final static furniture included. Straight-line distance and room
count alone do not establish a long navigation task. Use the same deterministic
accessible room-anchor selection when comparing candidate rooms. Save room-anchor
distances and the kitchen-to-dining anchor route. These are floor-distance audits,
not a measurement of the executed counter-to-table manipulation route.

For fine-tuning houses with three or more rooms, require at least two doorway
crossings on the shortest kitchen-to-dining route; an open shortcut must not
collapse it to one crossing. A two-room house necessarily has one crossing:
increase separation through room dimensions and dining-table placement instead.
The initial configurable minimum is **6 m**, set with
`--minimum-dining-distance 6`. It is an implementation default, not an empirically
qualified difficulty threshold. It is saved in dataset settings and cannot
change when resuming. The sampler enlarges rooms; final acceptance measures the
furnished traversable map. Inspect accepted distances and rejection rates before
choosing a different threshold for a new batch.

For new-map tests, assign dining to a room maximizing shortest traversable
distance from the kitchen among all reachable non-kitchen rooms. Ties are valid.
Recheck after furniture placement: reject/resample if circulation fails or the
chosen dining room no longer satisfies the criterion. Keep exactly one kitchen
and one dining room. Additional rooms may be living rooms and bedrooms; retain
at least one bedroom where the room count permits.

## Same-map pairing and memory

Derive each same-map test scene from an **accepted, successful fine-tuning
scene**, not merely the same random seed. Store its parent episode ID and the
accepted layout/furniture specification. Scene rejection/retry sampling must not
silently replace the parent house. Preserve the kitchen fixture arrangement,
doorway geometry, furniture models/collision shapes, positions and rotations,
and initially the robot start pose. Validate a static-geometry fingerprint.

Current style changes use the existing material-color and illumination presets
(`warm_home`/`cool_daylight` for fine-tuning, `sage_neutral` for tests). New texture
libraries are not implemented by this change.
A different sofa/table mesh or size belongs in the new-map split because it can
change free space even at the same position. Changing task objects is allowed;
their geometry must still satisfy the task's grasp/support constraints. Audit
actual asset IDs before claiming unseen instances: pool names alone do not
guarantee disjointness.

This split permits testing memory of an earlier observed map under changed
appearance and object identity. It does not grant the agent a simulator map.
Any reusable map must come from permitted past onboard observations, with
localization into that map tested separately. No test-run observations enter
the fine-tuning corpus. New-map evaluation starts without a preloaded test map.

## Generation sequence

```mermaid
flowchart TD
    A[Sample fine-tuning house: 2–5 rooms] --> B[Assign distant dining; open all room doors]
    B --> C[Place furniture; validate circulation and distance]
    C --> D[Generate and physically validate fine-tuning episodes]
    D --> E[Save accepted scene identity and object inventory]
    E --> F[Same-map test: clone accepted geometry; vary objects and appearance]
    E --> G[New-map test: sample 6–7 rooms; choose farthest dining]
    F --> H[Validate split constraints and physical task success]
    G --> H
    H --> I[Validate motion optimization; save synchronized actions, videos and layout images]
```

Implementation: `generation/all_open_dataset.py` owns the queue and successful
coverage, `generation/all_open_geometry.py` checks geometry and distances, and
`generation/household_scene.py` saves/reuses accepted static scenes. Tests are in
`tests/test_all_open_dataset.py`. Geometry audits use private simulator data for
dataset qualification only; they do not grant execution policies map access.
Static acceptance does not establish physical success: manipulation/navigation,
motion retiming, rendering and final semantic scoring must pass in each rollout.

## Verification on November 8

- 92 targeted tests passed, including the existing sampling/dataset tests and
  new coverage, failed-attempt replacement, resume, actual door-state and
  geometry-fingerprint tests.
- Running the prepare-only command twice preserved all 20 initial fine-tuning
  configs: five tasks × four room counts. Same-map configs correctly wait for
  successful parents.
- Native furnished geometry checks passed for samples with 2, 3, 4, 5, 6 and
  7 rooms. Kitchen-to-dining room-anchor distances were approximately 6.5, 15.9,
  12.7, 27.3, 25.3 and 31.9 m respectively. Dining was farthest in the 6/7-room
  samples. These geometry smoke tests reused an authored layout-1 kitchen;
  they are not complete task rollouts or qualification of every kitchen layout.
- Scene artifacts are under `runs/all_open_v2_scene_smoke/rooms_N/`. A full
  v2 dataset generation was deliberately not started; the user will run it.
