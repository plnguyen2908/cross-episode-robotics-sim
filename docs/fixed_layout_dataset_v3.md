# Fixed-layout fine-tuning and test sets

User decisions, November 8, 2026. This revision supersedes the random-house
all-open v2 distribution for **new batches**. Use a new output folder. Existing
configs without `task_revision: dining_transfers_v2` retain their old task meaning.

## Fixed houses and variable scenes

The dataset has one accepted house at each room count 2, 3, 4 and 5 for
fine-tuning; same-layout tests reuse those houses, including furniture geometry,
positions and rotations. New-layout tests use separately sampled 6- and 7-room
houses with dining farthest by traversable floor-path distance. All room doors
start open. A shared house bank is built under a file lock, validated, fingerprinted
and saved once. A failed task episode never replaces an accepted house.

The bank is shared across the five tasks. Existing task-specific appliance setup
still applies, such as placing the meal task's microwave on its counter and
installing the pot task's front-control stove. Same-map tests compare the final
compiled static geometry against a successful **same-task, same-house** parent.
Thus the claim is a shared house/furniture arrangement with task-specific
appliances, not identical complete appliance scenes across different tasks.

Each episode mixes qualified object instances, object colors, appearance themes,
material finish (matte/satin/gloss), and a robot starting pose. Task-defining
basket colors are protected. Starting poses are sampled in the requested room
with a conservative 0.70 m floor clearance, then undergo the existing full-robot
initial collision check. A pose rejected by setup cannot satisfy coverage.

Fine-tuning also varies the demonstrated skill order and can navigate through
an alternate open room path. Four-or-more-room house candidates require an
alternate kitchen/dining path. Two rooms cannot offer an intermediate-room
detour, and three-room houses with a two-doorway shortest route cannot offer a
second simple room path. These cases record that the detour is unavailable;
they do not close doors or invent a route variation.

Tests vary **initial scenes only**. The evaluated model chooses its own action
order and route. The generator's oracle rollout establishes feasibility and
provides a private reference; it is not a prescribed evaluation action sequence.

## Successful coverage

For **every task, every house, and every split**:

- At least `max(5, room_count)` distinct successful initial scenes.
- At least one successful episode starting in **each individual room**.
- Also meet the duration quota (updated November 9): **5 successful hours per
  task for fine-tuning, 1 hour per task for same-layout tests, and 1 hour per task
  for new-layout tests**. These are 1× simulated/video durations, not generation
  wall time. Each task's hours are shared across its room counts. Keep whole episodes.
- Fine-tuning covers the supported demonstration procedures. Test sets have no
  prescribed procedure or detour quota.

| Rooms | Fine-tuning minimum/task | Same-layout test minimum/task | New-layout test minimum/task |
| ---: | ---: | ---: | ---: |
| 2 | 5 | 5 | — |
| 3 | 5 | 5 | — |
| 4 | 5 | 5 | — |
| 5 | 5 | 5 | — |
| 6 | — | — | 6 |
| 7 | — | — | 7 |

Only finalized physical successes count. Pending jobs balance the queue but do
not satisfy coverage. Missing starting rooms are prioritized. Replacements vary
the episode within its fixed house. Identical saved initial scenes do not count
twice; identity includes actual objects/positions, applied appearance and robot
start pose. There is no maximum episode-attempt count. Duration or coverage may
require more examples than this table.

Across five tasks these duration minima total **25 fine-tuning hours + 5 same-layout
test hours + 5 new-layout test hours = 35 successful hours**. Failed episodes do
not count. Existing fixed-layout v3 batches can resume toward the increased
quotas: the driver archives the old settings and preserves houses, episode
configs and successes. A duration-only increase does not change the distribution;
other incompatible settings still require a new folder.

## Updated task goals

**Grocery sorting:** “Bring all packaged drinks and packaged snacks from the
dining table to the kitchen. Put the drinks in the purple basket on the kitchen
counter and the snacks in the orange basket on the kitchen counter. Leave both
baskets in the kitchen. Do not put other items in either basket. Finish with an
empty gripper.”

The scene places the groceries on the dining table and the baskets on the
kitchen counter. Success checks correct contents, no wrong contents, kitchen
support for both baskets, and an empty gripper. It does not enforce a particular
basket pose or demonstrated route.

**Warm and serve two cookware items:** “Heat both cookware items on separate
switched-on stove burners for at least 30 seconds each. Turn both burners off,
then bring both heated items to the dining table. Do not add other items to the
dining table. Finish with an empty gripper.”

The time is configurable through the existing minimum-heating parameter. The
oracle calls the same atomic interface for heating, pickup, carrying and table
placement. Private scoring retains accumulated heating time by object and burner,
requires distinct qualifying burners, both burners off, both items physically
supported by the dining table, no newly added unrelated items, and an empty
gripper. No reference placement coordinates are required.

## Run

```bash
source /home/leos/.venvs/sim/bin/activate
cd /nobackup/le/cross-episode-robotics-sim
bash scripts/generate_all_open_dataset.sh --output runs/all_open_fixed_v3 --workers 5
```

The same command resumes this new batch. The five workers share a single job
queue, without task-to-GPU assignments. Use `CUDA_VISIBLE_DEVICES` to restrict
eligible GPUs. `--prepare-only` writes house plans and initial episode configs
without building scenes or running physics. Same-layout test configs wait for
successful fine-tuning parents. `--tasks set_table` selects a task in a new output
folder; `--split` selects a split. The default runs all five tasks and all splits.

The terminal dashboard refreshes every five seconds while episodes run. It shows
an overall duration-quota bar and one bar per task with successful hours/target,
accepted episodes (`kept`), failed attempts (`fail`, including saved failures on
resume), active jobs, minimum-scene coverage, and successful starting-room
coverage. `jobs` includes workers waiting for a GPU; it is not a GPU-utilization
measurement. Existing episode stage and GPU-assignment messages remain visible.
Each completion prints the room count, starting-room index, missing starts and
failure reason when available.

Successful recovery counts: an episode whose completed recipe and final semantic
goal pass is eligible even if its call history contains failed attempts followed
by successful recovery. The collector preserves that history and checks the
matching completed report; it does not require every attempted call to succeed.
Finalized video and all scene/metadata requirements still apply. Resume recounts
existing eligible episodes, so recovered successes do not require regeneration.

Extra duration for one task cannot fill another task's progress bar. A 100%
duration bar can still say `coverage remaining`; only `done` means all duration,
scene, starting-room and applicable procedure requirements are satisfied. Scene
and start counters are capped per house, so repeated starts cannot hide a missing
room. Elapsed time is wall time; the hours collected are successful demonstration
duration. No overall ETA is claimed because failures and missing coverage can
extend generation. Resume with the same command to load updated progress output.

House sources are under `houses/SPLIT/rooms_N/`; episode metadata includes
`fixed_house.json`, `robot_start.json`, `all_open_validation.json`, layout images,
object inventories, prompts, atomic calls and onboard RGB-D recordings. Per-task
manifests report counts and missing starting-room indices (mapped to names in the
accepted house's room graph). Keep the house bank and parents available when
resuming or generating same-map episodes.

## Validation boundary

November 9 detour-navigation regression: a loaded room-navigation call now passes
its actual room waypoint and heading into carry-posture preflight. Previously,
preflight could cache a route to the object's placement destination and the room
call would execute that unrelated route. The shared route consumer now checks
the requested endpoint and heading before reusing a route; mismatches trigger
fresh collision-checked planning. This preserves the requested detour and all
physical navigation postconditions.

`scripts/qualify_room_detour.py --config CONFIG_OR_FAILURE_JSON --output NEW_FOLDER`
recreates the saved scene and executes its original atomic prefix through the
first room detour and subsequent carry to the receptacle. It leases an idle GPU
and writes `navigation_test_report.json`, the resolved prefix, and the executed
trace. It intentionally does not mark the full composite successful or add test
prefixes to dataset quotas. Physical results are separate from software tests.

Physical navigation qualification, November 9: the original failing four-room
configs `set_table_000005` and `warm_two_pots_000003` both passed fresh execution
from scene setup through pickup, bedroom detour, living-room leg and arrival at
the dining table. Warm-two-pots also executed heating and burner shutoff before
pickup. Both retained their payload and recorded zero unintended navigation
collision metric; all six detour/carry endpoints were within 1 mm of the requested
goal. Detailed results: `runs/navigation_detour_fix_20261109/summary.json`.

| Task | Bedroom nav sim/wall | Living-room nav sim/wall | Dining carry sim/wall |
| --- | ---: | ---: | ---: |
| Set table | 38.86 / 37.42 s | 40.92 / 27.57 s | 28.30 / 79.37 s |
| Warm two pots | 36.86 / 38.40 s | 32.60 / 20.44 s | 29.68 / 74.15 s |

These 5.3–8.4 m loaded routes exceed the typical 5–15 s atomic target: speed,
acceleration, required turns and payload retention remain bounded. Total prefix
wall times, including setup and manipulation, were 550.6 s and 1419.7 s. These
are navigation regression passes, not full-composite or second-pot-placement
qualification. The 45 focused software tests passed; a broader sweep had 134
passes and one unrelated room-door mock failure (`nav_map_filter` missing from
its stub).

November 9 placement regression: named dining-table settings remain oracle motion
hints, but atomic placement verification now accepts release onto the requested
table without a setting label. This matches the semantic snapshot and final task
scorer. Physical support, empty hand and requested storage containment remain
required. Resume the existing batch; successes are preserved and failed attempts
receive replacement scenes. This verifier fix does not establish physical success
for the next rollout.

November 9 second-pot placement recovery: composite dining-table placement now
searches the whole supported tabletop and ranks candidates from the current
dock. The original allocated table slot remains a navigation hint; it no longer
limits every redocking retry to the same small patch. Occupied/reserved object
footprints, real surface support rays, upright orientation and loaded approach
collision checks still apply. Redocking also preserves the original pickup yaw
used to orient the held object, resetting it only when binding a new pickup.
The first full replay with these changes still failed at the second pot: table
search and heading preservation alone did not solve the dock's reach problem.
Lower dining tables previously offered centered .38–.50 m offsets, but the closer
.26 m candidates were all laterally displaced and angled. Pot release now also
offers centered .33, .30 and .26 m candidates, before the farther alternatives;
the normal loaded route and swept collision validation still select the dock.
From the saved second-pot failure state, a collision-checked move to the .33 m
centered dock succeeded in 6.932 simulated seconds / 21.486 wall seconds, and the
physical release/withdrawal succeeded in 7.298 simulated seconds / 26.560 wall
seconds. Both pots were supported by the table and the hand was empty. This is
an isolated restored-state diagnostic, not full task qualification or dataset
footage: `runs/pot_placement_fix_20261109/closer_dock/diagnostic.json`.
The focused placement, heading, docking and navigation suite passes 55 tests.
Fresh full physical qualification of `warm_two_pots_000024` is tracked separately
in `runs/pot_placement_fix_20261109/full_centered_dock/qualification.json`; a
code/test pass alone must not be reported as a successful composite.
The fresh replay subsequently passed all semantic goals from scene setup. Both
pots reached the table after one explicit atomic redock each; the successful
release calls took 21.274 s and 7.064 s simulated time. Heating measured 130.576 s
and 79.720 s on separate burners, both burners finished off, and the hand was
empty. See [the full qualification report](reports/warm_two_pots_placement_20261109.md)
for rejected/recovered calls, wall times, retained motion checks, timing gaps and
artifact locations. This qualifies that failed five-room scene, not every random
scene. Dataset accounting still requires finalized video and metadata.

This is a generator and task-contract change. Software and static scene tests
do not demonstrate a successful physical pot pickup from the stove, cross-room
carry, or successful rollout from every newly sampled starting pose. Those are
accepted only after physics execution, required grasp/release checks, motion
validation and semantic scoring. The 50 Hz motion defaults and camera-mast
collision geometry remain enabled.

Verification on November 8: **174 targeted tests passed**, covering new quotas,
fixed-house locking/tamper detection, resume compatibility, material-only style
changes, test-policy freedom, revised task plans and semantic scorers, plus
existing task and sampler regressions. Static starting-pose checks found valid
floor-clearance candidates in all **27 rooms across 2–7-room reference houses**;
the report is `runs/fixed_v3_start_geometry_smoke/report.json`. These reference
geometry checks did not execute the robot or qualify the full new task rollouts.
