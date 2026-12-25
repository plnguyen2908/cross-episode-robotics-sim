# Household evaluation (GPT / Qwen planner, with or without memory)

This runs our household evaluation: **300 test episodes** of five long-horizon tasks
(`set_table`, `clear_and_store`, `prepare_and_serve_meal`, `unpack_and_sort_groceries`,
`warm_two_pots`) in 2–5 room houses (`test_same_map` 200 episodes + `test_new_map` 100).
A language model writes the whole plan zero-shot from the task instruction and our skill
catalog, and **rewrites the rest of the plan after any failed call** (`--planner gpt_replan`,
GPT-6.1 through the OpenAI API; `qwen_replan` uses a local Qwen3-VL-8B instead). The robot
executes every call with onboard sensors only (SLAM, pointing, grasping, navigation); the
private task scorer gives success and a progress rate. Details: [docs/qwen_zero_shot_open_loop.md](qwen_zero_shot_open_loop.md).

Two settings, same robot, skills, planner and scorer:

| Setting | What the planner and robot get | Slurm |
|---|---|---|
| **Zero-shot** | the task instruction and the skill catalog only; the robot explores the house live | `MEMORY=0` |
| **With memory** | also what happened in this house before: the 500 recorded *history* episodes (same house, same task) give the planner a text procedure and where objects were found, and give the robot a visual map of the house to relocalize in, remembered routes, and remembered fixture motions. Every memory step falls back to the zero-shot skill if it does not apply | `MEMORY=1` (default; data: `prepare_eval_data.py --memory`) |

Memory never contains simulator truth (no true poses, maps or object identities): only the history
episodes' onboard camera streams, the robot's own recorded commands and skill logs, and text
summaries of them. See [What the memory does](#what-the-memory-does) below.

## What you need

| | |
|---|---|
| GPUs (80 GB A100/H100, one node) — choose a layout | **A. Own services per episode (recommended): 8 GPUs.** `SERVICE_SETS=8`: each GPU runs one full copy of the model services (~41 GB) and one episode that uses only that copy, so episodes never wait for each other's model requests. 300 episodes ≈ 30 h ≈ 240 GPU-hours (`EPISODES_PER_SET=2`: 16 episodes at once, ≈ 15 h ≈ 120 GPU-hours, two episodes share a copy). <br>**B. Shared services: 2 GPUs** (the default). One GPU runs one copy of the services for all episodes, the other runs up to 8 episodes (~1.2 GB each); cheaper (≈ 30 h ≈ 60 GPU-hours) but episodes queue for the shared models. |
| CPU / RAM | ~10 cores and ~6 GB RAM per running episode + ~10 GB per service copy (8 episodes: **96 cores, 128 GB**; 16 episodes: 192 cores, 256 GB) |
| Disk | ~200 GB data + ~110 GB download (deleted after unpacking with `--delete-shards`) + ~150–300 GB results; memory adds ~15 GB download (deleted after unpacking with `--delete-shards`) + ~21 GB unpacked |
| Software | Linux x86-64, NVIDIA driver for CUDA 12.x, CUDA toolkit 12.x `nvcc` for M2T2's CUDA op (optional: the setup downloads a CUDA 12.6 compiler if none is found; cuRobo needs none), gcc, `git`, `zstd`, EGL/libGL for headless MuJoCo rendering, internet on the setup node |
| API | `OPENAI_API_KEY` for `--planner gpt_*` (not needed for `qwen_*`) |

## 1. Get the code and build the environments (once, ~10–30 min, ~62 GB)

Run on a node with internet access (a login node is fine); no sudo needed.

```bash
git clone https://github.com/plnguyen2908/cross-episode-robotics-sim.git
cd cross-episode-robotics-sim
export TORCH_CUDA_ARCH_LIST="8.0;9.0"   # your GPUs' compute capability (A100 8.0, H100 9.0); default covers A100/3090/L40/H100
bash scripts/setup_eval_env.sh
source eval_env.sh                      # before every run (the Slurm script does this itself)
```

It clones the external code at pinned commits and applies our patches (`patches/eval_env/`):
MolmoSpaces (robot models, controllers; our controller patch), cuRobo (arm motion planning, built
from source at a pinned commit), M2T2, GraspGen-X, DAAAM/FastSAM, RoboCasa and RoboSuite. It
installs Python 3.11.14 with `uv`, and builds three self-contained environments from pinned
requirements (`.venv-sift` main runtime, `.venv-m2t2`, `.venv-graspgenx`), plus `.venv-hydra`: native
Hydra, which maps cups and bowls when navigating to them (a conda lock installed with a pinned micromamba, and
pinned MIT-SPARK sources compiled into `.tools/hydra_ws`). It also compiles M2T2's CUDA op,
downloading a CUDA 12.6 compiler if no `nvcc` 12.x is found. Then it downloads the model weights at
pinned revisions (Qwen3-VL-8B, our Qwen3-VL pointing adapter, Molmo2-4B, M2T2, GraspGen-X, FastSAM) and the MolmoSpaces resources
(~13 GB) into `.venv-eval-cache/`, so offline compute nodes work. It writes `eval_env.sh` and ends with a
self-check (`scripts/check_eval_env.py`: CUDA, EGL rendering, Open3D/pycolmap CUDA, cuRobo IK,
model loading). Re-running continues after a failure. Requirements and knobs (`HF_HOME`,
`CUDA_HOME`, `SKIP_HF_MODELS`, ...) are listed at the top of the script.
`.venv-sift/bin/python scripts/check_eval_services.py --base-port 52000 --gpu 0` optionally starts each
model service once, sends one request and stops it.

**Pointing (2026-12-06):** the default pointer is our fine-tuned Qwen3-VL-8B LoRA
([plnguyen2908/cross-episodic-sim-qwen3vl-pointer](https://huggingface.co/plnguyen2908/cross-episodic-sim-qwen3vl-pointer),
service `qwen_point`, started by `scripts/start_eval_services.sh`) for fixture handles, the dining table, baskets and
household objects; Molmo2 still answers the other prompts (stove knobs, buttons, room doors). Offline on 4,412
onboard test frames: 95% of points on target vs Molmo2's 77% (handles 95% vs 26%). `POINTING_MODEL=molmo` restores
Molmo2 everywhere. An environment set up before this change needs the adapter and three packages once:

```bash
uv pip install --python .venv-sift/bin/python --no-deps accelerate==1.10.1 bitsandbytes==0.47.0 peft==0.17.1
HF_HUB_OFFLINE=0 .venv-sift/bin/python -c 'from cross_episode_sim.perception.qwen_pointing import resolve_adapter; print(resolve_adapter())'
```

## 2. Download and prepare the test data (once, ~110 GB download)

```bash
export DATA=/scratch/$USER/cross-episodic-sim-v4        # any large disk
HF_HUB_OFFLINE=0 .venv-sift/bin/python scripts/prepare_eval_data.py --root $DATA --delete-shards
```

This downloads only the two test splits and `eval/eval_scene_assets.tar.zst` from
[plnguyen2908/cross-episodic-sim](https://huggingface.co/datasets/plnguyen2908/cross-episodic-sim),
unpacks them, rewrites the scenes' asset paths to `$DATA/assets` and compiles a sample of
scenes as a check. It ends with `ready: --dataset $DATA`. Re-running resumes.

(`eval_env.sh` sets `HF_HUB_OFFLINE=1` so jobs never download; data preparation needs it off.)

**Then download the memory** (~15 GB of archives, ~21 GB unpacked, into the same `$DATA`; needed for `MEMORY=1`, the default):

```bash
HF_HUB_OFFLINE=0 .venv-sift/bin/python scripts/prepare_eval_data.py --root $DATA --memory --delete-shards
# test splits already prepared: add --memory-only; another dataset revision: --revision <branch|tag|commit>
```

This puts everything the memory reads under the same `$DATA`:

```
$DATA/memory/
  episode_memory.json, lists/, index.json   which history episodes each test episode may use (frozen)
  visual/                                   visual memory map and memory index of each house
  visual_tour_root/                         links into visual/ (recreated by the script)
  actions/                                  recorded robot commands of the 500 history episodes
  history_streams/                          onboard RGB-D streams and SLAM trajectories of 70 tracked history
                                            episodes (~11 GB)
  wrist_memory/<episode>.h5                 recorded wrist RGB-D frames of the same 70 episodes (~4 GB)
  wrist_memory/past_holds.json              where each past robot held its object, measured once offline from
                                            those frames and its commands (without it: measured live, ~5 s each)
  text/                                     text memory: task procedures and where objects were found
$DATA/fine_tuning/batches/<batch>/<episode>/  skill_calls.json, instruction.txt, config.json of the 500 history
                                              episodes; not the 183 GB fine-tuning split
```

The memory reads only what the past robot recorded (its commands, skill segments, onboard navigation
and wrist RGB-D, SLAM poses) and the maps built from them; never a history episode's simulator scene
(object poses, shapes, contacts), which is not in the download.

The archives are checked against `memory/archives/MANIFEST.json` (sha256) before unpacking, and the
script ends by checking that every file the memory lists name is there. The code finds all of it
from `--dataset` (`MEMORY_ROOT=<dir>` overrides `$DATA/memory`; code: `cross_episode_sim/evaluation/memory_paths.py`).

## 3. Run on Slurm

```bash
export OPENAI_API_KEY=...            # only for gpt_* planners; inherited by the job, never written to disk

# 1. Quick check first: one same-layout episode per task (5 episodes, about 1 h)
DATA=$DATA MEMORY=1 SPLITS=test_same_map PER_TASK=1 OUT=$PWD/runs/household_eval/quick_check \
    sbatch scripts/slurm/household_eval.sbatch

# 2. The evaluation: GPT planner with memory, all 300 test episodes (200 same-layout + 100 new-layout, ~30 h)
#    A. own services per episode (recommended): 8 GPUs, 8 episodes at once
DATA=$DATA MEMORY=1 SERVICE_SETS=8 OUT=$PWD/runs/household_eval/gpt_memory_300 \
    sbatch --gres=gpu:8 --cpus-per-task=96 --mem=160G scripts/slurm/household_eval.sbatch
#    B. shared services (cheaper): 2 GPUs, 8 episodes at once
DATA=$DATA MEMORY=1 OUT=$PWD/runs/household_eval/gpt_memory_300 sbatch scripts/slurm/household_eval.sbatch

#    If the job stops before all 300 are done (time limit, preemption, node failure), submit the SAME command
#    again: the same OUT continues the batch, keeps the finished episodes and runs only the rest.
tail -f household-eval-<jobid>.out   # one line per event; "finished: success=... progress=..." per episode

# Zero-shot baseline for comparison: the same commands with MEMORY=0 and a different OUT
# (a batch keeps its setting; continuing a memory batch with MEMORY=0 stops with an error)
```

The job starts the model services (layout A: one copy on every GPU; B: one copy on the
first GPU), checks EGL rendering on the episode GPUs, runs all 300 episodes and writes
the summaries. Settings
(environment variables, defaults in the script):

| Variable | Default | Meaning |
|---|---|---|
| `PLANNER` | `gpt_replan` | `gpt_replan`, `gpt_zero_shot` (no replanning), `qwen_replan`, `qwen_zero_shot`, `recipe` (fixed oracle-style recipe) |
| `PLANNER_MODEL` / `PLANNER_EFFORT` | `gpt-6.1-sol` / `high` | OpenAI model and reasoning effort for `gpt_*` |
| `MEMORY` | `1` | `1`: the memory setting (`eval_households.py --memory`): text memory of this house and task in the planner prompt, visual relocalization, memory navigation (a confident relocalization replaces exploration), remembered fixture motions. Works with `gpt_replan` and `qwen_replan`. Needs `prepare_eval_data.py --memory`. `0`: zero-shot |
| `LIMITS` | `--gpt-limits`; with `MEMORY=1`: `--memory-limits` | per episode: 45 min wall, 15 simulated min, 100 skill calls (same budget as our GPT-as-policy baseline); `--memory-limits` is 45 min wall, **20** simulated min, 100 calls (the budget of our memory runs; pass `LIMITS=--gpt-limits` to compare at 15 min); e.g. `"--sim-minutes 15 --max-calls 100"` drops the wall cap |
| `EPISODES_PER_GPU` | `8` | parallel episodes per episode GPU (CPU is usually the limit) |
| `SERVICE_SETS` / `EPISODES_PER_SET` | `1` / `1` | `SERVICE_SETS=N`: N copies of the model services, one per GPU (~41 GB each), and each episode uses only its own copy, so episodes never wait for each other's model requests; request N GPUs (`--gres=gpu:N`). E.g. `SERVICE_SETS=8` on 8 × 80 GB GPUs runs 8 episodes, each with its own services (~4× the GPU-hours of the default 2-GPU layout) |
| `SPLITS` / `TASKS` | `test` / all five | e.g. `SPLITS=test_same_map TASKS=set_table` |
| `PER_TASK` | all | run only the first N episodes of each task (a quick check) |
| `OUT` | `runs/household_eval/slurm_<jobid>` | where the batch goes. Set it (as above) so that re-submitting the same command resumes an interrupted batch (finished episodes are kept); the default changes with every job ID |

Without Slurm, the same steps by hand on one machine:

```bash
bash scripts/start_eval_services.sh --gpus 0 --out runs/services &   # add --qwen-planner for qwen_*
export SERVICE_ENDPOINTS_FILE=runs/services/endpoints.json
PYTHONPATH=$PWD .venv-sift/bin/python scripts/eval_households.py --dataset $DATA --split test --tasks set_table,clear_and_store,prepare_and_serve_meal,unpack_and_sort_groceries,warm_two_pots \
    --gpus 1,1,1,1,1,1,1,1 --planner gpt_replan --gpt-limits --output runs/household_eval/my_batch
bash scripts/eval_household.sh $DATA/test_same_map/batches/round_continuous/set_table_000024 --gpu 1 --planner gpt_replan --gpt-limits  # one episode, live log
# with memory: add --memory (and --memory-limits in place of --gpt-limits)
PYTHONPATH=$PWD .venv-sift/bin/python scripts/eval_households.py --dataset $DATA --split test --tasks all \
    --gpus 1,1,1,1,1,1,1,1 --planner gpt_replan --memory --memory-limits --output runs/household_eval/my_memory_batch
bash scripts/eval_household.sh $DATA/test_same_map/batches/round_continuous/set_table_000024 --gpu 1 --planner gpt_replan --memory --memory-limits
```

`--into <batch>` continues an existing batch (episodes with a report are kept; a folder without
one is renamed `*_failedstart_<n>` and rerun). A batch remembers its setting: continuing a memory
batch without `--memory` (or the reverse) stops with an error.

## What the memory does

**Same-layout test houses** (`test_same_map`, 200 episodes; the house has history episodes):
- **Planner:** the prompt adds a text procedure for this task in this house (written by Gemini
  from the history episodes) and *where to search*: where the needed objects were found in this
  house's past pickups. The planner still writes its own plan and replans after failed calls; a
  call can ask to use memory.
- **Relocalization:** at the start the robot matches its first onboard RGB-D scan against the
  house's visual memory map. If the fit is good (≤ 3.0 cm, or ≤ 3.5 cm with ≥ 95% of the scan
  within 15 cm of the map) it skips live exploration; otherwise it explores as in zero-shot.
- **Navigation and manipulation:** remembered routes between rooms (A* on the memory map),
  remembered fixture open/close and button presses, and constrained pick/place near remembered
  spots. Each step falls back to the zero-shot skill when it does not apply.

**New-layout test houses** (`test_new_map`, 100 episodes; never seen in history):
- **Planner:** the text memory comes from *other* houses: the task's most common procedure and
  where objects usually started ("N of M past pickups in other houses …").
- **Robot:** live exploration as in zero-shot. Later trips between rooms replay the robot's own
  exploration path. Fixture motions (microwave, fridge, drawer open/close and placing inside;
  microwave Start/Stop) are replayed relative to the observed handle from a history robot's
  motion on the same kind of fixture.

Code: `cross_episode_sim/evaluation/{text_memory,episode_memory,search_places}.py` (planner
memory), `navigation/{visual_relocalization,memory_navigation,live_route_memory,fixture_transfer}.py`
(robot memory), `mapping/{history_localization,history_routes,action_memory}.py`.

## 4. Results

**Everything in one file:** `<OUT>/batch/all_results.jsonl`, one JSON line per episode, appended as
each episode finishes: task, room count, split, success, termination, final checks, progress
(done/total/rate and per step), the progress after every call, every skill call (planned and
executed arguments, outcome, real cause, time), every planner request (prompt, raw reply,
repairs, replans, token usage for GPT), the executed plan and the failed calls, and for memory runs
`memory` (the setting: text memory, style, memory navigation, skip explore) and `memory_events`
(every memory decision from `live.log`, below, with its time and parsed details)
(`scripts/collect_results.py <batch>` rebuilds it; the shared skill catalog is in `planner_catalog.json`).

The same data per episode folder `<task>-<rooms>r-<id>/`:
`live.log`, `episode/report.json` (success, progress, termination, failed calls with causes),
`episode/calls.jsonl` (every skill call: planned and executed arguments, outcome, real cause,
time), `episode/qwen_plan.json` (planner prompt, every reply, repairs, replans and, for GPT,
token usage per request), `episode/semantic_plan.json`. Batch files: `summary.json`,
`summary_by_rooms.json` (success rate and mean progress rate overall, by task, by room count
and task × rooms, and how episodes ended), `planner_usage.json` (API tokens and cost for `gpt_*`).
`python3 scripts/eval_households.py --rescore <batch>` rebuilds the summaries.

With memory, `run_info.json` in each episode folder records the setting (text memory, style,
memory navigation), `episode/qwen_plan.json` holds the prompt with the memory text, and
`live.log` shows each memory decision: `TEXT_MEMORY` (what went into the prompt),
`MEMORY_HANDOVER` (relocalization fit in m; `null` = refused, the episode explores live),
`MEMORY_MOVE` / `MEMORY_FIXTURE` / `MEMORY_PICK` / `MEMORY_PLACE` (each remembered motion and
its result) and `MEMORY_*_FALLBACK` (a fall back to the zero-shot skill, with the cause); the same lines
are the `memory_events` of each episode in `all_results.jsonl`.
Compare a memory batch with a zero-shot batch of the same splits: `summary_by_rooms.json` of each.

## Time and cost (estimate for all 300 episodes)

- **Wall time:** almost every episode uses its full 45-minute budget, so 300 episodes at 8 in
  parallel take **~30 h** (16 in parallel: ~15 h).
- **GPU:** layout A (8 × 80 GB, own services per episode): **~240 GPU-hours** (~120 with
  `EPISODES_PER_SET=2`); layout B (2 × 80 GB, shared services): **~60 GPU-hours**. At typical cloud
  A100 prices ($1.5–3 per GPU-hour): A ≈ $360–720 (≈ $180–360 with 2 per set), B ≈ $90–180.
- **OpenAI API (`gpt_replan`, GPT-6.1 Sol: $2 input / $0.10 cached input / $10 output per million tokens):**
  GPT is called only to write the plan (plus up to 2 repairs if it breaks a catalog/contract rule)
  and to rewrite the rest of the plan after a failed call (at most 10 replans); the robot's skills
  execute the up-to-100 calls without the model. Our runs average **2–3 requests per episode**;
  each sends ~4–5 k input tokens (mostly a cacheable repeated prefix) and gets back the plan
  (~0.5–1 k tokens) plus reasoning tokens. Measured on a grocery episode with `gpt-6.1-sol` at `high`
  effort: 1 request, 3.0 k input + 1.2 k output (0.7 k reasoning) tokens, **$0.02 per episode**; with
  replans after failures expect **~$0.02–0.10 per episode, ≈ $6–30 for 300 episodes** (hard upper bound with all 10 replans and repairs in every episode ≈ $300). For comparison, GPT
  *controlling the robot directly* (one request per action, two camera images each, 100 calls)
  used 393 M input tokens for 95 episodes, ≈ $0.68 per episode. `planner_usage.json` gives the real total.
- **With memory:** the prompt is longer (the memory text); measured **≈ $0.045 per episode**
  (≈ $14 for 300). Same-layout episodes that skip exploration usually finish well before 45 min,
  so wall time is somewhat lower than zero-shot.

## Troubleshooting

- **A service does not get ready:** see `<OUT>/services/<name>.log`; the first start downloads weights.
- **EGL render check fails under Slurm:** MuJoCo renders headless through EGL on the episode's GPU.
  Check that the GPU nodes have the NVIDIA EGL library (`libEGL_nvidia.so`) and its vendor file
  (`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`); some clusters number EGL devices differently
  inside a job, in which case request whole nodes/exclusive GPUs or ask the admins.
- **`--planner gpt_*` stops at launch:** the launcher checks `OPENAI_API_KEY` and the model ID first.
- **Episodes "ended without a report":** usually a service or disk problem at start; the launcher
  retries each such episode once and keeps the failed folder as `<name>_failedstart_<n>`.
- **`MEMORY=1` stops at launch with "memory not found":** run `prepare_eval_data.py --root $DATA --memory`
  (or set `MEMORY_ROOT`). The launcher checks every same-layout episode's history list before starting.
- **Memory episodes always explore:** `live.log` shows `MEMORY_HANDOVER null`: the relocalization
  fit was refused and that episode explores as in zero-shot, which is the intended fallback, not an
  error. `MEMORY_INDEX_MISSING` means the house's memory index was not downloaded.

## Release status notes

> **Status (2026-11-27):** the memory evaluation is released. The code (`MEMORY=1`, `prepare_eval_data.py --memory`)
> is on main and the memory data is on Hugging Face (`memory/archives/`, 14 archives, checked against `MANIFEST.json`).
> It was tested from a fresh clone of main (`f3bf2c8`) and a fresh memory download, with the Qwen planner. Set table
> (table-5r-000006) reached 4/4 goals in 17/17 calls. Clear and store (store-4r-000003) reached 3/6 goals before the
> 45-min limit: one docking collision check, then "Fixture posture did not settle" twice. These are skill failures, not
> setup errors. Project code and memory were read only from the clone and `$DATA`, plus per-user caches. Not run in
> that clean setup: the GPT planner, which needs your `OPENAI_API_KEY`. The memory-fallback fix (`62d7bb8`) was not
> triggered in these runs; it was tested on our machine with forced fallbacks.
> Later on main, `c132b97` (memory path only, from gptmem-eval8 / qwenmem-eval10) fixes a microwave door read as
> closed while open, tightens the remembered close, and re-acquires tracking after a memory motion. It was tested on
> our machine (meal-2r-000027 5/5 with forced tracking loss; meal-5r-000024 door shut, food heated, 3/5), not in the
> clean setup.
> **Update 2026-12-06:** the wrist camera no longer sees through the gripper (5 mm render near clip; see AGENTS.md).
> The wrist memory on Hugging Face was re-recorded with it, and the v4 videos are re-rendered. If you downloaded the
> memory before, pull main and run `python scripts/prepare_eval_data.py --root $DATA --memory` again: it fetches and
> unpacks only the two changed archives (`wrist_memory`, `wrist_past_holds`, about 4 GB).
> Release notes: [docs/memory_eval_release.md](memory_eval_release.md).
