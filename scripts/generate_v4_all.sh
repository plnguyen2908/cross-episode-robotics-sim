#!/usr/bin/env bash
# Run every v4 split in parallel (one process per split) on the chosen GPUs, then
# show live progress here. Ctrl-C closes this view only; generation keeps running.
# Rerun the same command any time to start missing splits and reopen the view.
# Usage: CES_DATAGEN_GPUS=5,6,3,4,1 scripts/generate_v4_all.sh [runs/all_open_fixed_v4]
# Same-layout splits wait automatically until history has a parent episode per task/room count.
set -euo pipefail
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$repo_dir"
out="${1:-runs/all_open_fixed_v4}"
: "${CES_DATAGEN_GPUS:?set CES_DATAGEN_GPUS, e.g. 5,6,3,4,1}"
export CES_DATAGEN_GPUS MUJOCO_GL="${MUJOCO_GL:-egl}" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
export ROBOCASA_DIR="${ROBOCASA_DIR:-$repo_dir/external/robocasa/robocasa}"
py="${PYTHON:-/home/leos/.venvs/sim/bin/python}"
workers=$(echo "$CES_DATAGEN_GPUS" | tr ',' '\n' | grep -c .)
# Episodes per GPU (mostly CPU-bound); total parallel episodes = GPUs x slots.
export CES_DATAGEN_SLOTS_PER_GPU=${CES_DATAGEN_SLOTS_PER_GPU:-1}
workers=$(( workers * CES_DATAGEN_SLOTS_PER_GPU ))
mkdir -p "$out/logs"
for split in fine_tuning test_new_map dev_new_map test_same_map dev_same_map; do
  if pgrep -f "fixed_layout_dataset_v4 .*--split $split" >/dev/null; then
    echo "$split: already running"; continue
  fi
  # New-layout test caps at 2 episodes at a time so history keeps GPUs (V4_TEST_NEW_WORKERS overrides).
  w=$workers; [ "$split" = test_new_map ] && w=$(( ${V4_TEST_NEW_WORKERS:-2} < workers ? ${V4_TEST_NEW_WORKERS:-2} : workers ))
  nohup "$py" -m cross_episode_sim.generation.fixed_layout_dataset_v4 --output "$out" \
      --workers "$w" --split "$split" >> "$out/logs/$split.log" 2>&1 &
  echo "$split: started (pid $!), log $out/logs/$split.log"
done
sleep 5

# Live view: totals per split and task, then the latest finished episodes and any errors.
trap 'echo; echo "View closed; generation keeps running. Rerun this script to reopen."; exit 0' INT
while true; do
  clear
  echo "v4 generation  $(date '+%H:%M:%S')   GPUs $CES_DATAGEN_GPUS   (Ctrl-C closes this view only)"
  echo
  "$py" scripts/v4_progress.py "$out" 2>/dev/null || true
  echo
  echo "Running split processes: $(pgrep -fc 'fixed_layout_dataset_v4' || true)    episodes running: $(pgrep -fc 'composite_pilot --worker' || true)"
  echo "Latest finished episodes:"
  grep -hE ": (PASS|FAIL) \|" "$out"/logs/*.log 2>/dev/null | tail -8 | cut -c1-170 || true
  errs=$(grep -lE "Traceback|Error:" "$out"/logs/*.log 2>/dev/null || true)
  [ -n "$errs" ] && echo && echo "Logs with errors: $errs"
  sleep 30
done
