#!/bin/bash
# LinearBot, onboard sensors only: 2 bowls + 1 cup from the kitchen counter to the dining table in two trips
# (a bowl and the cup together, one in each hand, then the other bowl).
#
# usage: run_two_arm_dinner.sh RUN_DIR EPISODE_DIR RENDER_GPU MODEL_GPU
#   Start the model services first and set SERVICE_ENDPOINTS_FILE (scripts/start_eval_services.sh).
#   RENDER_GPU and MODEL_GPU must differ. EGL_DEVICE = MuJoCo's EGL number of RENDER_GPU when the two orders differ.
#   Rerunning with the same RUN_DIR keeps the stages that passed.
T=$(realpath -m "$1"); SCENE=$(realpath "$2"); G=$3; MG=$4
[ -n "$MG" ] && [ "$G" != "$MG" ] || { echo "usage: $0 RUN_DIR EPISODE_DIR RENDER_GPU MODEL_GPU (two different GPUs)"; exit 2; }
[ -n "$SERVICE_ENDPOINTS_FILE" ] && export SENSOR_MODEL_ENDPOINTS=$(cat "$SERVICE_ENDPOINTS_FILE")
[ -n "$SENSOR_MODEL_ENDPOINTS" ] || { echo "start the model services and set SERVICE_ENDPOINTS_FILE (scripts/start_eval_services.sh)"; exit 2; }
cd "$(dirname "$0")/../.." || exit 2; H=scripts/linearbot_sensor; P=${PYTHON:-.venv-sift/bin/python}
export MUJOCO_GL=egl CES_EVAL_ROBOT=linearbot PYTHONPATH=$PWD:$PWD/external/DAAAM/src:$PWD/external/molmospaces:$PYTHONPATH
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export MUJOCO_EGL_DEVICE_ID=${EGL_DEVICE:-$G}
export TRUTH_OBJS="bowl_01 bowl_02 cup_01"
mkdir -p "$T"

field() { $P -c "import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2]))" "$1" "$2" 2>/dev/null; }
aside() { [ -e "$T/$1" ] && mv "$T/$1" "$T/$1.failed_$(date +%m%d_%H%M%S)"; }   # a rerun keeps the failed try beside the new one
explore() {
  if [ "$(field $T/t1_explore/report.json status)" != stations_explored ]; then
    aside t1_explore; POINTING_MODEL=molmo CUDA_VISIBLE_DEVICES=$G,$MG timeout 9300 $P scripts/demo_semantic_navigation.py \
      --source $SCENE --output $T/t1_explore --preserve-initial-state --target 'dining table' --preferred-distance 1.1 \
      --station-exploration --navigation-mode semantic --object-map visual --perception daaam --explorer frontier \
      --map-resolution .05 --goal-room '' --vlm-device cuda:1 --seconds 600 --record-furniture-device cuda:1 > $T/t1_explore.log 2>&1
  fi
  st=$(field $T/t1_explore/report.json status); echo "STAGE t1_explore status=$st"; [ "$st" = stations_explored ]
}
transit() {  # start out room receptacle
  if [ "$(field $T/$2/report.json success)" != True ]; then
    aside $2; timeout 2400 $P scripts/test_fixed_map_transit.py --start $T/$1 --output $T/$2 --room "$3" --receptacle "$4" --seconds 400 > $T/$2.log 2>&1
  fi
  ok=$(field $T/$2/report.json success); echo "STAGE $2 success=$ok status=$(field $T/$2/report.json status)"; [ "$ok" = True ]
}
stage() {  # start out mode label [held] [dock label] [record of the other hand's object]
  if [ "$(field $T/$2/report.json success)" != True ]; then
    a=(--start $T/$1 --output $T/$2 --mode $3 --label $4)
    [ -n "$5" ] && a+=(--held $T/$5/held.pkl); [ -n "$6" ] && a+=(--dock-label "$6"); [ -n "$7" ] && a+=(--also $T/$7)
    aside $2; timeout 2400 $P $H/run_stage.py "${a[@]}" > $T/$2.log 2>&1
  fi
  ok=$(field $T/$2/report.json success); echo "STAGE $2 success=$ok reason=$(field $T/$2/report.json reason) sim_s=$(field $T/$2/report.json sim_s)"; [ "$ok" = True ]
}

explore || exit 1
export CUDA_VISIBLE_DEVICES=$G
transit t1_explore t2_transit_kitchen kitchen kitchen || exit 1
stage t2_transit_kitchen t3_pick_bowl pick bowl || exit 1
stage t3_pick_bowl t4_pick_cup pick cup '' '' t3_pick_bowl/held.pkl || exit 1
transit t4_pick_cup t5_carry_both 'dining room' 'dining table' || exit 1
stage t5_carry_both t6_place_both place both t4_pick_cup 'dining table' t4_pick_cup/held_other.pkl || exit 1
transit t6_place_both t7_transit_kitchen kitchen kitchen || exit 1
stage t7_transit_kitchen t8_pick_bowl pick bowl || exit 1
transit t8_pick_bowl t9_carry_table 'dining room' 'dining table' || exit 1
stage t9_carry_table t10_place_bowl place bowl t8_pick_bowl 'dining table' || exit 1
$P $H/stage_truth.py $T/t10_place_bowl 2>/dev/null | grep '^TRUTH'
$P $H/score_stage.py $T/t10_place_bowl $SCENE 2>/dev/null | grep '^SCORE'
