#!/usr/bin/env bash
# v3.1 protocol 3 (optional, experiment G): fine-tune the models selected in A to F on a few labeled CT or NY tiles, then evaluate and summarize.
# Not part of run_formal_v3.sh; run it only if you choose to. Results are reported separately from protocols 1 and 2.
# Requires: run_formal_v3.sh has finished the source runs. For before/after differences, run run_final_eval_v3.sh first.
# Usage:
#   Formal: RUN_ROOT=./work_dirs/formal_v3.1 bash run_finetune_v3.sh
#   Other step count: FT_ITERS=2000 bash run_finetune_v3.sh (a new step count needs a new FT_ROOT)
#   Smoke test: SMOKE=1 RUN_ROOT=<output directory of SMOKE=1 bash run_formal_v3.sh> bash run_finetune_v3.sh
#   Statistics only: FT_STEPS=stats bash run_finetune_v3.sh
# After an interruption rerun the exact same command: finished runs are skipped, interrupted training resumes from the latest checkpoint, missing evaluations are added.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export DATA_ROOT="${DATA_ROOT:-../data/processed}"
CA_ROOT="${CA_ROOT:-$DATA_ROOT/CA}"
CT_ROOT="${CT_ROOT:-$DATA_ROOT/CT}"
NY_ROOT="${NY_ROOT:-$DATA_ROOT/NY}"

SMOKE="${SMOKE:-0}"
if [[ "$SMOKE" == 1 ]]; then
  MODE_DIR=smoke; mode_flag=(--smoke_test); SEEDS="${SEEDS:-42}"; MAX_EVAL_IMAGES="${MAX_EVAL_IMAGES:-2}"
  RUN_ROOT="${RUN_ROOT:?SMOKE=1 needs RUN_ROOT set to the output directory of SMOKE=1 bash run_formal_v3.sh}"
else
  MODE_DIR=formal; mode_flag=(); SEEDS="${SEEDS:-42 43 44}"; MAX_EVAL_IMAGES=0
  RUN_ROOT="${RUN_ROOT:-./work_dirs/formal_v3.1}"
fi
FT_ROOT="${FT_ROOT:-$RUN_ROOT/finetune_v3.1}"

# ---- Experiment design (fixed in advance; changing any item below needs a new FT_ROOT)
FT_ITERS="${FT_ITERS:-1000}"                                  # steps per fine-tuning run (switch)
FT_SOURCES="${FT_SOURCES:-A B C D E B_continued F scratch}"   # starting points; scratch = random init, target labels only
FT_DOMAINS="${FT_DOMAINS:-CT NY}"                             # each target domain is fine-tuned separately
FT_MAIN_BUDGET="${FT_MAIN_BUDGET:-10}"                        # label budget (tiles) run for every source
FT_CURVE_SOURCES="${FT_CURVE_SOURCES:-B scratch}"             # sources that also get the label-budget curve
FT_CURVE_BUDGETS="${FT_CURVE_BUDGETS:-5 10 20}"
FT_SAMPLING="${FT_SAMPLING:-stratified}"                      # stratified: keep the share of empty tiles; pv_only: PV tiles only
FT_EVAL_CA="${FT_EVAL_CA:-main}"                              # CA test (forgetting): main = main budget only, all = every run, none = skip
FT_EVAL_OTHER="${FT_EVAL_OTHER:-0}"                           # 1: models fine-tuned on CT are also evaluated on NY test (and vice versa)
FT_STEPS="${FT_STEPS:-train stats}"                           # train (includes evaluation) and/or stats

# ---- Training settings: default to the formal runs (read from exp_A run_config.json); environment variables override
first_seed="${SEEDS%% *}"
A_CONFIG="$RUN_ROOT/exp_A/seed_${first_seed}/${MODE_DIR}/run_config.json"
formal_value() {  # formal_value <key> <fallback>
  if [[ -f "$A_CONFIG" ]]; then
    python -c "import json,sys; v=json.load(open(sys.argv[1], encoding='utf-8')).get(sys.argv[2]); print(sys.argv[3] if v is None else v)" \
      "$A_CONFIG" "$1" "$2"
  else
    echo "$2"
  fi
}
[[ -f "$A_CONFIG" ]] || echo "Note: $A_CONFIG not found; LR and other unset values use the code defaults" >&2
LR="${LR:-$(formal_value lr 0.001)}"
MOMENTUM="${MOMENTUM:-$(formal_value momentum 0.0)}"
FG_CROP_PROB="${FG_CROP_PROB:-$(formal_value fg_crop_prob 0.0)}"
LOSS_TYPE="${LOSS_TYPE:-$(formal_value loss_type ce)}"
EMA_DECAY="${EMA_DECAY:-$(formal_value ema_decay 0.99)}"
BATCH_SIZE="${BATCH_SIZE:-$(formal_value batch_size 4)}"
NORM_TYPE="${NORM_TYPE:-$(formal_value norm_type BN)}"
CKPT_INTERVAL="${CKPT_INTERVAL:-200}"   # checkpoint interval for resuming (no validation during fine-tuning)

# ---- Speed options (results unchanged)
NUM_WORKERS="${NUM_WORKERS:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-2}"
TILE_BATCH="${TILE_BATCH:-8}"
LOG_INTERVAL="${LOG_INTERVAL:-20}"
CACHE_DIR="${CACHE_DIR:-}"
DEVICE="${DEVICE:-tpu}"
has_step() { [[ " $FT_STEPS " == *" $1 "* ]]; }

data=(--ca_root "$CA_ROOT" --ct_root "$CT_ROOT" --ny_root "$NY_ROOT")
mkdir -p "$FT_ROOT/logs"

if has_step train; then
  python check_processed_data.py --domains CA CT NY "${data[@]}"
  [[ -f "$RUN_ROOT/array_size_bins.json" ]] || { echo "Missing $RUN_ROOT/array_size_bins.json (written by run_formal_v3.sh)" >&2; exit 2; }
  SPLIT_JSON="$(ls "$RUN_ROOT"/semi_splits*.json 2>/dev/null | head -n 1 || true)"
  [[ -n "$SPLIT_JSON" ]] || { echo "No semi_splits*.json in $RUN_ROOT: is RUN_ROOT an output directory of run_formal_v3.sh?" >&2; exit 2; }
  SETTINGS="P3|SMOKE=$SMOKE|ITERS=$FT_ITERS|MOM=$MOMENTUM|MAIN=$FT_MAIN_BUDGET|CURVE=$FT_CURVE_SOURCES/$FT_CURVE_BUDGETS|SAMPLING=$FT_SAMPLING|LR=$LR|FG=$FG_CROP_PROB|LOSS=$LOSS_TYPE|EMA=$EMA_DECAY|BS=$BATCH_SIZE|NORM=$NORM_TYPE|CKPT=$CKPT_INTERVAL|DEVICE=$DEVICE"
  python lock_run.py --work_dir "$FT_ROOT" "${data[@]}" --settings "$SETTINGS" --split_json "$SPLIT_JSON" --domains CA CT NY \
    || { echo "Protocol 3 settings or data differ from the first run in $FT_ROOT: use a new FT_ROOT (see the error above)" >&2; exit 2; }
  printf '%s %s\n' "$(date '+%F %T')" "$SETTINGS" >> "$FT_ROOT/run_settings.log"

  speed=(--num_workers "$NUM_WORKERS" --eval_workers "$EVAL_WORKERS" --tile_batch "$TILE_BATCH" --log_interval "$LOG_INTERVAL")
  [[ -n "$CACHE_DIR" ]] && speed+=(--cache_dir "$CACHE_DIR")
  common=("${data[@]}" "${speed[@]}" --device "$DEVICE" --run_root "$RUN_ROOT" --label_file "$FT_ROOT/target_label_subsets.json"
          --size_bins "$RUN_ROOT/array_size_bins.json" --batch_size "$BATCH_SIZE" --img_size 512 --base_channels 64
          --lr "$LR" --momentum "$MOMENTUM" --fg_crop_prob "$FG_CROP_PROB" --loss_type "$LOSS_TYPE" --ema_decay "$EMA_DECAY" --norm_type "$NORM_TYPE"
          --max_iters "$FT_ITERS" --val_interval "$CKPT_INTERVAL" --label_sampling "$FT_SAMPLING"
          --max_eval_images "$MAX_EVAL_IMAGES" ${mode_flag[@]+"${mode_flag[@]}"})

  launch() {
    local name="$1"; shift
    echo "===== $name started $(date '+%F %T')" | tee -a "$FT_ROOT/logs/${name}.log"
    /usr/bin/time -p python -u "$@" 2>&1 | tee -a "$FT_ROOT/logs/${name}.log"
  }
  budgets_of() {  # budgets_of <source>
    local out="$FT_MAIN_BUDGET"
    [[ " $FT_CURVE_SOURCES " == *" $1 "* ]] && out="$out $FT_CURVE_BUDGETS"
    tr ' ' '\n' <<< "$out" | grep -v '^$' | sort -n -u | tr '\n' ' '
  }
  source_done() {  # source_done <source> <seed>
    local sub=""
    [[ "$1" == C ]] && sub="/finetune"
    [[ "$1" == scratch || -f "$RUN_ROOT/exp_$1/seed_$2/${MODE_DIR}${sub}/metrics_summary.json" ]]
  }
  all_evaluated() {  # all_evaluated <run dir> <domains...>
    local out="$1"; shift
    [[ -f "$out/metrics_summary.json" ]] && python -c "import json,sys; d=set(json.load(open(sys.argv[1], encoding='utf-8'))['evaluated_domains']); sys.exit(0 if set(sys.argv[2:]) <= d else 1)" "$out/metrics_summary.json" "$@"
  }

  for seed in $SEEDS; do
    for dom in $FT_DOMAINS; do
      other=NY; [[ "$dom" == NY ]] && other=CT
      for src in $FT_SOURCES; do
        if ! source_done "$src" "$seed"; then echo "Skip G_${src}_${dom} (seed $seed): the formal $src run is not finished"; continue; fi
        for k in $(budgets_of "$src"); do
          evals=("$dom")
          if [[ "$FT_EVAL_CA" == all || ( "$FT_EVAL_CA" == main && "$k" == "$FT_MAIN_BUDGET" ) ]]; then evals+=(CA); fi
          [[ "$FT_EVAL_OTHER" == 1 ]] && evals+=("$other")
          name="G_${src}_${dom}_k${k}"
          out="$FT_ROOT/$name/seed_${seed}/${MODE_DIR}"
          if all_evaluated "$out" "${evals[@]}"; then echo "Skip ${name}_${seed}: already finished"; continue; fi
          cmd=(exp_G_target_finetune.py "${common[@]}" --seed "$seed" --source "$src" --target_domain "$dom"
               --label_budget "$k" --eval_domains "${evals[@]}" --work_dir "$FT_ROOT/$name")
          if [[ ! -f "$out/final_model.pth" && -f "$out/latest_model.pth" ]]; then
            launch "${name}_${seed}" "${cmd[@]}" --resume "$out/latest_model.pth"
          else
            launch "${name}_${seed}" "${cmd[@]}"
          fi
        done
      done
    done
  done
fi

if has_step stats; then
  python analysis/compute_finetune_statistics.py --ft_root "$FT_ROOT" --run_root "$RUN_ROOT" --mode "$MODE_DIR" "${data[@]}"
fi
echo "Protocol 3 done: $FT_ROOT (statistics in $FT_ROOT/analysis, separate from the formal analysis)"
