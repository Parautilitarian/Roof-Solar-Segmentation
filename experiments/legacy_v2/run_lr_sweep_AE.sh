#!/usr/bin/env bash
# v2 learning-rate search for Experiments A and E on Vegas val only.
# Uses --tuning_run, so no NC image or mask is ever opened. Results are summarized at the end.
#   VEGAS_ROOT=... bash run_lr_sweep_AE.sh
# Optional: LRS="0.003 0.01 0.03" ITERS=2000 VAL_INTERVAL=250 BATCH_SIZE=8 EXPERIMENTS="A E" SEED=42 WORK_BASE=...
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
: "${VEGAS_ROOT:?Set VEGAS_ROOT to the Vegas data root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEED="${SEED:-42}"
WORK_BASE="${WORK_BASE:-/mnt/group/roof_solar/results/v2_lr_sweep}"
SPLIT_JSON="${SPLIT_JSON:-$VEGAS_ROOT/semi_splits.json}"
LRS="${LRS:-0.003 0.01 0.03}"
ITERS="${ITERS:-2000}"
VAL_INTERVAL="${VAL_INTERVAL:-250}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EXPERIMENTS="${EXPERIMENTS:-A E}"
for exp in $EXPERIMENTS; do
  case "$exp" in
    A) script=exp_A_supervised_fewshot.py; extra=(--split_json "$SPLIT_JSON") ;;
    E) script=exp_E_full_supervised.py; extra=() ;;
    *) echo "Unknown experiment $exp (use A and/or E)" >&2; exit 2 ;;
  esac
  for lr in $LRS; do
    run_dir="$WORK_BASE/exp_${exp}/lr_${lr}_bs${BATCH_SIZE}"
    if [[ -f "$run_dir/seed_$SEED/tuning/metrics_summary.json" ]]; then
      echo "Skip finished run: $run_dir"; continue
    fi
    mkdir -p "$run_dir"
    echo "=== Experiment $exp, lr=$lr, batch=$BATCH_SIZE, iters=$ITERS -> $run_dir"
    "$PYTHON_BIN" -u "$script" --vegas_root "$VEGAS_ROOT" --work_dir "$run_dir" --device tpu \
      --seed "$SEED" --batch_size "$BATCH_SIZE" --lr "$lr" --max_iters "$ITERS" \
      --val_interval "$VAL_INTERVAL" --tuning_run "${extra[@]}" 2>&1 | tee "$run_dir/console.log"
  done
done
"$PYTHON_BIN" summarize_tuning.py "$WORK_BASE"
