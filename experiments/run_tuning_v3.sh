#!/usr/bin/env bash
# v3.2 tuning: CA val and seed 42 only; tuning runs never read any CA test, CT or NY data.
# Order: PHASE=A (learning rate, foreground crop probability, supervised loss), then PHASE=E_GAP (A vs E gap: add 10%/5% labels or not)
#       then PHASE=B (Mean Teacher thresholds, EMA, lambda_u, ramp-up), then PHASE=C (SimCLR learning rate).
# Each phase ends with python analysis/summarize_tuning.py "$TUNE_ROOT"; pass the chosen values to run_formal_v3.sh as environment variables.
# Each tuning run takes 200 steps by default (TUNE_ITERS); formal training stays at 8000. Step-dependent settings scale with it:
# B's lambda_u ramp-up defaults to 1500 * TUNE_ITERS / 8000 (38 at 200 steps), C's SimCLR warm-up to 200 * TUNE_ITERS / 8000 (5).
# CA val is evaluated only at the last step by default (TUNE_VAL_INTERVAL = TUNE_ITERS) to save time.
# One TUNE_ROOT holds a single TUNE_ITERS; use a new TUNE_ROOT for a different step count.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PHASE="${PHASE:?set PHASE=A|E_GAP|B|C}"
export DATA_ROOT="${DATA_ROOT:-../data/processed}"
CA_ROOT="${CA_ROOT:-$DATA_ROOT/CA}"
SPLIT_JSON="${SPLIT_JSON:-$CA_ROOT/semi_splits.json}"
TUNE_ROOT="${TUNE_ROOT:-./work_dirs/tuning_v3.2}"
TUNE_ITERS="${TUNE_ITERS:-200}"
TUNE_VAL_INTERVAL="${TUNE_VAL_INTERVAL:-$TUNE_ITERS}"   # CA val every N steps (default: last step only)
FORMAL_ITERS=8000   # formal training steps, used to scale ramp-up and warm-up
SEED=42
# Candidate grids (editable; the number of tuning runs goes into the tuning log)
LR_GRID="${LR_GRID:-0.001 0.01}"
FG_GRID="${FG_GRID:-0.0 0.5}"
LOSS_GRID="${LOSS_GRID:-ce ce_dice}"
CONF_PV_GRID="${CONF_PV_GRID:-0.9 0.95}"
UW_GRID="${UW_GRID:-0.5 1.0}"
EMA_GRID="${EMA_GRID:-0.99}"
RAMP_GRID="${RAMP_GRID:-$(( (1500 * TUNE_ITERS + FORMAL_ITERS / 2) / FORMAL_ITERS ))}"
SIMCLR_LR_GRID="${SIMCLR_LR_GRID:-0.01 0.05}"
SIMCLR_WARMUP="${SIMCLR_WARMUP:-$(( (200 * TUNE_ITERS + FORMAL_ITERS / 2) / FORMAL_ITERS ))}"
(( SIMCLR_WARMUP >= 1 )) || SIMCLR_WARMUP=1
# Values chosen in earlier phases
LR="${LR:-0.001}"; FG_CROP_PROB="${FG_CROP_PROB:-0.0}"; LOSS_TYPE="${LOSS_TYPE:-ce}"
MOMENTUM="${MOMENTUM:-0.0}"   # SGD momentum of every tuned segmentation run (SimCLR keeps its own)
msfx=""; [[ "$MOMENTUM" =~ ^0*\.?0*$ ]] || msfx="_m${MOMENTUM}"   # run names carry a nonzero momentum
NORM_TYPE="${NORM_TYPE:-GN}"   # GN by default: BatchNorm running statistics break on the course TPU
[[ "$NORM_TYPE" == BN ]] || msfx="${msfx}_${NORM_TYPE}"           # run names carry a non-BN normalization
EMA_DECAY="${EMA_DECAY:-0.99}"; CONF_BG="${CONF_BG:-0.95}"
PSEUDO_ALERT_MIN="${PSEUDO_ALERT_MIN:-0.0001}"   # log warning only (Mean Teacher pseudo-label PV share)
NUM_WORKERS="${NUM_WORKERS:-8}"; EVAL_WORKERS="${EVAL_WORKERS:-2}"; TILE_BATCH="${TILE_BATCH:-8}"
CACHE_DIR="${CACHE_DIR:-}"; DEVICE="${DEVICE:-tpu}"
python check_processed_data.py --domains CA --ca_root "$CA_ROOT"
mkdir -p "$TUNE_ROOT/logs"
if [[ -f "$TUNE_ROOT/tune_iters.txt" ]]; then
  [[ "$(cat "$TUNE_ROOT/tune_iters.txt")" == "$TUNE_ITERS" ]] || {
    echo "$TUNE_ROOT was tuned with $(cat "$TUNE_ROOT/tune_iters.txt") steps, now $TUNE_ITERS steps: use a new TUNE_ROOT" >&2; exit 2; }
else
  old_iters="$(python -c "import json,pathlib,sys; v={json.load(open(f,encoding='utf-8')).get('max_iters') for f in pathlib.Path(sys.argv[1]).rglob('run_config.json')}; print(' '.join(map(str,sorted(v))))" "$TUNE_ROOT")"
  if [[ -n "$old_iters" && "$old_iters" != "$TUNE_ITERS" ]]; then
    echo "$TUNE_ROOT already holds tuning runs of $old_iters steps, now $TUNE_ITERS steps: use a new TUNE_ROOT" >&2; exit 2
  fi
  echo "$TUNE_ITERS" > "$TUNE_ROOT/tune_iters.txt"
fi
echo "Tuning: $TUNE_ITERS steps per run; CA val every $TUNE_VAL_INTERVAL steps; SGD momentum $MOMENTUM; norm $NORM_TYPE; B ramp-up candidates: $RAMP_GRID; C SimCLR warm-up: $SIMCLR_WARMUP steps"
speed=(--num_workers "$NUM_WORKERS" --eval_workers "$EVAL_WORKERS" --tile_batch "$TILE_BATCH")
[[ -n "$CACHE_DIR" ]] && speed+=(--cache_dir "$CACHE_DIR")
common=(--ca_root "$CA_ROOT" "${speed[@]}" --device "$DEVICE" --seed "$SEED" --split_json "$SPLIT_JSON"
        --max_iters "$TUNE_ITERS" --val_interval "$TUNE_VAL_INTERVAL" --momentum "$MOMENTUM" --norm_type "$NORM_TYPE" --tuning_run)
run() {  # run <tag> <work_dir> <script and args...>
  local tag="$1" wd="$2"; shift 2
  local out="$wd/seed_${SEED}/tuning"
  [[ "$1" == exp_C_* ]] && out="$out/finetune"
  if [[ -f "$out/metrics_summary.json" ]]; then echo "Skip $tag: already finished"; return 0; fi
  local resume=()
  [[ -f "$out/latest_model.pth" ]] && resume=(--resume "$out/latest_model.pth")
  echo "===== $tag $(date '+%F %T')" | tee -a "$TUNE_ROOT/logs/$tag.log"
  python -u "$@" --work_dir "$wd" ${resume[@]+"${resume[@]}"} 2>&1 | tee -a "$TUNE_ROOT/logs/$tag.log"
}
case "$PHASE" in
  A)
    for lr in $LR_GRID; do for fg in $FG_GRID; do for loss in $LOSS_GRID; do
      tag="A_lr${lr}_fg${fg}_${loss}${msfx}"
      run "$tag" "$TUNE_ROOT/tuning/A/$tag" exp_A_supervised_fewshot.py "${common[@]}" --lr "$lr" \
        --fg_crop_prob "$fg" --loss_type "$loss" --ema_decay "$EMA_DECAY"
    done; done; done ;;
  E_GAP)
    tag="E_lr${LR}_fg${FG_CROP_PROB}_${LOSS_TYPE}${msfx}"
    run "$tag" "$TUNE_ROOT/tuning/E/$tag" exp_E_full_supervised.py "${common[@]}" --lr "$LR" \
      --fg_crop_prob "$FG_CROP_PROB" --loss_type "$LOSS_TYPE" --ema_decay "$EMA_DECAY" ;;
  B)
    for pv in $CONF_PV_GRID; do for uw in $UW_GRID; do for ema in $EMA_GRID; do for ramp in $RAMP_GRID; do
      tag="B_pv${pv}_uw${uw}_ema${ema}_ramp${ramp}${msfx}"
      run "$tag" "$TUNE_ROOT/tuning/B/$tag" exp_B_ca_semisup.py "${common[@]}" --lr "$LR" \
        --fg_crop_prob "$FG_CROP_PROB" --loss_type "$LOSS_TYPE" --conf_thresh "$CONF_BG" --conf_thresh_pv "$pv" \
        --unsup_weight "$uw" --ema_decay "$ema" --rampup_iters "$ramp" --pseudo_alert_min_ratio "$PSEUDO_ALERT_MIN"
    done; done; done; done ;;
  C)
    for slr in $SIMCLR_LR_GRID; do
      tag="C_simclr${slr}${msfx}"
      out="$TUNE_ROOT/tuning/C/$tag/seed_${SEED}/tuning"
      if [[ -f "$out/finetune/metrics_summary.json" ]]; then echo "Skip $tag: already finished"; continue; fi
      args=(exp_C_simclr_pretrain_and_fewshot.py "${common[@]}" --lr "$LR" --fg_crop_prob "$FG_CROP_PROB"
            --loss_type "$LOSS_TYPE" --ema_decay "$EMA_DECAY" --simclr_lr "$slr" --simclr_iters "$TUNE_ITERS" --simclr_warmup_iters "$SIMCLR_WARMUP"
            --stage both --work_dir "$TUNE_ROOT/tuning/C/$tag")
      if [[ -f "$out/finetune/latest_model.pth" ]]; then
        args+=(--pretrained_encoder "$out/pretrain/simclr_encoder.pth" --resume "$out/finetune/latest_model.pth")
      elif [[ -f "$out/pretrain/simclr_encoder.pth" ]]; then args+=(--pretrained_encoder "$out/pretrain/simclr_encoder.pth")
      elif [[ -f "$out/pretrain/latest_pretrain.pth" ]]; then args+=(--resume "$out/pretrain/latest_pretrain.pth"); fi
      echo "===== $tag $(date '+%F %T')" | tee -a "$TUNE_ROOT/logs/$tag.log"
      python -u "${args[@]}" 2>&1 | tee -a "$TUNE_ROOT/logs/$tag.log"
    done ;;
  *) echo "Unknown PHASE=$PHASE" >&2; exit 2 ;;
esac
python analysis/summarize_tuning.py "$TUNE_ROOT"
