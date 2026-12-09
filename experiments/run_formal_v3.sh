#!/usr/bin/env bash
# v3.1 formal training: A, B, E, C, D, B-continued; F and B-BN (optional F-CT, F-NY) once CT/NY preprocessing is done.
# No test set is read during training. After all training is done and every setting is fixed, run run_final_eval_v3.sh once.
# Usage:
#   Smoke test (20 steps per stage, seed 42): SMOKE=1 bash run_formal_v3.sh
#   Formal: fix the settings on CA val with run_tuning_v3.sh first, then  LR=... FG_CROP_PROB=... bash run_formal_v3.sh
# After an interruption rerun the exact same command: finished runs are skipped, unfinished ones resume from the latest checkpoint (no data replay).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

export DATA_ROOT="${DATA_ROOT:-../data/processed}"
CA_ROOT="${CA_ROOT:-$DATA_ROOT/CA}"
CT_ROOT="${CT_ROOT:-$DATA_ROOT/CT}"
NY_ROOT="${NY_ROOT:-$DATA_ROOT/NY}"
BASE_SPLIT="${BASE_SPLIT:-$CA_ROOT/semi_splits.json}"
LABEL_RATIO="${LABEL_RATIO:-0.2}"   # 0.1 or 0.05 generates nested splits automatically

# Determined on CA val only (run_tuning_v3.sh) and shared by all groups
LR="${LR:-0.001}"
MOMENTUM="${MOMENTUM:-0.0}"   # SGD momentum (determined on CA val together with LR)
NORM_TYPE="${NORM_TYPE:-GN}"  # GN: BatchNorm running statistics turn negative on the course TPU (eval gives NaN); B-BN needs BN
FG_CROP_PROB="${FG_CROP_PROB:-0.0}"
LOSS_TYPE="${LOSS_TYPE:-ce}"
EMA_DECAY="${EMA_DECAY:-0.99}"
CONF_BG="${CONF_BG:-0.95}"
CONF_PV="${CONF_PV:-0.95}"
UNSUP_WEIGHT="${UNSUP_WEIGHT:-1.0}"
PSEUDO_ALERT_MIN="${PSEUDO_ALERT_MIN:-0.0001}"   # log warning only: PV share of valid pseudo-labels below this (CA train PV share is about 0.0008)
RAMPUP_B="${RAMPUP_B:-1500}"
RAMPUP_ADAPT="${RAMPUP_ADAPT:-1000}"
SIMCLR_LR="${SIMCLR_LR:-0.01}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAIN_ITERS="${MAIN_ITERS:-8000}"     # A, B, C fine-tuning, D, E
ADAPT_ITERS="${ADAPT_ITERS:-8000}"   # B-continued and F; must be identical
SIMCLR_ITERS="${SIMCLR_ITERS:-8000}"
VAL_INTERVAL="${VAL_INTERVAL:-400}"     # validate on CA val every 400 steps (20 times per 8000-step run)
BN_BATCHES="${BN_BATCHES:-200}"       # B-BN batches per target domain

# Speed options (results unchanged)
NUM_WORKERS="${NUM_WORKERS:-8}"       # DataLoader workers per training stream
EVAL_WORKERS="${EVAL_WORKERS:-2}"
TILE_BATCH="${TILE_BATCH:-8}"
LOG_INTERVAL="${LOG_INTERVAL:-20}"
CACHE_DIR="${CACHE_DIR:-}"            # e.g. $HOME/npy_cache on a local disk; about 75 MB per CA image
DEVICE="${DEVICE:-tpu}"

STAGES="${STAGES:-A B E C D BC F BBN}"
RUN_F_ABLATIONS="${RUN_F_ABLATIONS:-0}"
SMOKE="${SMOKE:-0}"
if [[ "$SMOKE" == 1 ]]; then
  MODE_DIR=smoke
  RUN_ROOT="${RUN_ROOT:-./work_dirs/smoke_v3.1_$(date -u +%Y%m%dT%H%M%SZ)}"
  SEEDS="${SEEDS:-42}"
  mode_flag=(--smoke_test)
else
  MODE_DIR=formal
  RUN_ROOT="${RUN_ROOT:-./work_dirs/formal_v3.1}"
  SEEDS="${SEEDS:-42 43 44}"
  mode_flag=()
fi
case "$RUN_ROOT" in
  *formal_v1*|*formal_v2*) echo "RUN_ROOT points to an old version directory; v3.1 must use a new directory" >&2; exit 2 ;;
esac
has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

python check_processed_data.py --domains CA --ca_root "$CA_ROOT"
mkdir -p "$RUN_ROOT/logs"

base_ratio="$(python -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8-sig'))['l_ratio'])" "$BASE_SPLIT")"
if python -c "import sys; sys.exit(0 if abs(float(sys.argv[1])-float(sys.argv[2]))<1e-12 else 1)" "$LABEL_RATIO" "$base_ratio"; then
  SPLIT_JSON="$RUN_ROOT/semi_splits.json"
  [[ -f "$SPLIT_JSON" ]] || cp "$BASE_SPLIT" "$SPLIT_JSON"
  cmp -s "$BASE_SPLIT" "$SPLIT_JSON" || { echo "$SPLIT_JSON differs from $BASE_SPLIT" >&2; exit 2; }
else
  SPLIT_JSON="$RUN_ROOT/semi_splits_ratio${LABEL_RATIO}.json"
  python make_nested_splits.py --ca_root "$CA_ROOT" --base_split "$BASE_SPLIT" --ratio "$LABEL_RATIO" --output "$SPLIT_JSON"
fi

SETTINGS="SMOKE=$SMOKE|SEEDS=$SEEDS|LABEL_RATIO=$LABEL_RATIO|LR=$LR|FG=$FG_CROP_PROB|LOSS=$LOSS_TYPE|EMA=$EMA_DECAY|CONF=$CONF_BG/$CONF_PV|UW=$UNSUP_WEIGHT|RAMP=$RAMPUP_B/$RAMPUP_ADAPT|SIMCLR_LR=$SIMCLR_LR|BS=$BATCH_SIZE|ITERS=$MAIN_ITERS/$ADAPT_ITERS/$SIMCLR_ITERS|VAL=$VAL_INTERVAL|BN=$BN_BATCHES|DEVICE=$DEVICE"
[[ "$MOMENTUM" =~ ^0*\.?0*$ ]] || SETTINGS="$SETTINGS|MOM=$MOMENTUM"
SETTINGS="$SETTINGS|NORM=$NORM_TYPE"
lock() { python lock_run.py --work_dir "$RUN_ROOT" --ca_root "$CA_ROOT" --ct_root "$CT_ROOT" --ny_root "$NY_ROOT" \
           --settings "$SETTINGS" --split_json "$SPLIT_JSON" --domains "$@"; }
lock CA
python analysis/array_size_bins.py --ca_root "$CA_ROOT" --output "$RUN_ROOT/array_size_bins.json"
[[ -f "$RUN_ROOT/environment.txt" ]] || python -m pip freeze > "$RUN_ROOT/environment.txt"
printf '%s %s\n' "$(date '+%F %T')" "$SETTINGS" >> "$RUN_ROOT/run_settings.log"

data=(--ca_root "$CA_ROOT" --ct_root "$CT_ROOT" --ny_root "$NY_ROOT")
speed=(--num_workers "$NUM_WORKERS" --eval_workers "$EVAL_WORKERS" --tile_batch "$TILE_BATCH")
[[ -n "$CACHE_DIR" ]] && speed+=(--cache_dir "$CACHE_DIR")
common=("${data[@]}" "${speed[@]}" --device "$DEVICE" --batch_size "$BATCH_SIZE" --img_size 512 --base_channels 64
        --split_json "$SPLIT_JSON" --label_ratio "$LABEL_RATIO" --norm_type "$NORM_TYPE" ${mode_flag[@]+"${mode_flag[@]}"})
train=(--lr "$LR" --momentum "$MOMENTUM" --val_interval "$VAL_INTERVAL" --log_interval "$LOG_INTERVAL" --ema_decay "$EMA_DECAY"
       --fg_crop_prob "$FG_CROP_PROB" --loss_type "$LOSS_TYPE")
mt=(--conf_thresh "$CONF_BG" --conf_thresh_pv "$CONF_PV" --unsup_weight "$UNSUP_WEIGHT"
    --pseudo_alert_min_ratio "$PSEUDO_ALERT_MIN")

launch() {
  local name="$1"; shift
  echo "===== $name started $(date '+%F %T')" | tee -a "$RUN_ROOT/logs/${name}.log"
  /usr/bin/time -p python -u "$@" 2>&1 | tee -a "$RUN_ROOT/logs/${name}.log"
}
run_std() {  # run_std <name> <output dir> <script and args...>
  local name="$1" out="$2"; shift 2
  if [[ -f "$out/metrics_summary.json" ]]; then echo "Skip $name: already finished"; return 0; fi
  if [[ -f "$out/latest_model.pth" ]]; then launch "$name" "$@" --resume "$out/latest_model.pth"; else launch "$name" "$@"; fi
}
targets_ready() {
  python check_processed_data.py --domains CT NY --ct_root "$CT_ROOT" --ny_root "$NY_ROOT" > /dev/null 2>&1
}

for seed in $SEEDS; do
  s=(--seed "$seed")
  sd="seed_${seed}/${MODE_DIR}"
  has_stage A && run_std "A_${seed}" "$RUN_ROOT/exp_A/$sd" exp_A_supervised_fewshot.py \
    "${common[@]}" "${train[@]}" "${s[@]}" --max_iters "$MAIN_ITERS" --work_dir "$RUN_ROOT/exp_A"
  has_stage B && run_std "B_${seed}" "$RUN_ROOT/exp_B/$sd" exp_B_ca_semisup.py \
    "${common[@]}" "${train[@]}" "${mt[@]}" "${s[@]}" --rampup_iters "$RAMPUP_B" --max_iters "$MAIN_ITERS" \
    --work_dir "$RUN_ROOT/exp_B"
  has_stage E && run_std "E_${seed}" "$RUN_ROOT/exp_E/$sd" exp_E_full_supervised.py \
    "${common[@]}" "${train[@]}" "${s[@]}" --max_iters "$MAIN_ITERS" --work_dir "$RUN_ROOT/exp_E"

  c_out="$RUN_ROOT/exp_C/$sd"
  encoder="$c_out/pretrain/simclr_encoder.pth"
  if has_stage C; then
    c_cmd=(exp_C_simclr_pretrain_and_fewshot.py "${common[@]}" "${train[@]}" "${s[@]}" --max_iters "$MAIN_ITERS"
           --simclr_iters "$SIMCLR_ITERS" --simclr_lr "$SIMCLR_LR" --stage both --work_dir "$RUN_ROOT/exp_C")
    if [[ -f "$c_out/finetune/metrics_summary.json" ]]; then echo "Skip C_${seed}: already finished"
    elif [[ -f "$c_out/finetune/latest_model.pth" ]]; then
      launch "C_${seed}" "${c_cmd[@]}" --pretrained_encoder "$encoder" --resume "$c_out/finetune/latest_model.pth"
    elif [[ -f "$encoder" ]]; then launch "C_${seed}" "${c_cmd[@]}" --pretrained_encoder "$encoder"
    elif [[ -f "$c_out/pretrain/latest_pretrain.pth" ]]; then
      launch "C_${seed}" "${c_cmd[@]}" --resume "$c_out/pretrain/latest_pretrain.pth"
    else launch "C_${seed}" "${c_cmd[@]}"; fi
  fi
  has_stage D && run_std "D_${seed}" "$RUN_ROOT/exp_D/$sd" exp_D_simclr_semisup.py \
    "${common[@]}" "${train[@]}" "${mt[@]}" "${s[@]}" --rampup_iters "$RAMPUP_B" --max_iters "$MAIN_ITERS" \
    --pretrained_encoder "$encoder" --work_dir "$RUN_ROOT/exp_D"

  b_ckpt="$RUN_ROOT/exp_B/$sd/best_model.pth"
  has_stage BC && run_std "B_continued_${seed}" "$RUN_ROOT/exp_B_continued/$sd" exp_B_continued_control.py \
    "${common[@]}" "${train[@]}" "${mt[@]}" "${s[@]}" --rampup_iters "$RAMPUP_ADAPT" --max_iters "$ADAPT_ITERS" \
    --init_checkpoint "$b_ckpt" --work_dir "$RUN_ROOT/exp_B_continued"

  if has_stage F || has_stage BBN; then
    if ! targets_ready; then
      echo "CT/NY preprocessing not finished: skipping F and B-BN (rerun the same command afterwards to continue)"
      continue
    fi
    lock CT NY
    f_common=("${common[@]}" "${train[@]}" "${mt[@]}" "${s[@]}" --rampup_iters "$RAMPUP_ADAPT" --max_iters "$ADAPT_ITERS"
              --init_checkpoint "$b_ckpt" --b_continued_work_dir "$RUN_ROOT/exp_B_continued/$sd")
    has_stage F && run_std "F_${seed}" "$RUN_ROOT/exp_F/$sd" exp_F_ct_ny_uda.py "${f_common[@]}" \
      --target_domains CT,NY --work_dir "$RUN_ROOT/exp_F"
    if has_stage F && [[ "$RUN_F_ABLATIONS" == 1 ]]; then
      for dom in CT NY; do
        run_std "F_${dom}_${seed}" "$RUN_ROOT/exp_F_${dom}/$sd" exp_F_ct_ny_uda.py "${f_common[@]}" \
          --target_domains "$dom" --work_dir "$RUN_ROOT/exp_F_${dom}"
      done
    fi
    if has_stage BBN && [[ "$NORM_TYPE" != BN ]]; then
      echo "Skip B_BN_${seed}: B-BN re-estimates BatchNorm statistics and needs NORM_TYPE=BN"
    elif has_stage BBN; then
      if [[ -f "$RUN_ROOT/exp_B_BN/$sd/metrics_summary.json" ]]; then echo "Skip B_BN_${seed}: already finished"
      else
        launch "B_BN_${seed}" exp_B_bn_adapt.py "${common[@]}" "${s[@]}" --init_checkpoint "$b_ckpt" \
          --bn_batches_per_domain "$BN_BATCHES" --work_dir "$RUN_ROOT/exp_B_BN"
      fi
    fi
  fi
done
echo "Training finished: $RUN_ROOT. Once every setting is fixed, run: RUN_ROOT=$RUN_ROOT bash run_final_eval_v3.sh"
