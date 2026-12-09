#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${VEGAS_ROOT:?Set VEGAS_ROOT}"
: "${NC_ROOT:?Set NC_ROOT}"
: "${B_CKPT:?Set B_CKPT to B best_model.pth}"
WORK_BASE="${WORK_BASE:-/mnt/group/roof_solar/work_dirs}"
SEED="${SEED:-42}"
BASE_CHANNELS="${BASE_CHANNELS:-64}"
SPLIT_JSON="${SPLIT_JSON:-$VEGAS_ROOT/semi_splits.json}"
python -m compileall -q common exp_F_nc_uda.py
python check_environment.py --device tpu
python check_rng_checkpoint.py
mkdir -p "$WORK_BASE"
RUN_DIR=$(mktemp -d "$WORK_BASE/exp_F_smoke_XXXXXXXX")
printf 'Run directory: %s\n' "$RUN_DIR"
python -u exp_F_nc_uda.py --vegas_root "$VEGAS_ROOT" --nc_root "$NC_ROOT" --split_json "$SPLIT_JSON" --init_checkpoint "$B_CKPT" --work_dir "$RUN_DIR" --device tpu --seed "$SEED" --base_channels "$BASE_CHANNELS" --batch_size 2 --img_size 512 --xla_graph_mode staged --smoke_test 2>&1 | tee "$RUN_DIR/console.log"
printf 'Smoke completed. Inspect: %s/seed_%s/smoke\n' "$RUN_DIR" "$SEED"
