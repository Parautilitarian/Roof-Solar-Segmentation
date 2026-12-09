#!/usr/bin/env bash
# v3.1 final evaluation: run once after all training is done and every setting is fixed. Evaluates CA test, CT test and NY test together.
# Re-entrant: models already evaluated with an unchanged checkpoint are skipped; changed test data stops the run.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export DATA_ROOT="${DATA_ROOT:-../data/processed}"
CA_ROOT="${CA_ROOT:-$DATA_ROOT/CA}"
CT_ROOT="${CT_ROOT:-$DATA_ROOT/CT}"
NY_ROOT="${NY_ROOT:-$DATA_ROOT/NY}"
RUN_ROOT="${RUN_ROOT:-./work_dirs/formal_v3.1}"
DEVICE="${DEVICE:-tpu}"
TILE_BATCH="${TILE_BATCH:-8}"
EVAL_WORKERS="${EVAL_WORKERS:-2}"
CACHE_DIR="${CACHE_DIR:-}"
INCLUDE_AUX="${INCLUDE_AUX:-0}"
python check_processed_data.py --domains CA CT NY --ca_root "$CA_ROOT" --ct_root "$CT_ROOT" --ny_root "$NY_ROOT"
extra=()
[[ -n "$CACHE_DIR" ]] && extra+=(--cache_dir "$CACHE_DIR")
[[ "$INCLUDE_AUX" == 1 ]] && extra+=(--include_aux)
python -u evaluate_final.py --run_root "$RUN_ROOT" --ca_root "$CA_ROOT" --ct_root "$CT_ROOT" --ny_root "$NY_ROOT" \
  --device "$DEVICE" --tile_batch "$TILE_BATCH" --eval_workers "$EVAL_WORKERS" ${extra[@]+"${extra[@]}"} 2>&1 \
  | tee -a "$RUN_ROOT/logs/final_eval.log"
python analysis/compute_statistics.py "$RUN_ROOT" --ca_root "$CA_ROOT" --ct_root "$CT_ROOT" --ny_root "$NY_ROOT"
