#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
experiment="${1:-}"
if [[ "$experiment" != D && "$experiment" != E ]]; then
  echo 'Usage: bash run_smoke.sh D|E' >&2
  exit 2
fi
: "${VEGAS_ROOT:?Set VEGAS_ROOT to extracted Vegas data root}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SEED="${SEED:-42}"
BASE_CHANNELS="${BASE_CHANNELS:-64}"
WORK_BASE="${WORK_BASE:-/mnt/group/roof_solar/work_dirs}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)_$$}"
run_dir="$WORK_BASE/DE_smoke_$RUN_TAG/exp_$experiment"
extra=()
if [[ "$experiment" == D ]]; then
  : "${ENCODER:?Set ENCODER to existing C simclr_encoder.pth}"
  [[ -f "$ENCODER" ]] || { echo "Encoder not found: $ENCODER" >&2; exit 2; }
  script=exp_D_simclr_semisup.py
  extra=(--pretrained_encoder "$ENCODER" --split_json "${SPLIT_JSON:-$VEGAS_ROOT/semi_splits.json}")
else
  script=exp_E_full_supervised.py
fi
mkdir -p "$run_dir"
echo "Output: $run_dir"
"$PYTHON_BIN" -u "$script" --vegas_root "$VEGAS_ROOT" --work_dir "$run_dir" --device tpu --seed "$SEED" --base_channels "$BASE_CHANNELS" --batch_size 2 --img_size 512 --xla_graph_mode staged --smoke_test "${extra[@]}" 2>&1 | tee "$run_dir/console.log"
echo "Smoke completed: $run_dir/seed_$SEED/smoke"
