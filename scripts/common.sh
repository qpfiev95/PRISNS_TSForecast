#!/usr/bin/env bash
# Shared settings of the run scripts (sourced). Every variable can be set from the shell, e.g.
#   DEVICE=cuda:1 EPOCHS=10 PRED_LENS="96" bash scripts/run_benchmark.sh
# Training protocol of the paper: Adam, learning rate 1e-4 multiplied by 0.8 every 8 epochs, batch size 64, early stopping
# after 20 epochs without a new best validation MAE (model config), seed 1995; the test result is that of the checkpoint
# with the lowest validation MAE.
set -o pipefail
DEVICE=${DEVICE:-cuda:0}
SEED=${SEED:-1995}
BATCH_SIZE=${BATCH_SIZE:-64}
LR=${LR:-0.0001}
OUT_DIR=${OUT_DIR:-experiments}
LOG_DIR=${LOG_DIR:-$OUT_DIR/logs}
EXTRA=${EXTRA:-}                          # additional main.py arguments, e.g. "--set dropout=0.1"

# run_one <model yaml> <data yaml> <tag> <enc_in> <seq_len> <pred_len> <epochs> [main.py arguments ...]
run_one() {
  local cfg=$1 data=$2 tag=$3 enc=$4 sl=$5 pl=$6 ep=$7; shift 7
  local id="prisns_${tag}_sl${sl}_pl${pl}"
  mkdir -p "$LOG_DIR"
  echo "=== $(date '+%F %T')  $id  ($DEVICE)"
  # shellcheck disable=SC2086
  python -u main.py --mode train --cfg_model "$cfg" --cfg_data "$data" --seq_len "$sl" --pred_len "$pl" --enc_in "$enc" \
    --model_id "$id" --store_dir "$OUT_DIR/$id" --batch_size "$BATCH_SIZE" --epochs "$ep" --update_lr "$LR" \
    --seed "$SEED" --device "$DEVICE" "$@" $EXTRA 2>&1 | tee "$LOG_DIR/$id.log"
}
