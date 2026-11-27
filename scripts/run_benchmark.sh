#!/usr/bin/env bash
# PRISNS on the six long-term forecasting benchmarks of the paper (Table II): input length 96, horizons 96 / 192 / 336 / 720,
# at most 100 epochs. One run per (dataset, horizon); outputs in experiments/prisns_<dataset>_sl96_pl<H>/ (metrics.json).
# usage (from the repository root, after bash scripts/download_benchmarks.sh):
#   bash scripts/run_benchmark.sh
#   DATASETS="ETTh1 Weather" PRED_LENS="96 336" DEVICE=cuda:1 bash scripts/run_benchmark.sh
cd "$(dirname "$0")/.." || exit 1
source scripts/common.sh
CFG=configs/model/prisns_benchmark.yaml
SEQ_LEN=${SEQ_LEN:-96}
PRED_LENS=${PRED_LENS:-"96 192 336 720"}
EPOCHS=${EPOCHS:-100}
#                     data yaml                  variables  extra settings
declare -A DS=([ETTh1]="configs/data/ett_h1.yaml 7"
               [ETTm1]="configs/data/ett_m1.yaml 7"
               [Exchange]="configs/data/exchange.yaml 8"
               [Weather]="configs/data/weather.yaml 21"
               [Electricity]="configs/data/electricity.yaml 321 --set dropout=0.1"
               [Traffic]="configs/data/traffic.yaml 862 --set dropout=0.1")
failed=()
for d in ${DATASETS:-ETTh1 ETTm1 Exchange Weather Electricity Traffic}; do
  [ -n "${DS[$d]:-}" ] || { echo "!!! unknown dataset $d"; failed+=("$d"); continue; }
  read -r data enc xs <<< "${DS[$d]}"
  for H in $PRED_LENS; do
    # shellcheck disable=SC2086
    run_one "$CFG" "$data" "$d" "$enc" "$SEQ_LEN" "$H" "$EPOCHS" $xs || failed+=("$d-$H")
  done
done
python tools/collect_metrics.py "$OUT_DIR"
[ ${#failed[@]} -eq 0 ] && echo "=== benchmarks: all runs done" || { echo "=== failed: ${failed[*]}"; exit 1; }
