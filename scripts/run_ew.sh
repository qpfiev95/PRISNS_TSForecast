#!/usr/bin/env bash
# PRISNS on the EW datasets of the paper (Table II), at most 50 epochs:
#   PRI             input 1024 -> horizons 128 / 256 / 512 / 1024, 2 -> 2 variables (I, Q)
#   PRI_transition  input 1024 -> horizons 128 / 256 / 512 / 1024, 2 -> 2 variables
#   PRI_LFM_PM      input   96 -> horizons 64 / 128 / 160,         2 -> 2 variables
#   IQ_PRI          input 1024 IQ samples -> PRI curve of 256 points, 2 -> 1 variable (configs/model/prisns_iq2pri.yaml)
# usage (from the repository root, after bash scripts/generate_ew_datasets.sh):
#   bash scripts/run_ew.sh
#   DATASETS="PRI_transition" PRED_LENS="512" DEVICE=cuda:1 bash scripts/run_ew.sh
cd "$(dirname "$0")/.." || exit 1
source scripts/common.sh
EPOCHS=${EPOCHS:-50}
failed=()
for d in ${DATASETS:-PRI PRI_transition PRI_LFM_PM IQ_PRI}; do
  case $d in
    PRI)            cfg=configs/model/prisns_ew.yaml;     data=configs/data/pri.yaml;            S=1024; HS=${PRED_LENS:-"128 256 512 1024"}; xs="" ;;
    PRI_transition) cfg=configs/model/prisns_ew.yaml;     data=configs/data/pri_transition.yaml; S=1024; HS=${PRED_LENS:-"128 256 512 1024"}; xs="" ;;
    PRI_LFM_PM)     cfg=configs/model/prisns_ew.yaml;     data=configs/data/pri_lfm_pm.yaml;     S=96;   HS=${PRED_LENS:-"64 128 160"};       xs="" ;;
    IQ_PRI)         cfg=configs/model/prisns_iq2pri.yaml; data=configs/data/iq_pri.yaml;         S=1024; HS=256;                              xs="--set output_channel=1" ;;
    *) echo "!!! unknown dataset $d"; failed+=("$d"); continue ;;
  esac
  for H in $HS; do
    # shellcheck disable=SC2086
    run_one "$cfg" "$data" "$d" 2 "$S" "$H" "$EPOCHS" $xs || failed+=("$d-$H")
  done
done
python tools/collect_metrics.py "$OUT_DIR"
[ ${#failed[@]} -eq 0 ] && echo "=== EW: all runs done" || { echo "=== failed: ${failed[*]}"; exit 1; }
