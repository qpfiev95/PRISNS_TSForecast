#!/usr/bin/env bash
# Generate the EW datasets of the paper with the simulators in data/ew (fixed seeds in the generator configs, so the
# records are reproducible). Output in ./datasets/ew, the paths that configs/data/{pri,pri_transition,iq_pri,pri_lfm_pm}.yaml expect:
#   PRI             data/ew/pri_lfm.py            6 PRI types x 3 SNRs (10/15/20 dB) x 4000 records of 2048 IQ samples
#                   -> datasets/ew/pri_lfm_v11/pri_lfm_v11.pkl                     (72 000 records)
#   PRI-transition  data/ew/ew_scenes_gen.py      9 mode-transition scenarios x 3 SNRs x 4000 records of 2048 IQ samples
#                   -> datasets/ew/pri_lfm_transition_v11/pri_lfm_transition_v11.pkl  (108 000 records; also read by IQ-PRI)
#   PRI-LFM-PM      data/ew/pri_lfm_cpm_build.py  24 classes x 3 SNRs x 2000 records of 256 IQ samples
#                   -> datasets/ew/pri_lfm_cpm_v11/pri_lfm_cpm_v11.pkl             (144 000 records)
# The pickles are large (several GB each for PRI and PRI-transition; ~1.8 GB for PRI-LFM-PM); generation takes hours on one CPU.
# usage (from the repository root):
#   bash scripts/generate_ew_datasets.sh                 all three
#   ONLY="pri transition" bash scripts/generate_ew_datasets.sh      a subset (pri | transition | lfm_pm)
#   NUM_SAMPLES=100 OUT=datasets/ew_small bash ...       a small copy for a quick test (records per class and SNR)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-datasets/ew}
N=${NUM_SAMPLES:-4000}               # PRI / PRI-transition: records per (class, SNR) of the paper
N_PM=${NUM_SAMPLES:-2000}            # PRI-LFM-PM: records per (class, SNR) of the paper
FIG=${FIG_DIR:-$OUT/figures}
mkdir -p "$FIG"
for part in ${ONLY:-pri transition lfm_pm}; do
  case $part in
    pri)
      python data/ew/pri_lfm.py --config data/ew/configs/pri_lfm_v11.yaml --out_dir "$OUT/pri_lfm_v11" \
        --filename pri_lfm_v11 --num_samples "$N" --fig "$FIG/pri_types.png" ;;
    transition)
      python data/ew/ew_scenes_gen.py --config data/ew/configs/pri_lfm_v11.yaml --scenes data/ew/configs/ew_scenes_2048.yaml \
        --out_dir "$OUT/pri_lfm_transition_v11" --filename pri_lfm_transition_v11 --num_samples "$N" --fig_dir "$FIG/transition" ;;
    lfm_pm)
      python data/ew/pri_lfm_cpm_build.py --config data/ew/configs/pri_lfm_cpm_v11.yaml --out_dir "$OUT/pri_lfm_cpm_v11" \
        --filename pri_lfm_cpm_v11 --num_samples "$N_PM" --fig "$FIG/pri_lfm_pm.png" ;;
    *) echo "unknown part $part (pri | transition | lfm_pm)"; exit 1 ;;
  esac
done
echo "=== EW datasets in $OUT"
