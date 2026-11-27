#!/usr/bin/env bash
# Download the six long-term forecasting benchmarks (plain CSV files, about 250 MB in total) from the Hugging Face
# mirror of the Time-Series-Library datasets (https://huggingface.co/datasets/thuml/Time-Series-Library, CC BY 4.0)
# into ./datasets, the paths that configs/data/*.yaml expect:
#   datasets/ETT-small/ETTh1.csv  datasets/ETT-small/ETTm1.csv  datasets/exchange_rate/exchange_rate.csv
#   datasets/weather/weather.csv  datasets/electricity/electricity.csv  datasets/traffic/traffic.csv
# usage (from the repository root):  bash scripts/download_benchmarks.sh   [DATASETS="ETTh1 weather" to select]
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=${HF_BASE:-https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main}
declare -A FILES=(
  [ETTh1]="ETT-small/ETTh1.csv"
  [ETTm1]="ETT-small/ETTm1.csv"
  [Exchange]="exchange_rate/exchange_rate.csv"
  [Weather]="weather/weather.csv"
  [Electricity]="electricity/electricity.csv"
  [Traffic]="traffic/traffic.csv")
for name in ${DATASETS:-ETTh1 ETTm1 Exchange Weather Electricity Traffic}; do
  f=${FILES[$name]:?unknown dataset $name}
  out="datasets/$f"
  if [ -s "$out" ]; then echo "=== $name: $out exists"; continue; fi
  mkdir -p "$(dirname "$out")"
  echo "=== $name: $BASE/$f -> $out"
  if command -v wget >/dev/null; then wget -q --show-progress -O "$out" "$BASE/$f"; else curl -L --fail -o "$out" "$BASE/$f"; fi
done
echo "=== done. Alternatively, download the same files from the Google Drive / Baidu links of the Time-Series-Library"
echo "    README (https://github.com/thuml/Time-Series-Library) and place them as listed above."
