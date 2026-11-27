#!/usr/bin/env bash
# Test a trained run on the test split: reads the run's configs and lengths from its folder and evaluates
# checkpoints/best_new.pt (the checkpoint with the lowest validation error). Writes metrics.json in <run>/test/.
# usage (from the repository root):
#   bash scripts/test.sh experiments/prisns_ETTh1_sl96_pl336
#   CKPT=last.pt DEVICE=cpu bash scripts/test.sh experiments/prisns_ETTh1_sl96_pl336
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:?usage: bash scripts/test.sh <run directory>}
CKPT=${CKPT:-best_new.pt}
DEVICE=${DEVICE:-cuda:0}
python - "$RUN" "$CKPT" "$DEVICE" <<'EOF'
import glob, os, subprocess, sys, yaml
run, ckpt, device = sys.argv[1:4]
over = yaml.safe_load(open(os.path.join(run, "cfg_overrides.yaml"))) if os.path.exists(os.path.join(run, "cfg_overrides.yaml")) else {}
ymls = [p for p in glob.glob(os.path.join(run, "*.yaml")) if not p.endswith("cfg_overrides.yaml")]
model = [p for p in ymls if "model_name" in (yaml.safe_load(open(p)) or {})][0]
data = [p for p in ymls if p != model][0]
cmd = [sys.executable, "-u", "main.py", "--mode", "test", "--cfg_model", model, "--cfg_data", data,
       "--weight_dir", os.path.join(run, "checkpoints", ckpt), "--store_dir", os.path.join(run, "test"), "--device", device]
for k, v in over.items():
    if k == "seq_len": cmd += ["--seq_len", str(v)]
    elif k == "pred_len": cmd += ["--pred_len", str(v)]
    elif k == "input_channel": cmd += ["--enc_in", str(v)]
    elif k != "output_channel" or v != over.get("input_channel"): cmd += ["--set", f"{k}={v!r}" if isinstance(v, str) else f"{k}={v}"]
print(" ".join(cmd)); sys.exit(subprocess.call(cmd))
EOF
