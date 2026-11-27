"""Smoke test of the installation (CPU, about a minute, no dataset needed): a synthetic multivariate CSV is written to
a temporary folder, PRISNS is trained for one epoch on it through main.py (benchmark config), the checkpoint is
tested with --mode test, and the EW model (prisns_ew) is checked with one forward / backward pass on random IQ records.

    python tests/smoke_test.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def synthetic_csv(path, n=3000, c=5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    cols = {"date": pd.date_range("2020-01-01", periods=n, freq="h").astype(str)}
    for k in range(c - 1):
        cols[f"v{k}"] = np.sin(2 * np.pi * t / 24 + k) * (1 + 0.3 * k) + 0.1 * rng.standard_normal(n).cumsum() * 0.1
    cols["OT"] = 0.5 * np.sin(2 * np.pi * t / 168) + 0.1 * rng.standard_normal(n)
    pd.DataFrame(cols).to_csv(path, index=False)


def run(cmd):
    print("$", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    assert r.returncode == 0, f"failed: {cmd}"


def main():
    tmp = Path(tempfile.mkdtemp(prefix="prisns_smoke_"))
    synthetic_csv(tmp / "synthetic.csv")
    data = yaml.safe_load((ROOT / "configs/data/exchange.yaml").read_text())
    data.update(data_name="synthetic_ts_benchmark", root_path=str(tmp), file_name="synthetic.csv")
    (tmp / "synthetic.yaml").write_text(yaml.safe_dump(data))
    common = ["--cfg_model", "configs/model/prisns_benchmark.yaml", "--cfg_data", str(tmp / "synthetic.yaml"),
              "--seq_len", "96", "--pred_len", "48", "--enc_in", "5", "--device", "cpu", "--num_workers", "0"]
    run([sys.executable, "main.py", *common, "--epochs", "1", "--store_dir", str(tmp / "run")])
    m = json.loads((tmp / "run/metrics.json").read_text())
    print(f"train run: test MSE {m['test_mse']:.4f} | MAE {m['test_mae']:.4f} | params {m.get('params')}")
    ckpt = tmp / "run/checkpoints/best_new.pt"
    if not ckpt.exists():
        ckpt = tmp / "run/checkpoints/init.pt"
    run([sys.executable, "main.py", *common, "--mode", "test", "--weight_dir", str(ckpt), "--store_dir", str(tmp / "test")])
    assert (tmp / "test/metrics.json").exists()

    # EW model: one forward / backward pass on random IQ records (2 variables, input 256, horizon 64)
    from models import prisns_ew
    from utils.config import Config
    cfg = Config(ROOT / "configs/model/prisns_ew.yaml", seq_len=256, pred_len=64, input_channel=2, output_channel=2)
    model = prisns_ew.Model(configs=cfg, cfg_data=Config(ROOT / "configs/data/pri.yaml"))
    x, y = torch.randn(4, 256, 2), torch.randn(4, 64, 2)
    out, others = model(x, others={"data_fc": x, "label_fc": y, "inference": False, "lr_mode": "train", "epoch": 0,
                                   "t0": None, "ctx": None, "ctx_mask": None})
    assert others["pred_fc"].shape == y.shape, others["pred_fc"].shape
    loss = others.get("model_loss")
    loss = loss if loss is not None else (others["pred_fc"] - y).abs().mean()
    loss.backward()
    print(f"EW model: {sum(p.numel() for p in model.parameters()):,} parameters, forecast {tuple(others['pred_fc'].shape)}")
    print(f"smoke test passed (outputs in {tmp})")


if __name__ == "__main__":
    main()
