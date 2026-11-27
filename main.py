"""
PRISNS: training and testing of one run (one dataset, one input length, one horizon).

Train (the test split is evaluated at every new best validation epoch; the final metrics.json is the test result of the
checkpoint with the lowest validation error):

  python main.py --cfg_model configs/model/prisns_benchmark.yaml --cfg_data configs/data/ett_h1.yaml \
      --seq_len 96 --pred_len 336 --enc_in 7

Test a trained checkpoint on the test split (same lengths as in training):

  python main.py --mode test --cfg_model configs/model/prisns_benchmark.yaml --cfg_data configs/data/ett_h1.yaml \
      --seq_len 96 --pred_len 336 --enc_in 7 --weight_dir experiments/<run>/checkpoints/best_new.pt

Outputs in --store_dir (default experiments/<data_name>/<model_name>/<model_id>): checkpoints/, results.txt,
metrics.json (test MSE / MAE, parameters, FLOPs, latency), model.txt, the configs and the model code of the run.
"""
import argparse
import ast
import datetime
import importlib
import os
import shutil

import torch
import yaml

from tools.losses import CombinedLoss
from tools.metrics import ForecastMetrics
from utils.config import Config
from utils.misc import prepare_seed

ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_literal(v):
    """--set value: a python literal; true / false in any case are booleans; anything else stays a string."""
    v = v.strip()
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return ast.literal_eval(v)
    except (ValueError, SyntaxError):
        return v


def get_args():
    p = argparse.ArgumentParser(description="PRISNS training / testing")
    p.add_argument("--cfg_model", default=os.path.join(ROOT, "configs/model/prisns_benchmark.yaml"), help="model yaml")
    p.add_argument("--cfg_data", default=os.path.join(ROOT, "configs/data/ett_h1.yaml"), help="data yaml")
    p.add_argument("--seq_len", type=int, default=None, help="input length S_in")
    p.add_argument("--pred_len", type=int, default=None, help="forecast horizon S_out")
    p.add_argument("--enc_in", type=int, default=None, help="number of variables (input and output)")
    p.add_argument("--set", action="append", default=[], help="override a model key: --set key=value (repeatable)")
    p.add_argument("--mode", default="train", choices=["train", "test"])
    p.add_argument("--weight_dir", default=None, help="checkpoint (.pt) to resume (train) or to evaluate (test)")
    p.add_argument("--store_dir", default=None, help="output directory")
    p.add_argument("--model_id", default=None, help="run name (default: date and time)")
    p.add_argument("--seed", type=int, default=1995)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--optimizer", default="adam")
    p.add_argument("--update_lr", type=float, default=1e-4, help="learning rate")
    p.add_argument("--decay_rate", type=float, default=0.8, help="learning-rate decay factor")
    p.add_argument("--epochs_update_lr", type=int, default=8, help="decay the learning rate every this many epochs")
    p.add_argument("--epochs_update_lr_patience", type=int, default=0,
                   help="> 0: decay after this many epochs without a new best validation instead")
    p.add_argument("--epochs_update_lr_schedule", default=None, help="explicit decay epochs (unused by default)")
    return p.parse_args()


def main():
    opt = get_args()
    prepare_seed(opt.seed)

    # ------------------------------------------------------------------ configs and output directory
    cfg_data = Config(opt.cfg_data)
    cfg_model = Config(opt.cfg_model)
    overrides = {}
    if opt.seq_len is not None:
        overrides["seq_len"] = opt.seq_len
    if opt.pred_len is not None:
        overrides["pred_len"] = opt.pred_len
    if opt.enc_in is not None:
        overrides["input_channel"] = overrides["output_channel"] = opt.enc_in
    for kv in opt.set:
        k, v = kv.split("=", 1)
        overrides[k.strip()] = parse_literal(v)
    for k, v in overrides.items():
        setattr(cfg_model, k, v)
    if overrides:
        print(f"-------- Model-config overrides: {overrides}")
    if opt.weight_dir is not None:
        cfg_model.weight_dir = opt.weight_dir

    run_name = opt.model_id or datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    store_dir = opt.store_dir or os.path.join("experiments", cfg_data.data_name, cfg_model.model_name, run_name)
    os.makedirs(store_dir, exist_ok=True)
    shutil.copy(opt.cfg_data, store_dir)
    shutil.copy(opt.cfg_model, store_dir)
    if overrides:
        with open(os.path.join(store_dir, "cfg_overrides.yaml"), "w") as f:
            yaml.safe_dump(overrides, f)
    # the code of this run, next to its results
    shutil.copytree(os.path.join(ROOT, "models"), os.path.join(store_dir, "code_models"), dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(ROOT, "tools", "losses.py"), store_dir)

    # ------------------------------------------------------------------ model
    module = importlib.import_module(f"models.{cfg_model.model_name}")
    model = module.Model(configs=cfg_model, cfg_data=cfg_data)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"-------- Model: {cfg_model.model_name}, {num_params:,} parameters")
    device = torch.device(opt.device)
    model = model.to(device)
    with open(os.path.join(store_dir, "model.txt"), "w") as f:
        f.write(f"{model}\n\nNumber of parameters: {num_params}\n")
    with open(os.path.join(store_dir, "opt.txt"), "w") as f:
        f.write(str(opt))

    # ------------------------------------------------------------------ data
    if cfg_data.data_name == "pri":  # EW datasets (PRI, PRI-transition, PRI-LFM-PM, IQ-PRI)
        from data.pri_loader import build_pri_dataloaders
        loaders = build_pri_dataloaders(cfg_data, cfg_model, batch_size=opt.batch_size)
    else:  # long-term forecasting benchmarks (Time-Series-Library split protocol)
        from data.ts_loader import build_dataloaders_from_cfg
        loaders = build_dataloaders_from_cfg(cfg_path=opt.cfg_data, cfg_model=cfg_model, batch_size=opt.batch_size,
                                             num_workers=opt.num_workers, seed=opt.seed)

    # ------------------------------------------------------------------ training / testing
    from tools.train import build_optimizer, test_at_best_val, train

    if opt.mode == "train":
        optimizer = build_optimizer(model, cfg_model, opt)
        criterion = CombinedLoss(cfg_model.loss_names, cfg_model.weights, cfg_model)
        metrics = ForecastMetrics(getattr(cfg_model, "metrics", None))
        train(model=model, train_loader=loaders["train"], val_loader=loaders["val"], optimizer=optimizer,
              criterion=criterion, store_dir=store_dir, opt=opt, cfg_data=cfg_data, cfg_model=cfg_model,
              metrics=metrics, test_loader=loaders["test"], holdout_loader=loaders.get("holdout"))
    else:
        assert cfg_model.weight_dir not in (None, "None"), "--mode test needs --weight_dir (a checkpoint .pt)"
        params = torch.load(cfg_model.weight_dir, map_location=device, weights_only=False)
        model.load_state_dict(params["weight"], strict=True)
        model = model.to(device).eval()
        test_at_best_val(model, loaders["test"], device, store_dir, cfg_model, cfg_data, params.get("epoch"), opt)
    print(f"-------- Results in {store_dir} (metrics.json)")


if __name__ == "__main__":
    main()
