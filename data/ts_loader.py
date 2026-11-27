"""
Long-term forecasting benchmarks (configs/data/forecasting/*.yaml): ETT, weather, electricity, traffic, exchange CSVs,
the Time-Series-Library splits, windows as dicts {data, label, t0[, ctx, ctx_mask]} for tools/isac_ew_6g/train_mtl.py.
"""
import os
import random

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

from utils.config import Config

import torch
from torch.utils.data import Dataset, DataLoader

# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------

def set_global_seed(seed: int):
    """Set seeds for Python, NumPy, and PyTorch to improve reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------

class LongTermForecastDataset(Dataset):
    """
    Generic multivariate long-term forecasting dataset.

    - Chronological split. split_protocol (data cfg) tslib (default): the Time-Series-Library (TSLib) baseline
      split, per dataset, as in its data_loader.py:
        ETTh1 / ETTh2  (Dataset_ETT_hour)    12 / 4 / 4 months of hours, rows after month 20 unused
        ETTm1 / ETTm2  (Dataset_ETT_minute)  the same in 15-min steps
        other csv      (Dataset_Custom)      train int(0.7 n), test int(0.2 n), val the rest; target column moved last
      val / test windows start seq_len before their border (the first target is the first val / test step).
      legacy: the previous ratio split from the cfg (windows start at the border; not comparable to papers).
    - Sliding windows with seq_len lookback and pred_len targets.
    - Optional scaling with StandardScaler (fit on train only).
    - t0 (absolute row index of the window start: the CSPN phase) and, with the model's stat_context > 0, the
      stat_context rows before the window (ctx, ctx_mask; statistics only).
    """

    def __init__(self, cfg, cfg_model, split: str, scaler=None):
        """
        Args:
            cfg: Config-like object with attributes (root_path, file_name, freq, ...).
                 You are passing an instance of Config that exposes these as attributes.
            split: 'train' | 'val' | 'test' | 'holdout' (model cfg train_holdout > 0: the last part of the train
                   split, not trained on; TSv5 two-period selection).
            scaler: optional pre-fitted StandardScaler; if None and cfg.scale=True,
                    a new scaler is fitted on train split.
        """
        super().__init__()
        assert split in ["train", "val", "test", "holdout"]
        self.split = split
        self.cfg_model = cfg_model
        
        # --- basic config ---
        self.root_path = cfg.root_path
        self.data_path = cfg.file_name
        self.freq = cfg.freq
        self.features = cfg.feature_type  # 'M', 'S', 'MS'
        self.target = cfg.target
        self.scale = cfg.scale

        # seq_len / pred_len: the MODEL config is the single source (the model is built with its own values, so a
        # different pred_len in the data config gave labels of the wrong length); the data config's values are used
        # only when the model config has none
        seq_len = getattr(cfg_model, "seq_len", None) or cfg.seq_len
        pred_len = getattr(cfg_model, "pred_len", None) or cfg.pred_len
        for key, used in (("seq_len", seq_len), ("pred_len", pred_len)):
            if getattr(cfg, key, used) != used and split == "train":
                print(f"[ts_loader] {key}: using the model config's {used} (data config says {getattr(cfg, key)})")
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)

        self.train_ratio = float(cfg.train_ratio)
        self.val_ratio = float(cfg.val_ratio)
        self.test_ratio = float(cfg.test_ratio)

        # --- load csv ---
        file_path = os.path.join(self.root_path, self.data_path)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"CSV file not found: {file_path}")
        df_raw = pd.read_csv(file_path)

        # Assume there is a time column called 'date' or 'time'; adapt if needed
        time_col = cfg.time_col
        if time_col not in df_raw.columns:
            raise ValueError(f"Time column '{time_col}' not found in {file_path}")

        # --- dataset kind (TSLib data_loader.py class) ---
        self.split_protocol = getattr(cfg, "split_protocol", "tslib")
        assert self.split_protocol in ("tslib", "legacy"), f"unknown split_protocol={self.split_protocol}"
        name = os.path.basename(self.data_path).lower()
        self.kind = "ett_hour" if name.startswith("etth") else "ett_minute" if name.startswith("ettm") else "custom"

        # target/feature selection
        cols = list(df_raw.columns)
        cols.remove(time_col)
        if self.split_protocol == "tslib" and self.kind == "custom" and self.target in cols:
            cols.remove(self.target)  # TSLib Dataset_Custom: [date, other columns..., target]
            cols.append(self.target)

        if self.features == "M":
            # all features; target is one of them
            self.target_col = self.target
            feature_cols = cols
        elif self.features == "S":
            # only target as input
            self.target_col = self.target
            feature_cols = [self.target]
        elif self.features == "MS":
            # multi-variate input but one-dimensional target
            self.target_col = self.target
            feature_cols = cols
        else:
            raise ValueError(f"Unknown feature_type: {self.features}")

        self.data = df_raw[feature_cols].astype("float32")
        self.feature_cols = feature_cols

        # --- split indices (chronological) ---
        n = len(self.data)
        border1s, border2s = self.split_borders(n)
        self.fit_rows = (border1s["train"], border2s["train"])  # the scaler always uses the whole train split
        h = float(getattr(cfg_model, "train_holdout", 0) or 0)
        if h > 0:  # the last h of the train rows: the held-out windows' labels lie there; train windows end before
            cut = border1s["train"] + int(round((border2s["train"] - border1s["train"]) * (1.0 - h)))
            border1s["holdout"], border2s["holdout"] = cut - self.seq_len, border2s["train"]
            border2s["train"] = cut
        else:
            assert split != "holdout", "split 'holdout' needs the model config's train_holdout > 0"
        self.border1 = border1s[split]
        self.border2 = border2s[split]
        assert self.border2 - self.border1 - self.seq_len - self.pred_len + 1 > 0, \
            f"{split} split too short for seq_len={self.seq_len} + pred_len={self.pred_len}"

        # --- scaling ---
        self.scaler = scaler
        if self.scale:
            if self.split == "train":
                self.scaler = StandardScaler()
                self.scaler.fit(self.data.iloc[self.fit_rows[0]:self.fit_rows[1]])
            elif self.scaler is None:
                raise ValueError(
                    "For val/test with scaling, pass a fitted scaler from the train split."
                )
            data_scaled = self.scaler.transform(self.data)
            self.data = pd.DataFrame(data_scaled, columns=self.feature_cols)
        else:
            self.scaler = None

        self.data = self.data.values

    def split_borders(self, n):
        # (border1s, border2s) per split; train rows [border1, border2) also fit the scaler
        S = self.seq_len
        if self.split_protocol == "tslib" and self.kind != "custom":
            u = 30 * 24 * (4 if self.kind == "ett_minute" else 1)  # one month of steps (TSLib's constant)
            assert n >= 20 * u, f"{self.data_path}: {n} rows < the 20 months of the TSLib ETT split"
            return ({"train": 0, "val": 12 * u - S, "test": 16 * u - S},
                    {"train": 12 * u, "val": 16 * u, "test": 20 * u})
        if self.split_protocol == "tslib":
            n_train, n_test = int(n * 0.7), int(n * 0.2)  # TSLib Dataset_Custom constants (cfg ratios unused)
            if (self.train_ratio, self.test_ratio) != (0.7, 0.2):
                print(f"[ts_loader] split_protocol=tslib uses train 0.7 / test 0.2 (TSLib); cfg ratios "
                      f"{self.train_ratio} / {self.test_ratio} are ignored")
            n_val = n - n_train - n_test
            return ({"train": 0, "val": n_train - S, "test": n - n_test - S},
                    {"train": n_train, "val": n_train + n_val, "test": n})
        n_train, n_val = int(n * self.train_ratio), int(n * self.val_ratio)
        assert n - n_train - n_val > 0, "Check your train/val/test ratios."
        return ({"train": 0, "val": n_train, "test": n_train + n_val},
                {"train": n_train, "val": n_train + n_val, "test": n})

    def _context(self, s):
        """stat_context > 0 (model cfg; TSv4 CSPN statistics): the stat_context rows BEFORE the input window, for the
        statistics only (the network input stays seq_len). Rows before the start of the series are zero and masked
        (ctx_mask 0), so early training windows simply see less history. Val / test windows reach back into the
        previous split: past observations only, no label leakage."""
        Lc = int(getattr(self.cfg_model, "stat_context", 0) or 0)
        if Lc <= 0:
            return {}
        a = max(0, s - Lc)
        ctx = np.zeros((Lc, self.data.shape[1]), dtype="float32")
        msk = np.zeros(Lc, dtype="float32")
        if s > a:
            ctx[Lc - (s - a):] = self.data[a:s]
            msk[Lc - (s - a):] = 1.0
        return {"ctx": torch.from_numpy(ctx), "ctx_mask": torch.from_numpy(msk)}

    def __len__(self):
        return self.border2 - self.border1 - self.seq_len - self.pred_len + 1

    def __getitem__(self, idx):
        s = self.border1 + idx
        e = s + self.seq_len
        out = {"data": torch.from_numpy(self.data[s:e]).float(),
               "label": torch.from_numpy(self.data[e:e + self.pred_len]).float(),
               "t0": torch.tensor(s, dtype=torch.long)}
        out.update(self._context(s))
        return out


# ----------------------------------------------------------------------
# Dataloader builder
# ----------------------------------------------------------------------

def build_dataloaders_from_cfg(cfg_path, cfg_model, batch_size,num_workers,seed):
    """
    Build train/val/test dataloaders from your YAML config using Config class.
    Assumes dataset-related fields are flattened into cfg (root_path, file_name, etc.).
    """
    if seed is not None:
        set_global_seed(seed)
        g = torch.Generator()
        g.manual_seed(seed)
    else:
        g = None

    cfg_data = Config(cfg_path)      # your Config class
    ds_cfg = cfg_data                # LongTermForecastDataset reads attributes from this

    train_ds = LongTermForecastDataset(ds_cfg,cfg_model, split="train", scaler=None)
    scaler = train_ds.scaler

    val_ds = LongTermForecastDataset(ds_cfg,cfg_model, split="val", scaler=scaler)
    test_ds = LongTermForecastDataset(ds_cfg,cfg_model, split="test", scaler=scaler)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    out = {"train": train_loader, "val": val_loader, "test": test_loader}
    if float(getattr(cfg_model, "train_holdout", 0) or 0) > 0:  # TSv5 two-period selection
        hold_ds = LongTermForecastDataset(ds_cfg, cfg_model, split="holdout", scaler=scaler)
        out["holdout"] = DataLoader(hold_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                                    drop_last=False)
        print(f"[ts_loader] train_holdout: train windows {len(train_ds)}, held-out train windows {len(hold_ds)}")
    return out
