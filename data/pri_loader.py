"""
EW PRI datasets (generators: data/ew; dataset notes: test/datasets_ew.md, test/challenges.md, test/iq2pri.md) in the
form TSv4 / train_mtl.py consume: every sample gives "data" (B x S x C input) and "label" (B x H x C_out target).

  task iq_forecast   the IQ record split in time: data = iq[0, S), label = iq[S, S + H)  (S, H = the MODEL's seq_len /
                     pred_len; pri.yaml, pri_transition.yaml, pri_transition_2048.yaml)
  task iq2pri        IQ -> PRI curve on the SAME time axis (not a forecast): data = iq (S = seq_len samples),
                     label = the emitter PRI as a pri_curve_len x 1 curve, record-normalized (iq_2_pri*.yaml)

Also returned: "cls" (class: PRI type or transition scenario), "snr", for transitions start_type / end_type /
change_idx; iq2pri: pri_scale (us per target unit), fs. Split: stratified per (class, SNR), the data config's
train_ratio / val_ratio / test_ratio / split_seed (70 / 15 / 15, seed 317) -- the split of every earlier EW run.
Pickle layouts
  pri_lfm v0 / v1    {(pri_type, snr): [sample, ...]}
  transition v0      {(scenario, start_type, end_type, snr): [sample, ...]}
  transition v1      {"mode_names": [...], "data": {(scenario, start_type, end_type, snr): [...]}}
"""
import pickle
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def stratified_split3(labels, snrs, ratios=(0.7, 0.15, 0.15), seed=317):
    """Train / val / test indices, stratified per (class, SNR): each group is shuffled (seeded) and cut into
    round(n r_train) / round(n r_val) / the rest, so every split has every (class, SNR) cell in proportion."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for idx, (m, s) in enumerate(zip(labels, snrs)):
        groups[(int(m), float(s))].append(idx)
    out = ([], [], [])
    for key in sorted(groups):
        idxs = groups[key]
        rng.shuffle(idxs)
        n_tr, n_va = int(round(len(idxs) * ratios[0])), int(round(len(idxs) * ratios[1]))
        out[0].extend(idxs[:n_tr])
        out[1].extend(idxs[n_tr:n_tr + n_va])
        out[2].extend(idxs[n_tr + n_va:])
    return out


_PKL_CACHE = {}  # data_path -> unpickled object (read-only after loading)


def _flag(v):
    """Config switch -> bool; strings such as "False" / "false" / "0" / "no" / "none" are False (bool("False") is True)."""
    if isinstance(v, str):
        return v.strip().lower() not in ("", "false", "0", "no", "none", "off")
    return bool(v)


class PRIDataset(Dataset):
    """cfg_data keys: task (iq_forecast | iq2pri), data_path, seq_len (IQ samples kept after iq_decimate), iq_decimate
    (int, or auto = record length / seq_len), iq_norm (none | power), iq_amp (append |IQ| as a channel), split ratios;
    iq2pri: pri_target (pri_curve | pri_true | pri_observed), pri_curve_len, pri_curve_mode (step | linear), pri_len,
    pri_unit (samples | us), pri_norm (none | record | log_record)."""

    def __init__(self, split="train", cfg_model=None, cfg_data=None):
        self.data_path = Path(cfg_data.data_path)
        self.split = split
        self.task = getattr(cfg_data, "task", "iq_forecast")
        assert self.task in ("iq_forecast", "iq2pri"), f"task={self.task}: iq_forecast | iq2pri"
        self.seq_len = int(getattr(cfg_data, "seq_len", 1024))
        self.iq_decimate = getattr(cfg_data, "iq_decimate", 1) or 1
        self.iq_norm = getattr(cfg_data, "iq_norm", "none")
        self.iq_amp = _flag(getattr(cfg_data, "iq_amp", False))
        self.pri_target = getattr(cfg_data, "pri_target", "pri_curve")
        self.pri_unit = getattr(cfg_data, "pri_unit", "samples")
        self.pri_norm = getattr(cfg_data, "pri_norm", "record")
        self.pri_len = int(getattr(cfg_data, "pri_len", 32))
        self.pri_curve_len = getattr(cfg_data, "pri_curve_len", None)
        self.pri_curve_mode = getattr(cfg_data, "pri_curve_mode", "step")
        assert self.pri_target in ("pri_true", "pri_observed", "pri_curve") and self.pri_unit in ("samples", "us") \
            and self.pri_norm in ("none", "record", "log_record") and self.pri_curve_mode in ("step", "linear")
        # the model's lengths: iq_forecast window [0, S) -> [S, S + H); iq2pri checks S = the IQ length, H = curve length
        self.S, self.H = int(cfg_model.seq_len), int(cfg_model.pred_len)

        r_va, r_te = float(getattr(cfg_data, "val_ratio", 0.15)), float(getattr(cfg_data, "test_ratio", 0.15))
        r_tr = float(getattr(cfg_data, "train_ratio", 1.0 - r_va - r_te))
        assert abs(r_tr + r_va + r_te - 1.0) < 1e-6, f"train / val / test ratios {r_tr} / {r_va} / {r_te} must sum to 1"
        self.split_ratios, self.seed = (r_tr, r_va, r_te), int(getattr(cfg_data, "split_seed", 317))
        self._load_pkl()
        n_rec = len(self.data[self.samples[0][0]][self.samples[0][1]]["iq"])
        if str(self.iq_decimate).lower() == "auto":
            assert n_rec % self.seq_len == 0, f"iq_decimate auto: record length {n_rec} is not a multiple of seq_len {self.seq_len}"
            self.iq_decimate = n_rec // self.seq_len
        self.iq_decimate = int(self.iq_decimate)
        assert n_rec // self.iq_decimate >= self.seq_len, \
            f"record {n_rec} samples / iq_decimate {self.iq_decimate} < seq_len {self.seq_len}: set iq_decimate auto"
        if self.task == "iq_forecast":
            assert self.S + self.H <= self.seq_len, \
                f"iq_forecast: model seq_len {self.S} + pred_len {self.H} > the {self.seq_len} IQ samples of a record"
        else:
            assert self.S == self.seq_len, f"iq2pri: model seq_len {self.S} != the data seq_len {self.seq_len} (whole record)"
            assert self.H == int(self.pri_curve_len or self.seq_len), \
                f"iq2pri: model pred_len {self.H} != pri_curve_len {self.pri_curve_len}"
        tr, va, te = stratified_split3([s[2] for s in self.samples], [s[3] for s in self.samples],
                                       self.split_ratios, self.seed)
        self.indices = {"train": tr, "val": va, "test": te}[split]
        assert self.indices, f"empty {split} split (ratios {self.split_ratios}, {len(self.samples)} samples)"
        print(f"{self.data_path.name} {split}: {len(self.indices)}/{len(self.samples)} samples "
              f"(split {r_tr:.2f} / {r_va:.2f} / {r_te:.2f}, seed {self.seed}), task={self.task}")
        if split == "train":
            print(f"  iq: record {n_rec} samples / iq_decimate {self.iq_decimate} -> {self.seq_len} kept | iq_norm "
                  f"{self.iq_norm} | iq_amp {self.iq_amp} -> {2 + int(self.iq_amp)} channels | model S {self.S}, H {self.H}")

    def _load_pkl(self):
        # one load per file and process (the three splits share it)
        key = str(self.data_path.resolve())
        if key not in _PKL_CACHE:
            with open(self.data_path, "rb") as f:
                _PKL_CACHE[key] = pickle.load(f, encoding="latin1")
        raw = _PKL_CACHE[key]
        self.mode_names = raw.get("mode_names") if isinstance(raw, dict) and "data" in raw else None
        self.data = raw["data"] if self.mode_names is not None else raw
        keys = list(self.data.keys())
        self.is_transition = len(keys[0]) == 4
        names = sorted({k[0] for k in keys})  # pri_type (pri_lfm) or scenario (transition)
        self.class_names, self.cls_to_idx = names, {n: i for i, n in enumerate(names)}
        if self.is_transition:
            types = sorted({t for k in keys for t in (k[1], k[2])})
            self.type_to_idx = {t: i for i, t in enumerate(types)}
        self.samples = []  # (key, position, class, snr)
        for key, batch in self.data.items():
            self.samples.extend((key, i, self.cls_to_idx[key[0]], key[-1]) for i in range(len(batch)))
        print(f"PKL: {len(self.samples)} samples, {len(names)} classes ({'transition' if self.is_transition else 'pri_lfm'})")

    def __len__(self):
        return len(self.indices)

    def _iq(self, s):
        iq = np.asarray(s["iq"], dtype=np.float32)
        if self.iq_decimate > 1:
            n = (len(iq) // self.iq_decimate) * self.iq_decimate
            iq = iq[:n].reshape(-1, self.iq_decimate, 2).mean(axis=1)
        iq = iq[:self.seq_len]
        if self.iq_norm == "power":
            iq = iq / np.sqrt(np.mean(np.sum(iq ** 2, axis=1)) + 1e-8)
        if self.iq_amp:
            iq = np.concatenate([iq, np.linalg.norm(iq, axis=1, keepdims=True)], axis=1)
        return iq

    def _pri_curve(self, s, iq_len):
        # the emitter PRI on the IQ time grid: pulse k sits at toa[k] = sum(pri[:k + 1]), so the interval
        # [toa[k - 1], toa[k]) has length pri[k] (k = 0: [0, toa[0])); after the last pulse the last PRI is held
        pri, toa, fs = np.asarray(s["pri_true"], np.float64), np.asarray(s["toa_true"], np.float64), float(s["fs"])
        L = int(self.pri_curve_len or iq_len)
        t = (np.arange(L) + 0.5) * (iq_len * self.iq_decimate / L) / fs  # bin centres (us)
        if self.pri_curve_mode == "step":
            return pri[np.minimum(np.searchsorted(toa, t, side="right"), len(pri) - 1)]
        return np.interp(t, toa - pri / 2, pri)

    def _pri_target(self, s, iq_len):
        # emitter PRI (curve or per pulse) or the observed PDW PRI, in IQ samples or us, then normalized
        if self.pri_target in ("pri_true", "pri_curve"):
            assert "pri_true" in s, "pri_target pri_true / pri_curve needs a v1 dataset (data/ew/pri_lfm.py)"
            pri = self._pri_curve(s, iq_len) if self.pri_target == "pri_curve" else np.asarray(s["pri_true"], np.float64)
        else:
            pri = np.asarray(s["pdws"], dtype=np.float64)[:, 2]
        fs = float(s["fs"]) if "fs" in s else None
        scale = 1.0  # us per target unit
        if self.pri_unit == "samples":
            assert fs is not None, "pri_unit samples needs fs (v1 dataset)"
            pri, scale = pri * fs, 1.0 / fs
        if self.pri_norm in ("record", "log_record"):
            # the record spans ~N mean PRIs, so record samples / N ~ 1 mean PRI (an input-only quantity)
            n_pulses = len(s["pri_true"]) if "pri_true" in s else self.pri_len
            ref = (iq_len * self.iq_decimate / n_pulses) * (1.0 if self.pri_unit == "samples" else 1.0 / fs)
            pri, scale = pri / ref, scale * ref
        if self.pri_norm == "log_record":
            pri = np.log(np.maximum(pri, 1e-3))
        T = len(pri) if self.pri_target == "pri_curve" else self.pri_len
        n = min(len(pri), T)
        target = np.zeros(T, dtype=np.float32)
        target[:n] = pri[:n]
        return target, np.float32(scale), np.float32(fs if fs is not None else 0.0)

    def __getitem__(self, idx):
        key, pos, cls, snr = self.samples[self.indices[idx]]
        s = self.data[key][pos]
        iq = torch.from_numpy(self._iq(s))
        out = {"cls": torch.tensor(cls, dtype=torch.long), "snr": torch.tensor(snr, dtype=torch.float32)}
        if self.is_transition:
            out["start_type"] = torch.tensor(self.type_to_idx[key[1]], dtype=torch.long)
            out["end_type"] = torch.tensor(self.type_to_idx[key[2]], dtype=torch.long)
            if "change_idx" in s:
                out["change_idx"] = torch.tensor(int(s["change_idx"]), dtype=torch.long)
        if self.task == "iq_forecast":
            out["data"], out["label"] = iq[:self.S], iq[self.S:self.S + self.H]
        else:
            target, scale, fs = self._pri_target(s, len(iq))
            out.update(data=iq, label=torch.from_numpy(target).unsqueeze(-1), pri_scale=torch.tensor(scale),
                       fs=torch.tensor(fs))
        return out


def build_pri_dataloaders(cfg_data, cfg_model, batch_size):
    """train / val / test loaders (val / test: every sample, no shuffle). num_workers 0: the pickle is held in
    memory once per process (_PKL_CACHE) and __getitem__ is cheap."""
    return {split: DataLoader(PRIDataset(split, cfg_model=cfg_model, cfg_data=cfg_data), batch_size=batch_size,
                              shuffle=split == "train", num_workers=0, pin_memory=True, drop_last=split == "train")
            for split in ("train", "val", "test")}
