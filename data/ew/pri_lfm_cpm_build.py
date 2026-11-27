"""PRI-LFM-PM (ISAC: radar PRI-LFM pulse train + communication phase modulation inside the pulses) -> a pickle that
data/pri_loader.py (iq_forecast, iq2pri) and the baselines (data/baseline_ew.py) read.

Waveform = data/ew/pri_lfm_cpm.py (PRILFMCPMModulation, unchanged); loop = data/ew/pri_lfm_cpm_gen.py
(PRILFMCPMGeneration.generation, same call order and random streams), with
  - the classes  <PRI type>_<M>_<cpm | psk>: 6 PRI types x (M 4 with 4 samples / symbol, M 2 with 2 samples / symbol)
    x (CPM, PSK) = 24 classes; 16 pulses of 8 samples in a 256-sample record (128 samples of inter-pulse gaps);
  - the extra fields of the v1 pickles: pri_true (N, us), toa_true (N, us), fs (samples / us), pulse_mask (256),
    so that the baselines' period_len auto (one mean PRI = 256 / 16 = 16 samples) and the iq2pri task work;
  - dwell_switch fix: pri_lfm_cpm.dwell_switch_sample calls random.seed(42), which resets Python's global random
    stream at every dwell-switch record, so that every dwell-switch record drew the same dwell split and gap lengths
    (one pulse layout per class). Here the fixed solution subset (the intent of the seed) is drawn with a LOCAL
    random.Random(42) and the global stream is left alone (--no_dwell_fix: the original behaviour).

    python pri_lfm_cpm_build.py --config configs/pri_lfm_cpm_v11.yaml --out_dir dataset/pri_lfm_cpm_v11 \
        --filename pri_lfm_cpm_v11 [--num_samples 2000] [--fig figures/pri_lfm_cpm_v11.png] [--check]
--check: 40 records per (class, SNR), no file; prints the layout diversity per class and the record statistics.
"""
import argparse
import os
import pickle
import random
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class _Cfg:
    """yaml keys as attributes (the server's cfg.Config)."""

    def __init__(self, path):
        for k, v in yaml.safe_load(open(path, encoding="utf-8")).items():
            setattr(self, k, v)


try:  # the generator copy on the server has cfg.py; the repo copy has not
    import cfg  # noqa: F401
except ImportError:
    sys.modules["cfg"] = types.SimpleNamespace(Config=_Cfg)
import pri_lfm_cpm as plc  # noqa: E402

_dwell_orig = plc.dwell_switch_sample


def _dwell_fixed(a, split, T):
    """= pri_lfm_cpm.dwell_switch_sample with random.seed(42) applied to a local generator only."""
    if split not in (2, 3, 4):
        raise ValueError("split must be 2, 3, or 4")
    if a < split:
        return None, None
    base, rem = a // split, a % split
    parts = [base] * split
    for i in random.sample(range(split), rem):
        parts[i] += 1
    sols = []

    def search(idx, remaining, sol):
        if idx == len(parts) - 1:
            if remaining % parts[idx] == 0 and remaining // parts[idx] >= 1:
                sols.append(sol + [remaining // parts[idx]])
            return
        min_rest = sum(parts[idx + 1:])
        for vi in range(1, (remaining - min_rest) // parts[idx] + 1):
            search(idx + 1, remaining - parts[idx] * vi, sol + [vi])

    search(0, T, [])
    if not sols:
        return None, None
    diverse = [s for s in sols if np.std(s) > 1.5] or sols
    return parts, random.Random(42).sample(diverse, min(3, len(diverse)))


def generate(c, num_samples, params_aug, comms, dwell_fix=True):
    plc.dwell_switch_sample = _dwell_fixed if dwell_fix else _dwell_orig
    plc.prepare_seed(c.seed)
    data = {}
    for comm in comms:
        for mod in c.mod:
            m = plc.PRILFMCPMModulation(pri_type=mod, configs=c, comm_modulation=comm)
            for aug in params_aug:
                cls = f"{mod}_{aug['M']}_{comm}"
                for snr in c.snrs:
                    recs = []
                    for _ in range(num_samples):
                        bits = np.random.randint(0, 2, aug["num_bits"])
                        m.init_params_setup(aug)
                        m.generate_pri()
                        pdws = m.generate_pdws()
                        res = m.modulate_output(bits=bits, intra_pulse_cpm=True)
                        iq_clean = res.iq
                        iq = m.awgn(iq_clean, snr_db=snr)
                        recs.append({"params": m.params, "pdws": pdws, "iq": iq.astype(np.float32),
                                     "iq_clean": iq_clean.astype(np.float32), "bits": bits,
                                     # v1 fields (data/pri_loader.py, data/baseline_ew.py)
                                     "pri_true": np.asarray(m.pri_seq, np.float64),
                                     "toa_true": np.asarray(m.toa, np.float64), "fs": float(m.sample_rate),
                                     "pulse_mask": m.sample_mask.astype(np.uint8)})
                    data[(cls, snr)] = recs
                    print(f"  {cls:24s} SNR {snr:>3} dB: {len(recs)} records")
    return data


def report(data):
    """layout diversity (distinct pulse masks) per class and the IQ statistics per SNR."""
    lay = defaultdict(set)
    for (cls, snr), recs in data.items():
        for r in recs:
            lay[cls].add(r["pulse_mask"].tobytes())
    n = {cls: len(next(v for k, v in data.items() if k[0] == cls)) * sum(1 for k in data if k[0] == cls) for cls in lay}
    print("distinct pulse layouts per class (records):")
    for cls in sorted(lay):
        print(f"  {cls:24s} {len(lay[cls]):5d} / {n[cls]}")
    r0 = next(iter(data.values()))[0]
    print(f"record: iq {r0['iq'].shape}, {len(r0['pri_true'])} pulses, {int(r0['pulse_mask'].sum())} pulse samples, "
          f"mean PRI {r0['iq'].shape[0] / len(r0['pri_true']):.0f} samples, fs {r0['fs']:.3f} samples/us")
    for snr in sorted({k[1] for k in data}):
        e = [np.mean((r["iq"] - r["iq_clean"]) ** 2) / np.mean(r["iq_clean"] ** 2) for k, v in data.items() if k[1] == snr
             for r in v]
        print(f"  SNR {snr:>3} dB: measured noise / signal power {10 * np.log10(np.mean(e)):6.2f} dB")


def figure(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    snr = max(k[1] for k in data)
    names = sorted({k[0] for k in data if k[0].endswith("_4_cpm")}) + sorted({k[0] for k in data if k[0].endswith("_4_psk")})
    fig, ax = plt.subplots(len(names) // 2, 2, figsize=(12, 1.4 * len(names) // 2), sharex=True)
    for j, cls in enumerate(names):
        r = data[(cls, snr)][0]
        a = ax[j % (len(names) // 2), j // (len(names) // 2)]
        a.plot(r["iq"][:, 0], lw=0.7, label="I")
        a.plot(r["iq"][:, 1], lw=0.7, label="Q")
        a.fill_between(np.arange(len(r["pulse_mask"])), -1.6, -1.6 + 0.4 * r["pulse_mask"], color="k", alpha=0.3, lw=0)
        a.axvline(128, color="r", lw=0.6)
        a.set_ylabel(cls, fontsize=7)
    ax[-1, 0].set_xlabel("sample")
    ax[-1, 1].set_xlabel("sample")
    fig.suptitle(f"PRI-LFM-PM records at {snr} dB (grey: pulses; red: forecast origin 128)", fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"figure -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "configs/pri_lfm_cpm_v11.yaml"))
    ap.add_argument("--out_dir", default=str(HERE / "dataset/pri_lfm_cpm_v11"))
    ap.add_argument("--filename", default="pri_lfm_cpm_v11")
    ap.add_argument("--num_samples", type=int, default=None, help="records per (class, SNR); default: the config")
    ap.add_argument("--fig", default=None)
    ap.add_argument("--check", action="store_true", help="40 records per (class, SNR), report only, no file")
    ap.add_argument("--no_dwell_fix", action="store_true", help="keep random.seed(42) of dwell_switch_sample (original)")
    a = ap.parse_args()
    c = _Cfg(a.config)
    ns = 40 if a.check else (a.num_samples or c.num_samples)
    params_aug = c.params_aug
    print(f"{a.config}: {len(c.mod)} PRI types x {len(params_aug)} (M, samples/symbol) x {len(c.comms)} PM types = "
          f"{len(c.mod) * len(params_aug) * len(c.comms)} classes, SNR {c.snrs} dB, {ns} records per (class, SNR)")
    data = generate(c, ns, params_aug, c.comms, dwell_fix=not a.no_dwell_fix)
    report(data)
    if a.fig:
        figure(data, a.fig)
    if a.check:
        return
    os.makedirs(a.out_dir, exist_ok=True)
    out = Path(a.out_dir) / f"{a.filename}.pkl"
    with open(out, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"-> {out} ({out.stat().st_size / 2 ** 20:.0f} MB, {sum(len(v) for v in data.values())} records)")


if __name__ == "__main__":
    main()
