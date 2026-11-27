"""
PRI-LFM v1 generator (fixes of test/datasets_ew.md; v0 = pri_lfm_v0.py + configs/pri_lfm_v0.yaml).

Run (from data/ew):
  python pri_lfm.py                       # generate dataset/pri_lfm_v1/pri_lfm_v1.pkl and the figure of the 6 PRI types
  python pri_lfm.py --plot_only           # only the figure (figures/pri_lfm_types.png)
  python pri_lfm.py --num_samples 4000    # override samples per (class, SNR)

One sample = a train of N pulses with one PRI modulation type, as observed by an ESM receiver:
  1. PRI law around a COMMON centre PRI c (same range for every class, so the class is the modulation pattern,
     not the PRI level)                                                          [A2, A8]
  2. emitter imperfections: tremor, slow drift, sparse outliers                  (as v0)
  3. pulse width PW = duty x min(PRI) (duty is a config range; stored correctly) [A4]
  4. PDW stream distortions: missing / spurious pulses, observed PRI from TOA    [A9]
  5. IQ synthesized from the OBSERVED pulse stream (IQ and PDWs agree)          [A9]: rectangular LFM pulses with a
     real chirp: bandwidth B = chirp_frac x fs, centred at 0 Hz (time-bandwidth product = chirp_frac x samples per
     pulse, > 1)                                                                [A5]; complex AWGN with the SNR
     defined PER PULSE (signal power over the pulse samples only)              [A10]
Every class produces exactly N pulses (v0 wobulated produced 16)               [A1]; seeded generation [B5];
float32 storage [C1].

Signal magnitude (config block `amplitude:`, 2026-10-25; notes test/datasets_ew.md section 7):
  mode unit (default, = the v1 data bit for bit): every pulse has amplitude 1 and the noise follows the per-pulse SNR,
     so the record magnitude is ~1 at every SNR and the noise floor falls with the SNR.
  mode receiver: a fixed receiver noise floor (noise_rms per I / Q component, in output units: volts, ADC counts, ...)
     and the received pulse amplitude follows the SNR, A = noise_rms sqrt(2 x 10^(SNR / 10)), as in a real ESM / RWR
     receiver (kTBF fixed, the received power set by range / ERP). On top, optional:
       pulse_jitter_db  per-pulse amplitude fluctuation (RCS / multipath / AGC steps), log-normal, std in dB;
       scan             the radar main beam sweeping past the receiver: a Gaussian main-lobe envelope over the record
                        (3-dB width scan_beam_frac x record, floor scan_sidelobe_db) on the pulses of scanning modes
                        (transitions: scan_modes; pri_lfm: a share scan_prob of the records); a beam that points at the
                        receiver (track / guidance) keeps the full amplitude;
       full_scale / adc_bits  clipping at +-full_scale and uniform quantisation to signed adc_bits integers.
     The SNR label stays the per-pulse SNR at the nominal (beam-peak) amplitude. The PDW Amp column carries the
     received pulse amplitude (mode unit: 1, as v1).

Stored per sample: params (with the actual PW), pri_true (N, us, emitter PRI = interval to the next pulse, the first
from the record start), toa_true (N, us), pdws (observed, M x 5: TOA, PW, PRI, RF, Amp), iq (num_samples x 2),
fs (samples per us), n_obs (observed pulses), pulse_mask (num_samples, 1 inside a pulse).
"""
import os
import pickle

import numpy as np
import yaml

PRI_TYPES = ("constant", "stagger", "jitter", "sliding", "dwell_switch", "wobulated")


def draw(rng, rng_range):
    lo, hi = rng_range
    return float(rng.uniform(lo, hi))


def pri_law(pri_type, n, c, cfg, rng):
    """PRI sequence (n pulses, us) of one modulation type around the centre PRI c, and its parameters."""
    k = np.arange(n)
    if pri_type == "constant":
        return np.full(n, c), {}
    if pri_type == "stagger":
        levels_n = int(rng.choice(cfg["N_staggers"]))
        spread = draw(rng, cfg["stagger_spread"])
        levels = c * (1.0 + rng.uniform(-spread, spread, levels_n))
        levels = rng.permutation(levels)
        return np.tile(levels, -(-n // levels_n))[:n], {"N_staggers": levels_n, "stagger_levels": levels, "spread": spread}
    if pri_type == "jitter":
        sigma = draw(rng, cfg["jitter_pct"])
        pri = c * (1.0 + sigma * rng.standard_normal(n))
        return np.clip(pri, 0.5 * c, 1.5 * c), {"jitter_pct": sigma}
    if pri_type == "sliding":
        ramp_len = int(rng.choice(cfg["N_slides"]))
        span = draw(rng, cfg["slide_span"]) * c
        direction = int(rng.choice([-1, 1]))
        mode = str(rng.choice(cfg["slide_modes"]))
        a, b = c - direction * span / 2, c + direction * span / 2
        if mode == "triangle":
            up = np.linspace(a, b, ramp_len // 2, endpoint=False)
            ramp = np.concatenate([up, np.linspace(b, a, ramp_len - len(up))])
        else:
            ramp = np.linspace(a, b, ramp_len)
        return np.tile(ramp, -(-n // ramp_len))[:n], {"N_slides": ramp_len, "slide_span": span, "direction": direction,
                                                      "slide_mode": mode}
    if pri_type == "dwell_switch":
        dwells = int(rng.choice(cfg["N_dwells"]))
        spread = draw(rng, cfg["dwell_spread"])
        levels = c * (1.0 + np.sort(rng.uniform(-spread, spread, dwells)))
        levels = rng.permutation(levels)
        lens = np.full(dwells, n // dwells)
        lens[-1] += n - lens.sum()
        return np.repeat(levels, lens), {"N_dwells": dwells, "dwell_levels": levels, "dwell_lens": lens, "spread": spread}
    if pri_type == "wobulated":
        amp = draw(rng, cfg["wob_amp"])
        period = draw(rng, cfg["wob_period"])
        phase = draw(rng, [0.0, 2 * np.pi])
        return c * (1.0 + amp * np.sin(2 * np.pi * k / period + phase)), {"wob_amp": amp, "wob_period": period,
                                                                          "wob_phase": phase}
    raise ValueError(f"unknown PRI type {pri_type}")


def imperfections(pri, cfg, rng):
    # emitter non-idealities (as v0): tremor, slow sinusoidal drift, sparse outliers
    if not cfg.get("imperfect_pri", True):
        return pri
    n = len(pri)
    pri = pri * (1.0 + draw(rng, cfg["tremor_pct"]) * rng.standard_normal(n))
    pri = pri + draw(rng, cfg["drift_pct"]) * pri.mean() * np.sin(np.linspace(0, 2 * np.pi * rng.choice(cfg["drift_cycles"]), n))
    n_out = int(draw(rng, cfg["outlier_pct"]) * n)
    if n_out > 0:
        idx = rng.choice(n, n_out, replace=False)
        pri[idx] += rng.normal(0.0, draw(rng, cfg["outlier_scale"]) * pri.mean(), n_out)
    return np.maximum(pri, cfg["min_pri_clip"])


AMP_DEFAULTS = {"mode": "unit", "noise_rms": 1.0, "pulse_jitter_db": 0.0, "scan": "none", "scan_beam_frac": [0.3, 0.8],
                "scan_sidelobe_db": -25.0, "scan_prob": 0.5,
                "scan_modes": ["search", "search_blind_speed", "elevation_search", "search_eccm"],
                "spurious_amp_db": [-10.0, 0.0], "full_scale": None, "adc_bits": None}


def amp_cfg(cfg):
    """The `amplitude:` block of the generator config with its defaults (no block = mode unit = the v1 data)."""
    a = dict(AMP_DEFAULTS, **(cfg.get("amplitude") or {}))
    assert a["mode"] in ("unit", "receiver") and a["scan"] in ("none", "search"), a
    return a


def pulse_amplitudes(toa_true, t_total, snr_db, cfg, rng, scan_on=None):
    """Received amplitude per emitter pulse (mode receiver): the nominal A = noise_rms sqrt(2 SNR) x the scan envelope
    (pulses with scan_on; Gaussian main lobe in power, 3-dB width scan_beam_frac x record, floored at the sidelobe
    level) x a log-normal per-pulse fluctuation. None in mode unit (every pulse 1, no random draws: the v1 stream)."""
    a = amp_cfg(cfg)
    if a["mode"] == "unit":
        return None
    amp = np.full(len(toa_true), a["noise_rms"] * np.sqrt(2.0 * 10 ** (snr_db / 10)))
    if a["scan"] != "none" and scan_on is not None and np.any(scan_on):
        t_peak, width = rng.uniform(0.0, t_total), draw(rng, a["scan_beam_frac"]) * t_total
        gain_db = -10 * np.log10(np.e) * 4 * np.log(2) * ((toa_true - t_peak) / width) ** 2  # -3 dB at +-width / 2
        gain_db = np.maximum(gain_db, a["scan_sidelobe_db"])
        amp = np.where(scan_on, amp * 10 ** (gain_db / 20), amp)
    if a["pulse_jitter_db"] > 0:
        amp = amp * 10 ** (a["pulse_jitter_db"] * rng.standard_normal(len(amp)) / 20)
    return amp


def observe(toa_true, pw, cfg, rng, amp=None):
    """PDW stream as seen by the ESM receiver: missing and spurious pulses; observed PRI from the TOA differences.
    amp (mode receiver): the received amplitude per emitter pulse -> the Amp column; spurious pulses (other emitters,
    false alarms) get the median amplitude x U(spurious_amp_db) dB. None: Amp 1 (v1)."""
    keep = np.ones(len(toa_true), dtype=bool)
    if cfg.get("apply_stream_distortions", True):
        keep = rng.random(len(toa_true)) > draw(rng, cfg["missing_pulse_pct"])
        keep[0] = True  # the train start stays observable
    toa = toa_true[keep]
    pws = pw[keep]
    amps = np.ones(len(toa)) if amp is None else amp[keep]
    n_spur = int(draw(rng, cfg["spurious_pulse_pct"]) * len(toa_true)) if cfg.get("apply_stream_distortions", True) else 0
    if n_spur > 0:
        toa = np.concatenate([toa, rng.uniform(toa_true[0], toa_true[-1], n_spur)])
        pws = np.concatenate([pws, np.full(n_spur, np.median(pw))])
        if amp is None:
            amps = np.ones(len(toa))
        else:
            spur_db = rng.uniform(*amp_cfg(cfg)["spurious_amp_db"], n_spur)
            amps = np.concatenate([amps, np.median(amp) * 10 ** (spur_db / 20)])
        order = np.argsort(toa)
        toa, pws, amps = toa[order], pws[order], amps[order]
    pri_obs = np.diff(toa, prepend=0.0)
    pdws = np.column_stack([toa, pws, pri_obs, np.full(len(toa), cfg["rf_bb"]), amps])
    return pdws


def synthesize_iq(toa, pw, t_total, cfg, snr_db, rng, amp=None):
    """IQ of rectangular LFM pulses at the observed TOAs (us), num_samples fixed, chirp bandwidth = chirp_frac x fs.
    amp None (mode unit): unit pulses, noise from the per-pulse SNR over the pulse samples (v1). amp (mode receiver):
    pulse amplitudes amp, noise std noise_rms per component (a fixed floor), then the optional ADC (clip, quantise)."""
    n_samp = int(cfg["num_iq_samples"])
    fs = n_samp / t_total  # samples per us
    beta = draw(rng, cfg["chirp_frac"])
    iq = np.zeros(n_samp, dtype=np.complex128)
    mask = np.zeros(n_samp, dtype=np.uint8)  # 1 inside a pulse (uint8: 4 KB per sample)
    for i, (t0, w) in enumerate(zip(toa, pw)):
        start = int(np.floor(t0 * fs))
        length = max(int(cfg["min_pulse_samples"]), int(round(w * fs)))
        end = min(start + length, n_samp)
        if end <= start:
            continue
        m = np.arange(end - start)
        L = float(length)
        # baseband LFM sweeping [-B/2, B/2] over the pulse: phase = pi * beta * (m^2 / L - m) (cycles per sample)
        phase = np.pi * beta * (m * m / L - m)
        iq[start:end] += np.exp(1j * phase) if amp is None else amp[i] * np.exp(1j * phase)
        mask[start:end] = 1
    a = amp_cfg(cfg)
    if amp is None:
        on = mask > 0
        sig_power = np.mean(np.abs(iq[on]) ** 2) if on.any() else 1.0  # per-pulse SNR
        sigma = np.sqrt(sig_power / (10 ** (snr_db / 10)) / 2)
    else:
        sigma = a["noise_rms"]  # the receiver noise floor does not depend on the signal
    iq = iq + sigma * (rng.standard_normal(n_samp) + 1j * rng.standard_normal(n_samp))
    out = np.column_stack([iq.real, iq.imag])
    if amp is not None and a["full_scale"]:
        fsc = float(a["full_scale"])
        out = np.clip(out, -fsc, fsc)
        if a["adc_bits"]:
            q = fsc / 2 ** (int(a["adc_bits"]) - 1)  # one LSB
            out = np.round(out / q) * q
    return out.astype(np.float32), mask, fs, beta


def make_sample(pri_true, pw_per_pulse, cfg, snr_db, rng, scan_on=None):
    """scan_on (N,) bool: the emitter pulses of a scanning mode (amplitude mode receiver with scan; None = none)."""
    toa_true = np.cumsum(pri_true)
    t_total = toa_true[-1] + 2 * pw_per_pulse[-1]
    amp = pulse_amplitudes(toa_true, t_total, snr_db, cfg, rng, scan_on)
    pdws = observe(toa_true, pw_per_pulse, cfg, rng, amp)
    iq, mask, fs, beta = synthesize_iq(pdws[:, 0], pdws[:, 1], t_total, cfg, snr_db, rng,
                                       None if amp is None else pdws[:, 4])
    s = {"pri_true": pri_true.astype(np.float32), "toa_true": toa_true.astype(np.float32),
         "pdws": pdws.astype(np.float32), "iq": iq, "pulse_mask": mask, "fs": np.float32(fs),
         "n_obs": int(len(pdws)), "chirp_frac": np.float32(beta), "snr_db": snr_db}
    if amp is not None:  # mode receiver: the emitter amplitudes and the noise floor (output units)
        s.update(amp_true=amp.astype(np.float32), noise_rms=np.float32(amp_cfg(cfg)["noise_rms"]))
    return s


def sample_pri_lfm(pri_type, snr, cfg, rng):
    """One PRI-LFM sample of the given type at the given per-pulse SNR."""
    c = draw(rng, cfg["pri_center"])
    pri, params = pri_law(pri_type, cfg["N"], c, cfg, rng)
    pri = imperfections(pri, cfg, rng)
    duty = draw(rng, cfg["duty_cycle"])
    pw = duty * pri.min()
    a = amp_cfg(cfg)
    scan_on = None  # pri_lfm has no modes: a share scan_prob of the records is seen through a scanning beam
    if a["mode"] == "receiver" and a["scan"] != "none":
        scan_on = np.full(cfg["N"], bool(rng.random() < a["scan_prob"]))
    s = make_sample(pri, np.full(cfg["N"], pw), cfg, snr, rng, scan_on)
    s["params"] = {"pri_type": pri_type, "pri_center": c, "pw": pw, "duty_cycle": duty, **params}
    return s


def generate_pri_lfm(cfg, output_path, filename):
    rng = np.random.default_rng(cfg["seed"])
    data = {}
    for pri_type in cfg["mod"]:
        for snr in cfg["snrs"]:
            data[(pri_type, snr)] = [sample_pri_lfm(pri_type, snr, cfg, rng) for _ in range(cfg["num_samples"])]
            print(f"{pri_type} | SNR {snr}: {cfg['num_samples']} samples")
    os.makedirs(output_path, exist_ok=True)
    out = os.path.join(output_path, f"{filename}.pkl")
    with open(out, "wb") as f:
        pickle.dump(data, f)
    print(f"saved {out}")


def amplitude_report(cfg, n=100, seed=0, sampler=None):
    """Per SNR: median pulse amplitude (PDW Amp), RMS of the record, noise variance per component, the share of the
    record power that is signal (what a forecaster can learn; the rest is the irreducible noise floor of the MSE) and
    the largest |I|, |Q|."""
    rng = np.random.default_rng(seed)
    a = amp_cfg(cfg)
    if sampler is None:
        sampler = lambda snr, r: sample_pri_lfm(cfg["mod"][int(r.integers(len(cfg["mod"])))], snr, cfg, r)  # noqa: E731
    head = f"amplitude mode {a['mode']}"
    if a["mode"] == "receiver":
        head += (f" (noise_rms {a['noise_rms']}, pulse jitter {a['pulse_jitter_db']} dB, scan {a['scan']}, full scale "
                 f"{a['full_scale']}, {a['adc_bits']} bits)")
    print(f"{head}; {n} records per SNR")
    print(f"{'SNR':>5s} {'pulse amp p50':>13s} {'record RMS':>10s} {'noise var':>10s} {'signal share':>12s} "
          f"{'max |I|,|Q|':>11s}")
    for snr in cfg["snrs"]:
        S = [sampler(snr, rng) for _ in range(n)]
        iq = np.stack([s["iq"] for s in S]).astype(np.float64)
        if a["mode"] == "receiver":
            nv = a["noise_rms"] ** 2
        else:
            nv = float(np.mean([np.mean(s["iq"][s["pulse_mask"] == 0].astype(np.float64) ** 2) for s in S]))
        p = float(np.mean(iq ** 2))
        amp = np.median(np.concatenate([s["pdws"][:, 4] for s in S]))
        print(f"{snr:5.0f} {amp:13.3f} {np.sqrt(p):10.3f} {nv:10.4f} {max(0.0, 1 - nv / p):12.2f} "
              f"{np.abs(iq).max():11.2f}")


def plot_pri_types(cfg, out_png, snr=10, seed=0):
    """ONE figure with the 6 PRI modulation types (2 x 3): emitter PRI (line) and observed PDW PRI (x) per pulse."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for ax, pri_type in zip(axes.ravel(), cfg["mod"]):
        s = sample_pri_lfm(pri_type, snr, cfg, rng)
        k = np.arange(1, len(s["pri_true"]) + 1)
        ax.plot(k, s["pri_true"], "o-", ms=3.5, lw=1.2, label="emitter PRI")
        obs = s["pdws"]
        ax.plot(np.searchsorted(s["toa_true"], obs[:, 0] - 1e-6) + 1, obs[:, 2], "x", ms=5, alpha=0.7, label="observed PRI (PDW)")
        p = s["params"]
        ax.set_title(f"{pri_type}  (c = {p['pri_center']:.0f} us, PW = {p['pw']:.0f} us, {s['n_obs']} obs. pulses)", fontsize=10)
        ax.set_xlabel("pulse index")
        ax.set_ylabel("PRI (us)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"PRI-LFM v1: the 6 PRI modulation types (N = {cfg['N']}, per-pulse SNR {snr} dB)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"saved {out_png}")


if __name__ == "__main__":
    import argparse
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="PRI-LFM v1 dataset generator")
    ap.add_argument("--config", default=os.path.join(here, "configs", "pri_lfm.yaml"))
    ap.add_argument("--out_dir", default=os.path.join(here, "dataset", "pri_lfm_v1"))
    ap.add_argument("--filename", default="pri_lfm_v1")
    ap.add_argument("--num_samples", type=int, default=None, help="override samples per (class, SNR)")
    ap.add_argument("--fig", default=os.path.join(here, "figures", "pri_lfm_types.png"))
    ap.add_argument("--plot_snr", type=float, default=10)
    ap.add_argument("--plot_only", action="store_true")
    ap.add_argument("--amp_report", action="store_true", help="only print the per-SNR magnitude report")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.num_samples:
        cfg["num_samples"] = args.num_samples
    if args.amp_report:
        amplitude_report(cfg)
        raise SystemExit
    plot_pri_types(cfg, args.fig, snr=args.plot_snr)
    if not args.plot_only:
        generate_pri_lfm(cfg, output_path=args.out_dir, filename=args.filename)
