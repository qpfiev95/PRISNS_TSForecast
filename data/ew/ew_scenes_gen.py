"""
PRI-LFM transition v1 generator (fixes of test/datasets_ew.md; v0 = ew_scenes_gen_v0.py + configs/ew_scenes_v0.yaml).

One sample = a train of N pulses: the start segment (start mode, start PRI type) then the end segment (end mode,
end PRI type), the change point drawn per sample [B3]. Each functional MODE has its own parameter band (centre PRI,
duty -> PW) in configs/ew_scenes.yaml `modes:`, so the start / end segments follow their own mode (PW changes at the
transition) [B1, B2]. Segments use the pri_lfm PRI laws (same shape parameters), imperfections, PDW stream
distortions and IQ synthesis (configs/pri_lfm.yaml); seeded [B5]; float32 [C1].

Lengths (per sample, both datasets): IQ = num_iq_samples (4096) x 2, fixed; emitter PRI / TOA = N (32), fixed;
observed PDWs = n_obs (variable, missing / spurious pulses); mode_per_pulse = N.

Optional per-scenario `pri_ratio: [lo, hi]` (ew_scenes_2048.yaml): the end segment's centre PRI is drawn as
start centre x U(lo, hi), restricted to the end mode's band -- the start / end levels follow the real-world relation
(same radar function switching only its PRI law: ~[0.95, 1.05]; lock-on search -> acquisition -> track -> guidance: PRF
rises, ratio < 1; track loss -> search: ratio > 1) instead of two independent draws. Without it: independent draws (v1).
`python ew_scenes_gen.py --check` prints the per-scenario PRF / PW / ratio / resolution report.

Labels per sample: scenario_id / scenario_name (class), start / end mode, start / end PRI type, change_idx (index of
the first end-segment pulse), mode_per_pulse (N,), plus everything pri_lfm stores (pri_true, toa_true, pdws, iq, fs,
pulse_mask, ...).

Run (from data/ew):
  python ew_scenes_gen.py                 # generate dataset/pri_lfm_transition_v1/pri_lfm_transition_v1.pkl + 9 figures
  python ew_scenes_gen.py --plot_only     # only the 9 scenario figures (figures/transition_<id>_<name>.png)
  python ew_scenes_gen.py --num_samples 4000
"""
import os
import pickle

import numpy as np
import yaml

from pri_lfm import amp_cfg, amplitude_report, draw, pri_law, imperfections, make_sample


def sample_transition(sc, modes, mode_names, cfg, snr, rng, change_ratio=(0.25, 0.75), change_time=None):
    """One transition sample of scenario `sc` at the given per-pulse SNR.
    change_ratio: the change PULSE ~ U(change_ratio) x N (default). change_time [lo, hi] (ew_scenes_2048.yaml): the change
    TIME ~ U(lo, hi) x record span instead -- the two centre PRIs are drawn first and the change pulse is the one whose
    expected start time (n c_start / (n c_start + (N - n) c_end)) is closest to the target; segments of different PRI
    make pulse and time fractions differ a lot (a long-PRI start segment of 16 pulses fills ~90 % of the record)."""
    N = cfg["N"]
    centers = None
    if change_time is None:
        n_start = int(round(N * rng.uniform(*change_ratio)))
    else:
        c0 = draw(rng, modes[sc["start_mode"]]["pri_center"])
        band1 = modes[sc["end_mode"]]["pri_center"]
        c1 = end_center(c0, sc["pri_ratio"], band1, rng) if "pri_ratio" in sc else draw(rng, band1)
        centers = [c0, c1]
        n = np.arange(2, N - 1)
        n_start = int(n[np.argmin(np.abs(n * c0 / (n * c0 + (N - n) * c1) - rng.uniform(*change_time)))])
    n_start = min(max(n_start, 2), N - 2)
    segs, pws, params = [], [], {}
    c_start = None
    for part, mode, ptype, n in (("start", sc["start_mode"], sc["start_pri_type"], n_start),
                                 ("end", sc["end_mode"], sc["end_pri_type"], N - n_start)):
        band = modes[mode]
        if centers is not None:
            c = centers[0] if part == "start" else centers[1]
        else:
            c = draw(rng, band["pri_center"]) if c_start is None or "pri_ratio" not in sc                 else end_center(c_start, sc["pri_ratio"], band["pri_center"], rng)
        c_start = c if c_start is None else c_start
        pri, p = pri_law(ptype, n, c, cfg, rng)
        duty = draw(rng, band["duty_cycle"])
        segs.append(pri)
        pws.append(np.full(n, duty * pri.min()))
        params[part] = {"mode": mode, "pri_type": ptype, "pri_center": c, "duty_cycle": duty, "pw": duty * pri.min(), **p}
    pri = imperfections(np.concatenate(segs), cfg, rng)
    # pulse k never reaches pulse k + 1 (the gap after it is pri[k + 1]; at the change point a long start-mode pulse
    # is followed by a short end-mode interval)
    pw = np.minimum(np.concatenate(pws), 0.9 * np.r_[pri[1:], np.inf])
    scan_modes = amp_cfg(cfg)["scan_modes"]  # amplitude mode receiver + scan: the beam sweeps in these modes only
    scan_on = np.r_[np.full(n_start, sc["start_mode"] in scan_modes), np.full(N - n_start, sc["end_mode"] in scan_modes)]
    s = make_sample(pri, pw, cfg, snr, rng, scan_on)
    s.update({
        "scenario_id": sc["id"], "scenario_name": sc["name"], "description": sc.get("description", ""),
        "start_mode": sc["start_mode"], "end_mode": sc["end_mode"],
        "start_pri_type": sc["start_pri_type"], "end_pri_type": sc["end_pri_type"],
        "change_idx": n_start,
        "mode_per_pulse": np.array([mode_names.index(sc["start_mode"])] * n_start
                                   + [mode_names.index(sc["end_mode"])] * (N - n_start), dtype=np.int64),
        "params": params,
    })
    return s


def sample_transition_before(sc, modes, mode_names, cfg, snr, rng, change_ratio, change_time, change_before=None,
                             tries=100):
    """sample_transition with an optional hard limit: change_before = f (fraction of the record) redraws the record
    until the change time (first end-mode pulse) is < f x record span. Needed for early limits: each mode keeps >= 2
    pulses, so a long-PRI start mode (e.g. acquisition -> guidance) can exceed a short target otherwise."""
    for _ in range(tries if change_before else 1):
        s = sample_transition(sc, modes, mode_names, cfg, snr, rng, change_ratio, change_time)
        t = s["toa_true"][s["change_idx"] - 1] / (s["toa_true"][-1] + 2 * s["params"]["end"]["pw"])
        if not change_before or t < change_before:
            return s
    raise RuntimeError(f"{sc['name']}: no record with the change before {change_before} of the record in {tries} draws")


def end_center(c_start, ratio, band, rng):
    """End-segment centre PRI = c_start x U(ratio), restricted to the end mode's band (nearest band edge when the two
    ranges do not overlap)."""
    lo, hi = max(c_start * ratio[0], band[0]), min(c_start * ratio[1], band[1])
    if lo > hi:  # no overlap: the band edge closest to the requested ratio range
        return float(band[0] if c_start * ratio[1] < band[0] else band[1])
    return float(rng.uniform(lo, hi))


def pulse_widths(s):
    """Emitter PW per pulse (us) of a transition sample, as rendered (capped by the gap to the next pulse)."""
    N, ci = len(s["pri_true"]), s["change_idx"]
    pw = np.r_[np.full(ci, s["params"]["start"]["pw"]), np.full(N - ci, s["params"]["end"]["pw"])]
    return np.minimum(pw, 0.9 * np.r_[s["pri_true"][1:], np.inf])


def check_scenarios(cfg, scen_cfg, n=200, snr=10, seed=0):
    """Per-scenario report: PRF (kHz) and PW (us) before / after the change, end / start centre-PRI ratio, worst
    samples per PRI and per pulse on the IQ, % of emitter pulses whose rendered length reaches the next pulse (merged)."""
    rng = np.random.default_rng(seed)
    modes, names = scen_cfg["modes"], sorted(scen_cfg["modes"])
    change_ratio = tuple(scen_cfg.get("change_ratio", [0.25, 0.75]))
    change_time = scen_cfg.get("change_time")
    change_before = scen_cfg.get("change_before")
    print(f"N = {cfg['N']}, {cfg['num_iq_samples']} IQ samples, {n} records per scenario, SNR {snr} dB")
    print(f"{'scenario':38s} {'PRF start -> end (kHz)':24s} {'PW start -> end (us)':22s} {'ratio p5-p95':14s} "
          f"{'min smp/PRI':>11s} {'p1 smp/PW':>9s} {'merged':>7s}")
    for sc in scen_cfg["ew_scenarios"]:
        S = [sample_transition_before(sc, modes, names, cfg, snr, rng, change_ratio, change_time, change_before) for _ in range(n)]
        f = lambda part, k: np.array([s["params"][part][k] for s in S])
        prf0, prf1 = 1e3 / f("start", "pri_center"), 1e3 / f("end", "pri_center")
        r = f("end", "pri_center") / f("start", "pri_center")
        spp = np.concatenate([s["pri_true"] * s["fs"] for s in S])
        spw = np.concatenate([s["pdws"][:, 1] * s["fs"] for s in S])
        # emitter pulses whose rendered length (>= min_pulse_samples) reaches the next emitter pulse
        merged = np.mean(np.concatenate([np.maximum(np.round(pulse_widths(s) * s["fs"]), cfg["min_pulse_samples"])[:-1]
                                         >= s["pri_true"][1:] * s["fs"] for s in S])) * 100
        print(f"{sc['id']} {sc['name']:36s} {np.median(prf0):5.2f} -> {np.median(prf1):5.2f} {'':11s} "
              f"{np.median(f('start', 'pw')):6.0f} -> {np.median(f('end', 'pw')):6.0f} {'':8s} "
              f"{np.percentile(r, 5):4.2f}-{np.percentile(r, 95):4.2f}    {spp.min():9.1f} {np.percentile(spw, 1):9.1f} "
              f"{merged:6.2f}%")


def generate_transitions(cfg, scen_cfg, output_path, filename):
    rng = np.random.default_rng(cfg["seed"])
    modes, scenarios = scen_cfg["modes"], scen_cfg["ew_scenarios"]
    mode_names = sorted(modes)
    change_ratio = tuple(scen_cfg.get("change_ratio", [0.25, 0.75]))
    change_time = scen_cfg.get("change_time")
    change_before = scen_cfg.get("change_before")
    data = {}
    for sc in scenarios:
        for snr in cfg["snrs"]:
            key = (sc["name"], sc["start_pri_type"], sc["end_pri_type"], snr)
            data[key] = [sample_transition_before(sc, modes, mode_names, cfg, snr, rng, change_ratio, change_time,
                                         change_before)
                         for _ in range(cfg["num_samples"])]
            print(f"{sc['name']} | SNR {snr}: {cfg['num_samples']} samples")
    os.makedirs(output_path, exist_ok=True)
    out = os.path.join(output_path, f"{filename}.pkl")
    with open(out, "wb") as f:
        pickle.dump({"mode_names": mode_names, "data": data}, f)
    print(f"saved {out}")


def plot_scenarios(cfg, scen_cfg, out_dir, snr=10, seed=0):
    """9 figures (one per scenario), each 2 x 1: emitter / observed PRI per pulse (top), IQ over time (bottom)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    modes, mode_names = scen_cfg["modes"], sorted(scen_cfg["modes"])
    change_ratio = tuple(scen_cfg.get("change_ratio", [0.25, 0.75]))
    change_time = scen_cfg.get("change_time")
    change_before = scen_cfg.get("change_before")
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for sc in scen_cfg["ew_scenarios"]:
        s = sample_transition_before(sc, modes, mode_names, cfg, snr, rng, change_ratio, change_time,
                                         change_before)
        ci, N = s["change_idx"], len(s["pri_true"])
        k = np.arange(1, N + 1)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.5))
        ax1.plot(k[:ci], s["pri_true"][:ci], "o-", ms=4, color="tab:blue",
                 label=f"start: {sc['start_mode']} / {sc['start_pri_type']}")
        ax1.plot(k[ci:], s["pri_true"][ci:], "o-", ms=4, color="tab:red",
                 label=f"end: {sc['end_mode']} / {sc['end_pri_type']}")
        obs = s["pdws"]
        ax1.plot(np.searchsorted(s["toa_true"], obs[:, 0] - 1e-6) + 1, obs[:, 2], "x", ms=5, color="gray", alpha=0.7,
                 label="observed PRI (PDW)")
        ax1.axvline(ci + 0.5, color="k", ls="--", lw=1)
        ax1.set_xlabel("pulse index")
        ax1.set_ylabel("PRI (us)")
        ax1.legend(fontsize=8, loc="best")
        ax1.grid(alpha=0.3)
        ax1.set_title(f"scenario {sc['id']}: {sc['name']} (change at pulse {ci + 1}, per-pulse SNR {snr} dB)")
        t_us = np.arange(len(s["iq"])) / s["fs"]
        ax2.plot(t_us, s["iq"][:, 0], lw=0.5, label="I")
        ax2.plot(t_us, s["iq"][:, 1], lw=0.5, alpha=0.7, label="Q")
        ax2.axvline(s["toa_true"][ci - 1], color="k", ls="--", lw=1, label="mode change")
        ax2.set_xlabel("time (us)")
        ax2.set_ylabel("IQ")
        ax2.legend(fontsize=8, loc="upper right")
        ax2.grid(alpha=0.3)
        pw0, pw1 = s["params"]["start"]["pw"], s["params"]["end"]["pw"]
        ax2.set_title(f"IQ ({len(s['iq'])} samples, fs = {s['fs'] * 1e3:.1f} kHz, PW {pw0:.0f} -> {pw1:.0f} us, "
                      f"{s['n_obs']} observed pulses)", fontsize=10)
        fig.tight_layout()
        path = os.path.join(out_dir, f"transition_{sc['id']}_{sc['name']}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    print(f"saved {len(paths)} figures to {out_dir}")
    return paths


if __name__ == "__main__":
    import argparse
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="PRI-LFM transition v1 dataset generator")
    ap.add_argument("--config", default=os.path.join(here, "configs", "pri_lfm.yaml"))
    ap.add_argument("--scenes", default=os.path.join(here, "configs", "ew_scenes.yaml"))
    ap.add_argument("--out_dir", default=os.path.join(here, "dataset", "pri_lfm_transition_v1"))
    ap.add_argument("--filename", default="pri_lfm_transition_v1")
    ap.add_argument("--num_samples", type=int, default=None, help="override samples per (scenario, SNR)")
    ap.add_argument("--fig_dir", default=os.path.join(here, "figures"))
    ap.add_argument("--plot_snr", type=float, default=10)
    ap.add_argument("--plot_only", action="store_true")
    ap.add_argument("--check", action="store_true", help="only print the per-scenario realism / resolution report")
    ap.add_argument("--amp_report", action="store_true", help="only print the per-SNR magnitude report")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    scen_cfg = yaml.safe_load(open(args.scenes))
    if args.num_samples:
        cfg["num_samples"] = args.num_samples
    if args.amp_report:
        modes, names, scs = scen_cfg["modes"], sorted(scen_cfg["modes"]), scen_cfg["ew_scenarios"]
        amplitude_report(cfg, sampler=lambda snr, r: sample_transition_before(
            scs[int(r.integers(len(scs)))], modes, names, cfg, snr, r, tuple(scen_cfg.get("change_ratio", [0.25, 0.75])),
            scen_cfg.get("change_time"), scen_cfg.get("change_before")))
        raise SystemExit
    if args.check:
        check_scenarios(cfg, scen_cfg)
        raise SystemExit
    plot_scenarios(cfg, scen_cfg, args.fig_dir, snr=args.plot_snr)
    if not args.plot_only:
        generate_transitions(cfg, scen_cfg, output_path=args.out_dir, filename=args.filename)
