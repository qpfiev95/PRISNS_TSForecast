"""
TSv4 block 0: the multi-scale (MSPR) stage views, for any length T (test/potential_methods_v4.md section 2).

Stage l keeps the angular frequencies [0, w_l] (rad / step), w_0 < ... < w_{L-1} = pi. The cuts are fixed in
cycles per step, not in bins of T, so the same model serves any input / output length.

  period bands   w_l = 2 pi h_l / P for the dominant period P (mspr_period, steps; a property of the data, not of
                 seq_len) and the harmonic positions h_l (mspr_harmonics): cuts sit halfway between harmonics of P,
                 never on a spectral peak. [0.5, 3.5]: stage 0 = trend / shift band (periods > 2P), stage 1 = the
                 seasonal band (harmonics 1-3), stage 2 = the rest.
  transform      rFFT low-pass of the series minus its end-point ramp, ramp added back: the periodic extension of
                 x - ramp has no jump, so no Gibbs ringing at the window ends (measured on ETTh1: end error equal to
                 or below the DCT; test/potential_methods_v4.md section 2). The ramp is kept in every stage.

  views(x)   B x T x C -> B x L x T x C   cumulative low-passes X_l (X_{L-1} = x): stage l of a series
  labels(y)  the views of the horizon, the stage labels of MTLLoss
"""
import math

import torch
import torch.nn as nn


def stage_bands(configs):
    """Cuts w_l in rad / step (the last = pi) of the period bands."""
    L, P = configs.d_layers, float(getattr(configs, "mspr_period", 24))
    h = [float(v) for v in getattr(configs, "mspr_harmonics", [0.5, 3.5])]
    assert len(h) == L - 1, f"mspr_harmonics needs d_layers - 1 = {L - 1} entries, got {h}"
    cuts = [2 * math.pi * v / P for v in h] + [math.pi]
    assert all(a < b for a, b in zip(cuts, cuts[1:])), f"mspr cuts must increase below pi, got {cuts}"
    return cuts


def step_pe(pos, n=16, max_period=2048.0):
    # pos (...,) in steps -> (..., 2n) sinusoids with fixed periods log-spaced in [2, max_period] (length-free)
    periods = torch.exp(torch.linspace(math.log(2.0), math.log(max_period), n, device=pos.device))
    ang = 2 * math.pi * pos.unsqueeze(-1).float() / periods
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)


class MSPR(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.cuts = stage_bands(configs)

    def _masks(self, T, device, dtype):
        # L - 1 x (T // 2 + 1): rFFT bins k with 2 pi k / T < w_l (strict: a bin on the cut is left out)
        k = torch.arange(T // 2 + 1, device=device, dtype=torch.float64)
        return torch.stack([(2 * math.pi * k / T < w - 1e-9) for w in self.cuts[:-1]]).to(dtype)

    def views(self, x):
        T = x.shape[1]
        xt = x.transpose(1, 2)  # B x C x T
        t = torch.arange(T, device=x.device, dtype=x.dtype) / max(T - 1, 1)
        ramp = xt[..., :1] + (xt[..., -1:] - xt[..., :1]) * t
        X = torch.fft.rfft(xt - ramp, dim=-1)
        m = self._masks(T, x.device, x.dtype)
        low = torch.fft.irfft(X.unsqueeze(1) * m.view(1, -1, 1, m.shape[-1]), n=T, dim=-1) + ramp.unsqueeze(1)
        return torch.cat([low.transpose(2, 3), x.unsqueeze(1)], dim=1)

    @torch.no_grad()
    def labels(self, y):
        return self.views(y)
