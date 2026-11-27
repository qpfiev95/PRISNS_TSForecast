"""Plug-in normalisers for the n-ablation of PRISNS (TSv7, c1 backbone): the LSA local normalisation (n0 = c1) replaced by
  n1 SAN      Liu et al., "Adaptive normalization for non-stationary time series forecasting: a temporal slice
              perspective", NeurIPS 2023 (github.com/icantnamemyself/SAN)
  n2 Dish-TS  Fan et al., "Dish-TS: a general paradigm for alleviating distribution shift in time series forecasting",
              AAAI 2023 (github.com/weifantt/Dish-TS)
  n3 FAN      Ye et al., "Frequency adaptive normalization for non-stationary time series forecasting", NeurIPS 2024
              (github.com/wayne155/FAN)
Each one follows its reference code (layers, widths, initialisation, statistics loss) on B x S x C tensors:
  normalize(x, H) -> (x_n, state)          the input in the normaliser's frame + what the denormalisation needs
  denormalize(y_n, state) -> y            applied to the final forecast AND to every MSPR stage forecast (TSv7.forward_plug)
  aux_loss(y, y_n, state) -> scalar       the normaliser's own loss (SAN: slice mean / std MSE; Dish-TS: the prior
                                           ||phi_h - mean(y)||^2; FAN: main-frequency MSE + residual MSE), weight plug_aux_w
Differences from the reference code (one model, one optimiser, our training loop): SAN's statistics MLPs are trained jointly
with the forecaster (no separate station pre-training epochs); the stage forecasts are denormalised like the final one.
SAN and FAN have lookback / horizon-sized linear layers and Dish-TS a lookback-sized reduction (their designs): they are the
exception to the horizon-free rule of PRISNS, used only in this ablation.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGINS = ("none", "san", "dishts", "fan")


class SAN(nn.Module):
    """slices of period_len steps: each input slice normalised by its own mean / std; two MLPs predict the future slices'
    mean (from the slice means - the window mean, and the input - the window mean) and std (from the slice stds and the
    input); the forecast = y_n x std_hat + mean_hat per future slice."""

    def __init__(self, S, H, C, period_len=12, hidden=512, eps=1e-5):
        super().__init__()
        assert S % period_len == 0, f"SAN: seq_len {S} must be a multiple of plug_period {period_len}"
        self.P, self.eps = period_len, eps
        self.n_in, self.n_out = S // period_len, math.ceil(H / period_len)
        self.mean_in, self.mean_raw = nn.Linear(self.n_in, hidden), nn.Linear(S, hidden)
        self.mean_out = nn.Linear(2 * hidden, self.n_out)
        self.std_in, self.std_raw = nn.Linear(self.n_in, hidden), nn.Linear(S, hidden)
        self.std_out = nn.Linear(2 * hidden, self.n_out)
        self.weight = nn.Parameter(torch.ones(2, C))

    def normalize(self, x, H):
        B, S, C = x.shape
        xs = x.reshape(B, self.n_in, self.P, C)
        m, s = xs.mean(2, keepdim=True), xs.std(2, keepdim=True)
        xn = ((xs - m) / (s + self.eps)).reshape(B, S, C)
        m_all = x.mean(1, keepdim=True)
        t = lambda v: v.permute(0, 2, 1)  # noqa: E731  B x C x n
        hm = torch.cat([self.mean_in(t(m[:, :, 0] - m_all)), self.mean_raw(t(x - m_all))], -1)
        mean_hat = t(self.mean_out(torch.tanh(hm))) * self.weight[0] + m_all * self.weight[1]
        hs = torch.cat([self.std_in(t(s[:, :, 0])), self.std_raw(t(x))], -1)
        std_hat = F.relu(t(self.std_out(F.relu(hs))))
        return xn, dict(mean=mean_hat, std=std_hat, H=H)  # B x n_out x C

    def denormalize(self, yn, st):
        B, H, C = yn.shape
        T = self.n_out * self.P
        y = torch.cat([yn, yn.new_zeros(B, T - H, C)], 1).reshape(B, self.n_out, self.P, C)
        y = y * (st["std"][:, :, None] + self.eps) + st["mean"][:, :, None]
        return y.reshape(B, T, C)[:, :H]

    def aux_loss(self, y, yn, st):
        B, H, C = y.shape
        T = self.n_out * self.P
        yp = torch.cat([y, y[:, -1:].expand(B, T - H, C)], 1).reshape(B, self.n_out, self.P, C)
        return F.mse_loss(st["mean"], yp.mean(2)) + F.mse_loss(st["std"], yp.std(2))


class DishTS(nn.Module):
    """CONET: per variable two learned lookback reductions (GELU) give the input level phi_l and the horizon level phi_h,
    the input and horizon scales xi = mean square deviation of the input from phi_l / phi_h; x_n = (x - phi_l) / xi_l
    x gamma + beta, y = (y_n - beta) / gamma x xi_h + phi_h."""

    def __init__(self, S, H, C, init="standard", activate=True):
        super().__init__()
        w = {"standard": torch.rand(C, S, 2) / S, "avg": torch.ones(C, S, 2) / S,
             "uniform": torch.ones(C, S, 1) / S + torch.rand(C, S, 2) / S}[init]
        self.reduce = nn.Parameter(w)
        self.gamma, self.beta = nn.Parameter(torch.ones(C)), nn.Parameter(torch.zeros(C))
        self.activate = activate

    def normalize(self, x, H):
        S = x.shape[1]
        th = torch.bmm(x.permute(2, 0, 1), self.reduce).permute(1, 2, 0)  # B x 2 x C
        if self.activate:
            th = F.gelu(th)
        pl, ph = th[:, :1], th[:, 1:]
        xil = ((x - pl) ** 2).sum(1, keepdim=True) / (S - 1)
        xih = ((x - ph) ** 2).sum(1, keepdim=True) / (S - 1)
        xn = (x - pl) / torch.sqrt(xil + 1e-8) * self.gamma + self.beta
        return xn, dict(ph=ph, xih=xih)

    def denormalize(self, yn, st):
        return (yn - self.beta) / self.gamma * torch.sqrt(st["xih"] + 1e-8) + st["ph"]

    def aux_loss(self, y, yn, st):
        return F.mse_loss(st["ph"], y.mean(1, keepdim=True))


def main_freq_part(x, k):
    """the k largest-magnitude rFFT components of x (B x S x C, along S): (x - main, main)."""
    xf = torch.fft.rfft(x, dim=1)
    idx = torch.topk(xf.abs(), min(k, xf.shape[1]), dim=1).indices
    main = torch.fft.irfft(xf * torch.zeros_like(xf.real).scatter_(1, idx, 1.0), n=x.shape[1], dim=1)
    return x - main, main


class FAN(nn.Module):
    """the top-k frequency components of the input (its non-stationary main part) are removed; an MLP predicts their
    continuation over the horizon from the main part and the input; the forecast = y_n + the predicted main part."""

    def __init__(self, S, H, C, topk=20):
        super().__init__()
        self.k = topk
        self.freq = nn.Sequential(nn.Linear(S, 64), nn.ReLU())
        self.all = nn.Sequential(nn.Linear(64 + S, 128), nn.ReLU(), nn.Linear(128, H))

    def normalize(self, x, H):
        xn, main = main_freq_part(x, self.k)
        t = lambda v: v.permute(0, 2, 1)  # noqa: E731
        pm = t(self.all(torch.cat([self.freq(t(main)), t(x)], -1)))[:, :H]
        return xn, dict(main=pm)

    def denormalize(self, yn, st):
        return yn + st["main"]

    def aux_loss(self, y, yn, st):
        res, main = main_freq_part(y, self.k)
        return F.mse_loss(st["main"], main) + F.mse_loss(yn, res)


def build(name, S, H, C, g):
    """g(key, default): the model config. None for 'none'."""
    assert name in PLUGINS, f"plugin_norm must be one of {PLUGINS}, got {name}"
    if name == "san":
        return SAN(S, H, C, int(g("plug_period", 12)), int(g("plug_hidden", 512)))
    if name == "dishts":
        return DishTS(S, H, C, str(g("plug_dish_init", "standard")))
    if name == "fan":
        return FAN(S, H, C, int(g("plug_topk", 20)))
    return None
