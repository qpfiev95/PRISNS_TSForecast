"""
TSv6 (v600 = a copy of components/v5_frame.py at v527), steps 0, 1, 2 and 7. TSv5 round 20, steps 0, 1, 2 and 7 (design: test/analysis_v5/tsv5_r20_review.md, section "R20 final design").

  0 MSPR          5 cumulative low-pass views of a series (log-spaced cuts, period S -> 2); transform dct (mirror
                  extension: no wrap-around at the window end) or dft_ramp (rFFT minus the end-point ramp). Used for
                  the statistics, the stage labels and the band filter of the stage outputs (view(u, s)).
  1 statistics    nested windows S/8, S/4, S/2, S (+ blocks of S/8 for the history of the mean / std). N_s = 2: the
                  shifts of the nested means / stds; N_s > 2 adds the end level, the fluctuation of the block means /
                  stds, robust skew (Bowley) and tail ratio; MSPR (b) adds the band shares and the view scales.
  2 frame         constant per 16-step segment and variable: m_k = ref + alpha_m (mu_k - ref),
                  log s_k = log sigma + alpha_s (log sigma_k - log sigma); ref = mu (N_s = 2) or the filtered level
                  (N_s > 2: weights kappa (1 - kappa)^age, kappa started at the closed-form Kalman gain). N_s > 2 also
                  removes a seasonal template first (<= 2 periods from the training ACF, phased by t0, amplitude
                  gamma). alpha = 0 = RevIN.
  7 prediction    the future frame per 16-step segment from the same family and the same alpha (synchronised with
                  the norm); the segment statistics = hold + a zero-initialised change (StatPredictor); the template
                  at the future phases.
"""
import math

import torch
import torch.nn as nn

TAIL_GAUSS = 3.2897 / 1.3490  # (q95 - q05) / (q75 - q25) of a Gaussian


# ---------------------------------------------------------------------------------------------- 0 MSPR
class MSPR(nn.Module):
    """L stage cuts (rad / step): periods S (2 / S)^(k / L), k = 1..L-1, then pi. views(u) -> [X_0, .., X_{L-1} = u]."""
    TRANSFORMS = ("dct", "dft_ramp")

    def __init__(self, S, L=5, transform="dct"):
        super().__init__()
        assert transform in self.TRANSFORMS, f"mspr_transform must be one of {self.TRANSFORMS}, got {transform}"
        self.L, self.transform = L, transform
        c = [2 * math.pi / (S * (2.0 / S) ** (k / L)) for k in range(1, L)]
        self.register_buffer("cuts", torch.tensor(c + [math.pi]))

    @torch.no_grad()
    def fit_energy_cuts(self, u):
        """rev 4 (the energy principle): the L - 1 cuts at which the cumulative DCT energy of the (window-standardised) training inputs u
        (N x T) reaches k / L of its non-DC total, k = 1..L-1: every stage band holds the same energy (the geometric default puts
        most of the energy of a 1/f series into the first bands). Minimum spacing = one DCT bin; returns the periods (steps)."""
        N, T = u.shape
        z = (u - u.mean(1, keepdim=True)) / u.std(1, keepdim=True).clamp(min=1e-6)
        P = torch.fft.rfft(torch.cat([z, z.flip(1)], 1), dim=1).abs().pow(2).mean(0)[1:]  # bins 1..T: w_j = pi j / T
        cum = P.cumsum(0) / P.sum().clamp(min=1e-12)
        j = [int(torch.searchsorted(cum, torch.tensor(k / self.L, device=cum.device, dtype=cum.dtype)).item()) + 2 for k in range(1, self.L)]
        for i in range(len(j)):  # strictly increasing, inside (0, T]
            j[i] = max(j[i], (j[i - 1] + 1) if i else 2)
        top = T - (self.L - 1)
        j = [min(v, top + i) for i, v in enumerate(j)]
        c = [math.pi * v / T for v in j]
        self.cuts.copy_(torch.tensor(c + [math.pi], dtype=self.cuts.dtype, device=self.cuts.device))
        return [round(2 * math.pi / x, 1) for x in c]

    def edges(self):
        """band edges in cycles / step: [0, f_1, .., f_{L-1}, 0.5]."""
        return [0.0] + [float(c) / (2 * math.pi) for c in self.cuts[:-1]] + [0.5]

    def views(self, u):
        """u: N x T -> L cumulative low-passes (the last = u)."""
        N, T = u.shape
        out = []
        if self.transform == "dct":
            e = torch.cat([u, u.flip(1)], 1)  # the mirror extension (DCT-II): continuous at both ends
            U = torch.fft.rfft(e, dim=1)
            w = 2 * math.pi * torch.arange(T + 1, device=u.device, dtype=u.dtype) / (2 * T)
            for c in self.cuts[:-1]:
                out.append(torch.fft.irfft(U * (w < float(c) - 1e-9).to(U.dtype), n=2 * T, dim=1)[:, :T])
        else:
            t = torch.arange(T, device=u.device, dtype=u.dtype) / max(T - 1, 1)
            ramp = u[:, :1] + (u[:, -1:] - u[:, :1]) * t
            U = torch.fft.rfft(u - ramp, dim=1)
            w = 2 * math.pi * torch.arange(T // 2 + 1, device=u.device, dtype=u.dtype) / T
            for c in self.cuts[:-1]:
                out.append(torch.fft.irfft(U * (w < float(c) - 1e-9).to(U.dtype), n=T, dim=1) + ramp)
        return out + [u]

    def view(self, u, k):
        """the single view k of u (N x T); k = L - 1 -> u."""
        if k >= self.L - 1:
            return u
        N, T = u.shape
        if self.transform == "dct":
            U = torch.fft.rfft(torch.cat([u, u.flip(1)], 1), dim=1)
            w = 2 * math.pi * torch.arange(T + 1, device=u.device, dtype=u.dtype) / (2 * T)
            return torch.fft.irfft(U * (w < float(self.cuts[k]) - 1e-9).to(U.dtype), n=2 * T, dim=1)[:, :T]
        t = torch.arange(T, device=u.device, dtype=u.dtype) / max(T - 1, 1)
        ramp = u[:, :1] + (u[:, -1:] - u[:, :1]) * t
        U = torch.fft.rfft(u - ramp, dim=1)
        w = 2 * math.pi * torch.arange(T // 2 + 1, device=u.device, dtype=u.dtype) / T
        return torch.fft.irfft(U * (w < float(self.cuts[k]) - 1e-9).to(U.dtype), n=T, dim=1) + ramp


# ------------------------------------------------------------------------------------------- 1 statistics
def nested(S):
    return [max(4, S // 8), max(4, S // 4), max(4, S // 2), S]


def quantiles(v, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    """v: N x T -> N x len(qs) (one sort)."""
    s = v.sort(1).values
    T = v.shape[1]
    out = []
    for q in qs:
        p = q * (T - 1)
        lo, fr = int(math.floor(p)), p - math.floor(p)
        hi = min(lo + 1, T - 1)
        out.append(s[:, lo] * (1 - fr) + s[:, hi] * fr)
    return torch.stack(out, 1)


def shape_stats(v, eps):
    """robust skew (Bowley) and log tail ratio / Gaussian. v: N x T, eps: N -> N x 2."""
    q = quantiles(v)
    iqr = (q[:, 3] - q[:, 1]).clamp(min=1e-12) + eps
    skew = (q[:, 3] + q[:, 1] - 2 * q[:, 2]) / iqr
    tail = torch.log(((q[:, 4] - q[:, 0]) + eps) / iqr / TAIL_GAUSS)
    return torch.stack([skew, tail.clamp(-3, 3)], 1)


def n_features(ext, mspr, L=5):
    """the scale-free statistics per variable: 6 shifts (+ 5 for N_s > 2) (+ 2 L for MSPR)."""
    return 6 + (5 if ext else 0) + (2 * L if mspr else 0)


def analyse(u, floor, ext, views=None):
    """step 1. u: N x S (one row per variable), floor: N (the scale floor), ext: N_s > 2, views: the MSPR views (b).
    -> dict: mu, sigma (N), e (N: the end level), feats (N x F, scale-free, clamped), r (N x L or None: the view
    scales / sigma)."""
    N, S = u.shape
    Ls = nested(S)
    m = torch.stack([u[:, -L:].mean(1) for L in Ls], 1)
    s = torch.stack([torch.maximum(u[:, -L:].std(1, unbiased=False), floor) for L in Ls], 1)
    mu, sig = m[:, -1], s[:, -1]
    f = [(m[:, :-1] - mu[:, None]) / sig[:, None], torch.log(s[:, :-1] / sig[:, None])]
    e = m[:, 0]  # a: the short-window level
    r = None
    if views is not None:
        e = views[0][:, -1]  # b: the coarse view at the window end (denoised end level)
    if ext:
        nb = Ls[0]
        k = S // nb
        blk = u[:, S - k * nb:].reshape(N, k, nb)
        bm = blk.mean(2)
        bs = torch.maximum(blk.std(2, unbiased=False), floor[:, None])
        v_mu = (bm.diff(dim=1) / sig[:, None]).pow(2).mean(1).sqrt() if k > 1 else torch.zeros_like(mu)
        v_sig = torch.log(bs).diff(dim=1).pow(2).mean(1).sqrt() if k > 1 else torch.zeros_like(mu)
        f += [((e - mu) / sig)[:, None], v_mu[:, None], v_sig[:, None], shape_stats(u, 1e-3 * sig)]
    if views is not None:
        D = [views[0] - views[0].mean(1, keepdim=True)] + [views[i] - views[i - 1] for i in range(1, len(views))]
        omega = torch.stack([torch.maximum(d.std(1, unbiased=False), 1e-3 * sig) for d in D], 1) / sig[:, None]
        r = torch.stack([torch.maximum(v.std(1, unbiased=False), 1e-3 * sig) for v in views], 1) / sig[:, None]
        f += [torch.log(omega), torch.log(r)]
    return dict(mu=mu, sigma=sig, e=e, feats=torch.cat(f, 1).clamp(-10, 10), r=r)


@torch.no_grad()
def kalman_gain(ser):
    """the steady-state gain of a local-level model per channel from the training series (T x C): the increments
    have variance q + 2 r and lag-1 autocovariance -r. A random walk (r = 0) -> 1 (the end level), noise -> 0."""
    d = ser.diff(dim=0)
    d = d - d.mean(0, keepdim=True)
    g0 = d.pow(2).mean(0)
    g1 = (d[1:] * d[:-1]).mean(0)
    r = (-g1).clamp(min=0)
    q = (g0 - 2 * r).clamp(min=1e-12)
    P = (q + torch.sqrt(q * q + 4 * q * r)) / 2
    return (P / (P + r)).clamp(0.0, 1.0)


@torch.no_grad()
def seriation(ser):
    """a fixed variable order from the training series (T x C): the Fiedler vector of the |correlation| graph of the
    increments (spectral ordering; neighbours move together). -> perm (C): rank -> channel."""
    T, C = ser.shape
    if C <= 2:
        return torch.arange(C, device=ser.device)
    d = ser.diff(dim=0).double()
    d = (d - d.mean(0)) / d.std(0).clamp(min=1e-12)
    W = (d.T @ d / len(d)).abs()
    W.fill_diagonal_(0)
    Lap = torch.diag(W.sum(1)) - W
    _, vec = torch.linalg.eigh(Lap)
    return torch.argsort(vec[:, 1]).to(ser.device)


def level_weights(kappa, S):
    """the filtered level as weights over the window (N x S, oldest first): kappa (1 - kappa)^age, the oldest step
    (1 - kappa)^(S - 1) (an EMA started at the first value; the weights sum to 1). kappa 1 -> the last value,
    kappa -> 0 -> a long memory."""
    age = torch.arange(S - 1, -1, -1, device=kappa.device, dtype=kappa.dtype)
    lk = torch.log1p(-kappa.clamp(max=1 - 1e-6))[:, None]
    w = kappa[:, None] * torch.exp(age * lk)
    return torch.cat([torch.exp((S - 1) * lk), w[:, 1:]], 1)


@torch.no_grad()
def detect_periods(ser, mask, n_max=2, thr=0.2, p_max=1008):
    """<= n_max periods from the channel-mean ACF of the detrended training series (T x C minus its centred moving
    average over 2 p_max + 1 steps, i.e. the slow trend removed; mask T = the covered rows): the highest local maxima
    >= thr. A multiple of a chosen period counts only if it beats both adjacent multiples (a longer cycle, e.g.
    168 = 7 x 24); the harmonics p / 2, p / 3 are skipped. -> list of ints."""
    T = len(ser)
    L = min(p_max + 2, T // 3)
    if L < 6:
        return []
    x = ser.double() * mask[:, None]
    W = min(2 * p_max + 1, T // 2)
    cs = torch.cat([torch.zeros(1, x.shape[1], dtype=x.dtype, device=x.device), x.cumsum(0)])
    cm = torch.cat([torch.zeros(1, dtype=x.dtype, device=x.device), mask.double().cumsum(0)])
    lo = torch.clamp(torch.arange(T, device=x.device) - W // 2, min=0)
    hi = torch.clamp(lo + W, max=T)
    ma = (cs[hi] - cs[lo]) / (cm[hi] - cm[lo]).clamp(min=1)[:, None]
    ok = mask.bool()
    d = torch.where(ok[:, None], x - ma, torch.zeros_like(x))
    n = 1 << (2 * T - 1).bit_length()
    ac = torch.fft.irfft(torch.fft.rfft(d, n=n, dim=0).abs().pow(2), n=n, dim=0)[:L + 1]
    cnt = torch.fft.irfft(torch.fft.rfft(ok.double(), n=n).abs().pow(2), n=n)[:L + 1].clamp(min=1)
    ac = ac / cnt[:, None]
    a = (ac / ac[:1].clamp(min=1e-12)).mean(1)
    cand = [l for l in range(4, L) if a[l] >= thr and a[l] > a[l - 1] and a[l] >= a[l + 1]]
    chosen = []
    for l in sorted(cand, key=lambda v: -float(a[v])):
        if len(chosen) == n_max:
            break
        bad = False
        for p in chosen:
            k = round(l / p)
            q = round(p / l) if l < p else 0
            if abs(l - p) <= 2 or (2 <= q < 4 and abs(p - q * l) <= 2):
                bad = True  # the same period, or a harmonic of it (p / 2, p / 3)
            elif k >= 2 and abs(l - k * p) <= 2:
                nb = [float(a[x]) for x in (round((k - 1) * p), round((k + 1) * p)) if 0 < x <= L]
                bad = bool(nb) and float(a[l]) <= max(nb) + 0.02
        if not bad:
            chosen.append(l)
    return chosen


@torch.no_grad()
def refine_period(ser, mask, t_abs, P, rad=None):
    """v624: the period P refined to the integer Q in P +- rad (rad = max(2, ceil(0.03 P))) whose phase-folded profile
    (t_abs mod Q) explains the largest share of the variance of the series minus its centred Q moving average (epoch
    folding: a period off by d slips the phase by T d / Q steps over T rows and smears the fitted profile; the ACF peak
    of a short lag window can sit a few steps off the true cycle). ser: T x C, mask: T, t_abs: T -> int."""
    rad = max(2, math.ceil(0.03 * P)) if rad is None else rad
    T = len(ser)
    x = (ser - ser[mask.bool()].mean(0)) / ser[mask.bool()].std(0).clamp(min=1e-12)
    x = x.double()
    m = mask.double()
    cs = torch.cat([torch.zeros(1, x.shape[1], dtype=x.dtype, device=x.device), (x * m[:, None]).cumsum(0)])
    cm = torch.cat([torch.zeros(1, dtype=x.dtype, device=x.device), m.cumsum(0)])
    best, best_e = P, -1.0
    for Q in range(max(4, P - rad), P + rad + 1):
        if 3 * Q > T:
            break
        lo = torch.clamp(torch.arange(T, device=x.device) - Q // 2, min=0)
        hi = torch.clamp(lo + Q, max=T)
        w = (mask.bool() & ((cm[hi] - cm[lo]) >= Q)).double()
        r = x - (cs[hi] - cs[lo]) / (cm[hi] - cm[lo]).clamp(min=1)[:, None]
        ph = (t_abs % Q).long()
        num = torch.zeros(Q, x.shape[1], dtype=x.dtype, device=x.device).index_add_(0, ph, r * w[:, None])
        den = torch.zeros(Q, dtype=x.dtype, device=x.device).index_add_(0, ph, w)
        prof = num / den.clamp(min=1)[:, None]
        e = float((den[:, None] * prof.pow(2)).sum() / ((r.pow(2) * w[:, None]).sum()).clamp(min=1e-12))
        if e > best_e + 1e-9:
            best, best_e = Q, e
    return best


@torch.no_grad()
def fit_profiles(ser, mask, t_abs, periods, std):
    """the seasonal profiles (per channel, in units of the channel std, zero-mean), fitted one after the other: s_1 on
    the series minus its centred P_1 moving average, s_2 the same on the residual. ser: T x C, mask: T (covered rows),
    t_abs: T (absolute row index = the phase), std: C -> list of C x P tensors."""
    out, r = [], ser.clone()
    T = len(r)
    for P in periods:
        cs = torch.cat([torch.zeros(1, r.shape[1], device=r.device, dtype=r.dtype), (r * mask[:, None]).cumsum(0)])
        cm = torch.cat([torch.zeros(1, device=r.device, dtype=r.dtype), mask.cumsum(0)])
        lo = torch.clamp(torch.arange(T, device=r.device) - P // 2, min=0)
        hi = torch.clamp(lo + P, max=T)
        full = (cm[hi] - cm[lo]) >= P  # a complete covered cycle around t
        ma = (cs[hi] - cs[lo]) / (cm[hi] - cm[lo]).clamp(min=1)[:, None]
        w = (mask.bool() & full).to(r.dtype)
        ph = (t_abs % P).long()
        num = torch.zeros(P, r.shape[1], device=r.device, dtype=r.dtype).index_add_(0, ph, (r - ma) * w[:, None])
        den = torch.zeros(P, device=r.device, dtype=r.dtype).index_add_(0, ph, w).clamp(min=1)
        prof = (num / den[:, None]) / std[None]
        prof = prof - prof.mean(0, keepdim=True)
        out.append(prof.T.contiguous())
        r = r - std[None] * prof[ph]
    return out


@torch.no_grad()
def semivariogram(ser, mask, hmax):
    """gamma(h) = 1/2 E (x_{t+h} - x_t)^2 per channel over the covered pairs, h = 0..hmax (by FFT: the three
    correlations of m, m x, m x^2). ser: T x C, mask: T -> C x (hmax + 1)."""
    T = len(ser)
    hmax = min(hmax, T - 1)
    x = (ser - ser[mask.bool()].mean(0)).double() * mask[:, None].double()
    m = mask.double()[:, None]
    n = 1 << (2 * T - 1).bit_length()
    f = lambda v: torch.fft.rfft(v, n=n, dim=0)  # noqa: E731
    M, X, X2 = f(m), f(x), f(x * x)
    cc = lambda A, Bv: torch.fft.irfft(A.conj() * Bv, n=n, dim=0)[:hmax + 1]  # noqa: E731  sum_t a_t b_{t+h}
    pairs = cc(M, M).clamp(min=1)
    g = (cc(M, X2) + cc(X2, M) - 2 * cc(X, X)) / (2 * pairs)
    g[0] = 0
    return g.T.clamp(min=0).to(ser.dtype)


def kriging(g, S, H, nugget=1e-3):
    """K1 / K2 (R25): ordinary kriging of the leads 1..H from the window x_0..x_{S-1} under the semivariograms g
    (K x >= S + H, normalised: g(1) = 1): w(tau) = argmin Var(y_tau - w.x) s.t. sum w = 1 (shift and scale
    equivariant), one (S + 1) system per variogram. -> weights K x S x H, kriging variance K x H (units of g).
    Special cases: g constant for h > 0 -> the window mean (RevIN); g = h -> the last value; the local level -> EMA."""
    K = g.shape[0]
    i = torch.arange(S, device=g.device)
    G = g[:, (i[:, None] - i[None]).abs()] + nugget * torch.eye(S, device=g.device, dtype=g.dtype)  # K x S x S
    one = torch.ones(K, S, 1, device=g.device, dtype=g.dtype)
    A = torch.cat([torch.cat([G, one], 2), torch.cat([one.transpose(1, 2), torch.zeros_like(one[:, :1])], 2)], 1)
    lag = (S - 1 - i)[:, None] + torch.arange(1, H + 1, device=g.device)[None]  # S x H
    gl = g[:, lag]  # K x S x H
    Bm = torch.cat([gl, torch.ones(K, 1, H, device=g.device, dtype=g.dtype)], 1)
    w = torch.linalg.solve(A, Bm)[:, :S]  # K x S x H
    var = 2 * (w * gl).sum(1) - (w * (G @ w)).sum(1)
    return w, var


def extend_variogram(g, n):
    """g: K x L -> K x n (n > L: a linear tail with the mean slope of the last quarter, >= 0)."""
    L = g.shape[1]
    if n <= L:
        return g[:, :n]
    q = max(2, L // 4)
    slope = ((g[:, -1] - g[:, -q]) / (q - 1)).clamp(min=0)
    h = torch.arange(1, n - L + 1, device=g.device, dtype=g.dtype)
    return torch.cat([g, g[:, -1:] + slope[:, None] * h[None]], 1)


# ------------------------------------------------------------------------------------------- 2 frames
def segment_stats(v, n_seg, floor):
    """v: N x T, split into n_seg equal segments (T divisible) -> mean, std (N x n_seg)."""
    N, T = v.shape
    w = v.reshape(N, n_seg, T // n_seg)
    return w.mean(2), torch.maximum(w.std(2, unbiased=False), floor[:, None])


def frame(ref, sigma, mu_k, sig_k, a_m, a_s):
    """the frame of segments k from their statistics (the same family for the input and the future):
    m_k = ref + a_m (mu_k - ref), log s_k = log sigma + a_s (log sig_k - log sigma)."""
    m = ref[:, None] + a_m[:, None] * (mu_k - ref[:, None])
    s = sigma[:, None] * torch.exp((a_s[:, None] * torch.log(sig_k / sigma[:, None])).clamp(-10, 10))
    return m, s


# ------------------------------------------------------------------------------------------- 7 prediction
def lead_splines(tau, n=4, T0=24.0, tau_max=2000.0):
    """n cubic B-splines on u = log(1 + tau / T0), uniform knots over [0, log(1 + tau_max / T0)]; tau: (..) leads ->
    (.., n). Defined for any lead (horizon-free)."""
    u = torch.log1p(tau / T0)
    h = math.log1p(tau_max / T0) / max(n - 3, 1)
    x = (u[..., None] - (torch.arange(n, device=tau.device, dtype=tau.dtype) - 1) * h) / h
    x = x.abs()
    return torch.where(x < 1, 2 / 3 - x ** 2 + x ** 3 / 2, torch.where(x < 2, (2 - x) ** 3 / 6, torch.zeros_like(x)))


class StatPredictor(nn.Module):
    """P_out = hold + Delta: Delta_k = sum_j g_j(tau_k) MLP(features, own input summary)_j for every future segment k
    (lead centre tau_k); the last layer is zero (start = hold), shared across variables. Outputs per segment:
    the level change (in sigma), the log scale change and (N_s > 2) the segment's skew / log tail."""

    def __init__(self, n_in, n_out, hidden=64, n_basis=4):
        super().__init__()
        self.n_out, self.nb = n_out, n_basis
        self.mlp = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, n_out * n_basis))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, z, tau_k):
        """z: N x n_in, tau_k: n_seg leads -> N x n_seg x n_out."""
        c = self.mlp(z).view(len(z), self.n_out, self.nb)
        g = lead_splines(tau_k, self.nb)  # n_seg x nb
        return torch.einsum("nob,kb->nko", c, g)


# ------------------------------------------------------------------------------------------- token rule (R20)
def token_rows(C, S, P=16, stride=8, n_max=200, extra=0):
    """the input token grid: n_in = (S - P) // stride + 1 patches per row (anchored at the window end); P_c = the
    smallest number of adjacent (seriated) variables per patch with rows x (n_in + extra) <= n_max (extra: the
    segment statistics tokens per row, S2). -> n_in, P_c, rows."""
    n_in = max(1, (S - P) // stride + 1)
    P_c = max(1, math.ceil(C * (n_in + extra) / n_max))
    return n_in, P_c, math.ceil(C / P_c)


def lead_bins(H, L=16, first=48):
    """the lead bin of every future segment j (centre lead L j + (L + 1) / 2): 0 below `first`, then doubling
    ranges [first 2^(b-1), first 2^b). -> list (J = ceil(H / L)) of ints."""
    out = []
    for j in range(math.ceil(H / L)):
        c = L * j + (L + 1) / 2
        out.append(0 if c < first else int(math.floor(math.log2(c / first))) + 1)
    return out
