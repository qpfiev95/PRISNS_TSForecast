"""
TSv6 v620: LSA, learnable statistics analysis with uncertainty (norm: lsa; design docs/reports/statistic_proposed.docx,
log test/analysis_v6/tsv6_research.md section 8; decisions D1-D9 there).

  1 segments   (D1, D2) hard, contiguous segments of the window: greedy binary segmentation of the coarsest MSPR view
               X_0 on a grid of l_min steps, M <= M_max; a split is kept while its SSE gain on X_0 exceeds the BIC
               penalty bic sigma_e^2 log S (sigma_e: the noise std from the MAD of the increments of x). Slot 0 = the
               last segment = the current regime.
  2 Q_in       per variable: m0, s0 (RevIN: the window mean / std) and per segment k: m_k, s_k, u_k; u_k = the von
               Neumann ratio / 2 = sum (x_t+1 - x_t)^2 / (n - 1) / (2 s_k^2) ~ 1 - rho_1 (D3: 0 persistent, 1 noise).
  3 f_norm     (D4) regime-shrunk RevIN on the M groups:
                 mu_k = m0 + alpha_m w_k (m_k - m0),  log sigma_k = log s0 + alpha_s w_k log(s_k / s0),
                 w_k = tau^2 / (tau^2 + v_k): the empirical-Bayes reliability of the segment mean, v_k = s_k^2 / n_eff,k,
                 n_eff = n u / (2 - u) (AR(1): n (1 - rho) / (1 + rho)), tau^2 = the spread of the segment means
                 beyond their sampling variance. One segment (M = 1) or no spread beyond the noise (w = 0) = RevIN;
                 exact inverse x = mu_k + sigma_k x~; shift / scale equivariant (w, u are scale-free).
  4 f_qpred    (D5, D6) at the end of the last input segment, from Q_in only: a tiny cross-attention, the queries =
               the anchor (last segment) token + lead splines of the M_pred future groups (M_pred = ceil(M_max H / S):
               > M_max when H > S; the group length ~ S / M_max; horizon-free weights), the keys = the scale-free
               Q_in tokens. Its output layer is zero: the start = the hold of the current regime.
  5 denorm     (D7) at the last stage: y = m_out(tau) + s_out(tau) g(tau) z, g = 1 / (1 + gamma u_out(tau)^2)
               (gamma >= 0 per variable, start 0: the gate shrinks the detail where the regime is noise-like).
               m_out = m_A + s0 B tanh(D_m / B), m_A = m0 + w_0 (m_0 - m0) (the regime anchor), s_out = sigma_0 e^(D_s),
               u_out = u_0 + D_u.
  v625 (lsa_nonstat) the non-stationarity v in [0, 1] of a bin: the adjusted R^2 of a linear trend inside it
               (trend_share; 0 = one mean describes the bin, -> 1 = the bin's variance is drift; shift / scale / sign
               invariant). Input: v on equal l_min-step bins (bin_slots), a token feature per segment (the mean over
               its bins) and globally; f_qpred predicts v per future group (4th output, even under parity), the
               gate becomes g = 1 / (1 + gamma (u (1 - v))^2) (only the stationary part of a noise-like bin is shrunk).
  v627         QPred.forward(return_h) exposes the trunk for the affine (odd by construction) level head;
               periodic_basis = the harmonics passed by the periodic-aware owner centring (lsa_centre periodic).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components.frame import lead_splines

N_TOK = 7  # Q_in token features: (m_k - m0) / s0, log(s_k / s0), u_k, w_k, log1p(age / l_min), log(n / l_min), global


def bic_segments(x0, sig2, m_max, G, bic):
    """1: x0: N x T (the coarse view, T = K G), sig2: N (the noise variance) -> slot: N x T long (0 = the last
    segment), M: N (the segment count). Greedy binary segmentation on the l_min grid (fixed iteration count: no
    data-dependent control flow)."""
    N, T = x0.shape
    K = T // G
    dev = x0.device
    s1 = F.pad(x0.reshape(N, K, G).sum(2).cumsum(1), (1, 0))
    s2 = F.pad(x0.pow(2).reshape(N, K, G).sum(2).cumsum(1), (1, 0))

    def sse(a, b):
        d = s1.gather(1, b) - s1.gather(1, a)
        return s2.gather(1, b) - s2.gather(1, a) - d * d / ((b - a) * G).to(x0.dtype)

    pen = bic * sig2 * math.log(T)
    ar = torch.arange(K + 1, device=dev)
    bnd = torch.zeros(N, K + 1, dtype=torch.bool, device=dev)
    bnd[:, 0] = True
    bnd[:, K] = True
    cand = ar[1:K].expand(N, K - 1)
    for _ in range(min(m_max, K) - 1):
        lo = torch.where(bnd, ar, torch.zeros_like(ar)).cummax(1).values[:, 1:K]  # the boundary left of b
        hi = torch.where(bnd, ar, torch.full_like(ar, K)).flip(1).cummin(1).values.flip(1)[:, 1:K]  # right of b
        gain = (sse(lo, hi) - sse(lo, cand) - sse(cand, hi)).masked_fill(bnd[:, 1:K], -float("inf"))
        best, b = gain.max(1)
        bnd.scatter_(1, (b + 1)[:, None], (best > pen)[:, None] | bnd.gather(1, (b + 1)[:, None]))
    idb = F.pad(bnd[:, 1:K].long().cumsum(1), (1, 0))  # N x K: the segment index per block (0 = the first)
    M = idb[:, -1] + 1
    return (M[:, None] - 1 - idb).repeat_interleave(G, 1), M


def slot_moments(v, slot, n_slot, floor):
    """v: N x T, slot: N x T long -> n, mean, std (floored), u (the von Neumann ratio / 2, in [0, 2]) per slot
    (N x n_slot; an empty slot: n 0, mean 0, std = floor, u 0)."""
    z = v.new_zeros(len(v), n_slot)
    n = z.scatter_add(1, slot, torch.ones_like(v))
    nc = n.clamp(min=1)
    m = z.scatter_add(1, slot, v) / nc
    var = (z.scatter_add(1, slot, v * v) / nc - m * m).clamp(min=0)
    s = torch.maximum(var.sqrt(), floor[:, None])
    same = (slot[:, 1:] == slot[:, :-1]).to(v.dtype)
    num = z.scatter_add(1, slot[:, 1:], v.diff(dim=1).pow(2) * same)
    npair = z.scatter_add(1, slot[:, 1:], same)
    u = (num / npair.clamp(min=1) / (2 * s * s)).clamp(0, 2)
    return n, m, s, u


def trend_share(v, slot, n_slot, floor):
    """v625: the non-stationarity of every slot (N x n_slot, in [0, 1]): the adjusted R^2 of a linear trend in time
    within the slot, max(0, (R^2 - 1 / (n - 1)) / (1 - 1 / (n - 1))) (white noise: E R^2 = 1 / (n - 1) -> 0), = the share
    of the slot's variance that is drift (a step in the middle: ~0.75). Slots with < 3 steps or no variance beyond
    1e-3 floor: 0. Centred in two passes (no cancellation in float32 at long leads). Invariant to shift, scale and sign."""
    N, T = v.shape
    z = v.new_zeros(N, n_slot)
    t = torch.arange(T, device=v.device, dtype=v.dtype).expand(N, T)
    n = z.scatter_add(1, slot, torch.ones_like(v))
    nc = n.clamp(min=1)
    vc = v - v.mean(1, keepdim=True)
    tt = t - (z.scatter_add(1, slot, t) / nc).gather(1, slot)
    yy = vc - (z.scatter_add(1, slot, vc) / nc).gather(1, slot)
    stt = z.scatter_add(1, slot, tt * tt)
    sty = z.scatter_add(1, slot, tt * yy)
    syy = torch.maximum(z.scatter_add(1, slot, yy * yy), n * (1e-3 * floor[:, None]) ** 2)
    r2 = (sty * sty / (stt.clamp(min=1e-12) * syy.clamp(min=1e-30))).clamp(0, 1)
    k = 1.0 / (n - 1).clamp(min=2)
    return torch.where(n >= 3, ((r2 - k) / (1 - k)).clamp(0, 1), torch.zeros_like(r2))


def slot_slope(v, slot, n_slot):
    """v731 slope: the least-squares slope of every slot (N x n_slot, data units per step; < 2 steps: 0)."""
    N, T = v.shape
    z = v.new_zeros(N, n_slot)
    t = torch.arange(T, device=v.device, dtype=v.dtype).expand(N, T)
    n = z.scatter_add(1, slot, torch.ones_like(v))
    nc = n.clamp(min=1)
    tt = t - (z.scatter_add(1, slot, t) / nc).gather(1, slot)
    vv = v - (z.scatter_add(1, slot, v) / nc).gather(1, slot)
    sty, stt = z.scatter_add(1, slot, tt * vv), z.scatter_add(1, slot, tt * tt).clamp(min=1e-12)
    return torch.where(n >= 2, sty / stt, torch.zeros_like(sty))


BIC_SHIFT = True  # rev 4 default: the labels / c_in = the description-length posterior (set from lsa_shift)


def shift_T(ma, sa, na, ua, mb, sb, nb, ub):
    """v731 shift statistic between two stretches a, b (any shape; mean, std, size, u = von Neumann ratio / 2): the likelihood-ratio
    chi-square with 2 degrees of freedom, T = z_m^2 + z_s^2, z_m = (m_a - m_b) / (s sqrt(1/n_a + 1/n_b)) (the mean), z_s =
    log(s_a / s_b) / sqrt(1/(2 n_a) + 1/(2 n_b)) (the scale); the sizes are the AR(1) effective ones (n u / (2 - u)). Under 'no
    shift' T ~ chi2_2, so p = exp(-T / 2) is the exact p-value (uniform on [0, 1]); a stretch with < 2 steps: T = 0."""
    ea = torch.minimum((na * ua / (2 - ua).clamp(min=1e-3)).clamp(min=1), na.clamp(min=1))
    eb = torch.minimum((nb * ub / (2 - ub).clamp(min=1e-3)).clamp(min=1), nb.clamp(min=1))
    s2 = 0.5 * (sa * sa + sb * sb)
    zm = (ma - mb).pow(2) / (s2 * (1 / ea + 1 / eb))
    zs = torch.log(sa / sb).pow(2) / (0.5 / ea + 0.5 / eb)
    return torch.where((na >= 2) & (nb >= 2), (zm + zs).clamp(max=200.0), torch.zeros_like(zm))


def shift_evidence(ma, sa, na, ua, mb, sb, nb, ub):
    """rev 4 (novel c1 / c2 algorithm): the description-length evidence E (nats) that two stretches a, b are two regimes and not one.
    Gaussian codes: E = n_a log(s_p / s_a) / 2 + ..., i.e. E = [ (e_a + e_b) log s_p^2 - e_a log s_a^2 - e_b log s_b^2 ] / 2 - log(e_a + e_b),
    s_p^2 = the POOLED variance (within + the between-means term), e = the AR(1) effective sizes (n u / (2 - u)); the penalty log(e_a + e_b) =
    the BIC price of the 2 extra parameters (a mean and a scale). sigmoid(E) = the BIC posterior P(two regimes | data), equal priors: a
    label with no significance level, the same criterion as the greedy groups (bic_segments); it grows with the shift in sigmas AND with the
    sample size, and it is symmetric in a <-> b. A stretch with < 2 steps: E = -inf (no evidence)."""
    ea = torch.minimum((na * ua / (2 - ua).clamp(min=1e-3)).clamp(min=1), na.clamp(min=1))
    eb = torch.minimum((nb * ub / (2 - ub).clamp(min=1e-3)).clamp(min=1), nb.clamp(min=1))
    e = ea + eb
    sp2 = (ea * sa * sa + eb * sb * sb) / e + ea * eb / (e * e) * (ma - mb).pow(2)
    ev = 0.5 * (e * torch.log(sp2) - ea * torch.log(sa * sa) - eb * torch.log(sb * sb)) - torch.log(e)
    return torch.where((na >= 2) & (nb >= 2), ev.clamp(-30.0, 30.0), torch.full_like(ev, -30.0))


def split_evidence(v, slot, n_slot, floor, fracs=(0.25, 0.5, 0.75)):
    """rev 4 (novel c2 / c_in): the evidence of a SHIFT INSIDE every slot = the max over candidate split positions (fractions of the slot) of
    shift_evidence between the two parts, minus log(#splits) (the multiplicity price): a change-point scan, so a shift anywhere in the bin
    is seen (the halves test saw only a shift at the middle). -> E (N x n_slot), ok (the slot has >= 4 steps)."""
    N, S = v.shape
    uc = v - v.mean(1, keepdim=True)
    t = torch.arange(S, device=v.device, dtype=v.dtype).expand(N, S)
    z0 = v.new_zeros(N, n_slot)
    t0 = z0.new_full((N, n_slot), 1e9).scatter_reduce(1, slot, t, "amin", include_self=True)
    t1 = z0.new_full((N, n_slot), -1e9).scatter_reduce(1, slot, t, "amax", include_self=True)
    ug = slot_moments(uc, slot, n_slot, floor)[3]
    best = None
    for f in fracs:
        tc = (t0 + f * (t1 - t0)).gather(1, slot)
        n2, m2, s2, u2 = (x.view(N, n_slot, 2) for x in slot_moments(uc, slot * 2 + (t > tc).long(), 2 * n_slot, floor))
        ev = shift_evidence(m2[..., 0], s2[..., 0], n2[..., 0], ug, m2[..., 1], s2[..., 1], n2[..., 1], ug)
        best = ev if best is None else torch.maximum(best, ev)
    n = z0.scatter_add(1, slot, torch.ones_like(v))
    return best - math.log(len(fracs)), n >= 4


def half_shift_T(v, slot, n_slot, floor):
    """v731 within-slot shift: T (N x n_slot) of shift_T between the first and the second half of every slot, ok (both halves
    >= 2 steps)."""
    N, S = v.shape
    uc = v - v.mean(1, keepdim=True)
    t = torch.arange(S, device=v.device, dtype=v.dtype).expand(N, S)
    z0 = v.new_zeros(N, n_slot)
    n = z0.scatter_add(1, slot, torch.ones_like(v))
    tc = (z0.scatter_add(1, slot, t) / n.clamp(min=1)).gather(1, slot)
    n2, m2, s2, u2 = (x.view(N, n_slot, 2) for x in slot_moments(uc, slot * 2 + (t > tc).long(), 2 * n_slot, floor))
    ug = slot_moments(uc, slot, n_slot, floor)[3]  # n_eff from the whole slot's persistence (the halves' own u is too noisy: AR(0.9) rejected 28 % at the 5 % level, 8.5 % now)
    T = shift_T(m2[..., 0], s2[..., 0], n2[..., 0], ug, m2[..., 1], s2[..., 1], n2[..., 1], ug)
    return T, (n2 >= 2).all(-1)


def group_conf(u, slot, n_slot, floor):
    """v731 c_in: the confidence that a group is one stationary stretch (mean and std), from the input alone (N x n_slot, in
    [0, 1]) = the p-value exp(-T / 2) of the shift test between the group's two halves (half_shift_T). It is the input-side twin of
    the output labels c1 / c2 (the same test, 5 % level): c_in < 0.05 = a significant shift inside the group. Groups with a half
    < 2 steps: 1 (no evidence against)."""
    if BIC_SHIFT:  # rev 4: 1 - P(a shift inside the group), the change-point scan posterior
        ev, ok = split_evidence(u, slot, n_slot, floor)
        return torch.where(ok, 1 - torch.sigmoid(ev), torch.ones_like(ev))
    T, ok = half_shift_T(u, slot, n_slot, floor)
    return torch.where(ok, torch.exp(-0.5 * T), torch.ones_like(T))


def bin_slots(S, G, device):
    """v625: equal G-step input bins counted from the window end (0 = the last bin; the first bin is partial when G does
    not divide S) -> the bin of every step (S, long), the bin count."""
    return (S - 1 - torch.arange(S, device=device)) // G, -(-S // G)


def lsa_stats(u, slot, n_slot, floor, robust=False):
    """2 + the reliability weights of 3. u: N x S (any offset), slot: N x S -> dict: m0, s0 (N), per slot n, m (centred:
    m_k - m0), s, u, w, valid (N x n_slot), age (steps from the segment centre to the last step), u_all (the window's u,
    N)."""
    N, S = u.shape
    m0 = u.mean(1)
    uc = u - m0[:, None]  # centred: no cancellation in E v^2 - (E v)^2
    s0 = torch.maximum(uc.std(1, unbiased=False), floor)
    n, m, s, uk = slot_moments(uc, slot, n_slot, floor)
    if robust:  # v731 lsa9: the regime location / scale as the median / MAD (the L1-optimal location), not mean / std
        sel = slot[:, None, :] == torch.arange(n_slot, device=u.device)[None, :, None]  # N x n_slot x S
        X = torch.where(sel, uc[:, None, :], torch.full_like(uc[:, None, :], float("nan")))
        med = torch.nanmedian(X, dim=-1).values
        mad = 1.4826 * torch.nanmedian((X - med[..., None]).abs(), dim=-1).values
        empty = n == 0
        m = torch.where(empty, torch.zeros_like(med), med)
        s = torch.maximum(torch.where(empty, floor[:, None].expand_as(mad), mad), floor[:, None])
    _, _, _, u_all = slot_moments(uc, torch.zeros_like(slot), 1, floor)
    valid = n > 0
    vf = valid.to(u.dtype)
    t = torch.arange(S, device=u.device, dtype=u.dtype).expand(N, S)
    age = (S - 1) - u.new_zeros(N, n_slot).scatter_add(1, slot, t) / n.clamp(min=1)
    # 3: the empirical-Bayes reliability of the segment means (AR(1) effective size from u ~ 1 - rho_1)
    neff = torch.minimum((n * uk / (2 - uk).clamp(min=1e-3)).clamp(min=1), n.clamp(min=1))
    v = s * s / neff
    Mv = vf.sum(1)
    mbar = (m * vf).sum(1) / Mv
    between = ((m - mbar[:, None]).pow(2) * vf).sum(1) / (Mv - 1).clamp(min=1)
    tau2 = (between - (v * vf).sum(1) / Mv).clamp(min=0) * (Mv > 1).to(u.dtype)
    w = tau2[:, None] / (tau2[:, None] + v) * vf
    return dict(m0=m0, s0=s0, n=n, m=m, s=s, u=uk, w=w, valid=valid, age=age, u_all=u_all[:, 0])


def lsa_nonstat(u, slot, n_slot, G, floor):
    """v625: v on the equal G-step input bins (trend_share), then per segment the mean over its steps' bins (N x n_slot;
    segment boundaries lie on the bin grid, so it is the mean over its bins; empty slots 0) and over the window (N)."""
    N, S = u.shape
    blk, K = bin_slots(S, G, u.device)
    blk = blk.expand(N, S)
    vs = trend_share(u, blk, K, floor).gather(1, blk)  # N x S: the v of each step's bin
    z = u.new_zeros(N, n_slot)
    n = z.scatter_add(1, slot, torch.ones_like(u))
    return z.scatter_add(1, slot, vs) / n.clamp(min=1), vs.mean(1)


def lsa_tokens(q, S, G):
    """the scale-free Q_in tokens (N x (n_slot + 1) x N_TOK (+ 1 with v625's v)): the slots (0 = the last segment; empty
    slots = 0), then the global token (the whole window)."""
    s0 = q["s0"][:, None]
    vf = q["valid"].to(s0.dtype)
    feats = [q["m"] / s0, torch.log(q["s"] / s0), q["u"], q["w"], torch.log1p(q["age"] / G),
             torch.log(q["n"].clamp(min=1) / G), torch.zeros_like(s0).expand_as(vf)]
    z = torch.zeros_like(q["u_all"])
    gfeats = [z, z, q["u_all"], z, torch.full_like(z, math.log1p((S - 1) / 2 / G)), torch.full_like(z, math.log(S / G)),
              torch.ones_like(z)]
    if "v" in q:  # v625: the non-stationarity, the last feature (even: unchanged by the parity mirror)
        feats.append(q["v"])
        gfeats.append(q["v_all"])
    slots = torch.stack(feats, 2) * vf[..., None]
    glob = torch.stack(gfeats, 1)
    return torch.cat([slots, glob[:, None]], 1).clamp(-10, 10)


def future_groups(H, S, m_max, device, dtype):
    """D4: M_pred = ceil(M_max H / S) future groups of ~S / M_max steps -> M_pred, the group of each lead (H, long),
    the group centre leads (M_pred)."""
    n = max(1, math.ceil(m_max * H / S))
    n = min(n, H)
    idx = torch.arange(H, device=device) * n // H
    tau = torch.arange(1, H + 1, device=device, dtype=dtype)
    c = torch.zeros(n, device=device, dtype=dtype).index_add(0, idx, tau)
    cnt = torch.zeros(n, device=device, dtype=dtype).index_add(0, idx, torch.ones_like(tau))
    return n, idx, c / cnt


def mean_preserving_path(idx, n, H, device, dtype):
    """v622 LSA-out: W (H x n) such that the path W m is piecewise linear between the group centres (constant
    beyond the first / last centre) and its mean over every future group j is exactly m_j (the area-preserving
    interpolant: knots k = A^-1 m, A_ij = the mean over group i of the hat function of centre j; A is tridiagonal
    and diagonally dominant)."""
    if n == 1:
        return torch.ones(H, 1, device=device, dtype=dtype)
    t = torch.arange(H, dtype=torch.float64)
    ii = idx.cpu()
    cnt = torch.zeros(n, dtype=torch.float64).index_add(0, ii, torch.ones(H, dtype=torch.float64))
    c = torch.zeros(n, dtype=torch.float64).index_add(0, ii, t) / cnt  # the group centres
    hat = torch.zeros(H, n, dtype=torch.float64)  # the piecewise-linear basis, constant outside [c_0, c_n-1]
    for j in range(n):
        left = (t - c[j - 1]) / (c[j] - c[j - 1]) if j > 0 else torch.ones(H, dtype=torch.float64)
        right = (c[j + 1] - t) / (c[j + 1] - c[j]) if j < n - 1 else torch.ones(H, dtype=torch.float64)
        hat[:, j] = torch.where(t <= c[j], left, right).clamp(0, 1)
    A = torch.zeros(n, n, dtype=torch.float64).index_add(0, ii, hat) / cnt[:, None]
    return (hat @ torch.linalg.inv(A)).to(device=device, dtype=dtype)


def group_mean(v, idx, n):
    """v: N x H, idx: H (the group of each lead) -> N x n."""
    cnt = torch.zeros(n, device=v.device, dtype=v.dtype).index_add(0, idx, torch.ones_like(v[0]))
    return v.new_zeros(len(v), n).index_add(1, idx, v) / cnt


def lead_bin(tau, n_bins, base=16.0):
    """the horizon-free lead bin of a lead (group centre): floor(log2(tau / base)) + 1 in [0, n_bins - 1]."""
    return (torch.log2(tau.clamp(min=1.0) / base).floor() + 1).clamp(0, n_bins - 1).long()


def calib_gains(mom, ridge=1e-3):
    """v622: the least-squares gains of the two level corrections from their running moments.
    mom: ... x 5 = E[a_q^2], E[a_q a_z], E[a_z^2], E[a_q r], E[a_z r] (r: the closed-form level's residual, a_q: the
    f_qpred correction, a_z: the decoder's group level; all in s0 units) -> ... x 2 = (rho_q, rho_z) in [0, 1]."""
    qq, qz, zz, qr, zr = mom.unbind(-1)
    eps = ridge * (qq + zz) / 2 + 1e-12
    qq, zz = qq + eps, zz + eps
    det = qq * zz - qz * qz
    rq = (zz * qr - qz * zr) / det
    rz = (qq * zr - qz * qr) / det
    return torch.stack([rq, rz], -1).clamp(0, 1)


class QPred(nn.Module):
    """4 f_qpred: tokens N x n_tok x n_feat (slot 0 = the anchor), valid N x n_tok, tau: M_pred group centre leads ->
    N x M_pred x n_out (the level change in s0, the log-scale change, the u change (, v625: the logit change of v));
    zero output at the start.
    v625 revision: extra_in input features beyond N_TOK get zero weights and extra_out outputs beyond the first three
    are appended without random draws (the initial weights and the random stream = the v624 module's); detach_extra:
    the extra outputs read the trunk without gradient into it (their loss trains only their own read-out row)."""

    def __init__(self, d=16, heads=2, n_lead=6, tau_max=4096.0, n_feat=N_TOK, n_out=3, extra_in=0, extra_out=0,
                 detach_extra=False):
        super().__init__()
        assert d % heads == 0
        self.h, self.n_lead, self.tau_max = heads, n_lead, tau_max
        self.n_main, self.detach_extra = n_out - extra_out, bool(detach_extra and extra_out)
        self.tok = nn.Linear(n_feat - extra_in, d)
        if extra_in:  # zero columns, no random draws
            self.tok.weight = nn.Parameter(torch.cat([self.tok.weight.data, self.tok.weight.data.new_zeros(d, extra_in)], 1))
            self.tok.in_features = n_feat
        self.kv = nn.Linear(d, 2 * d)
        self.q_anchor = nn.Linear(d, d)
        self.q_lead = nn.Linear(n_lead, d)
        self.o = nn.Linear(d, d)
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.Linear(d, self.n_main)
        self.out.weight = nn.Parameter(torch.zeros(n_out, d))
        self.out.bias = nn.Parameter(torch.zeros(n_out))
        self.out.out_features = n_out

    def forward(self, tokens, valid, tau, return_h=False):
        """-> N x M_pred x n_out (return_h, v627: also the trunk features h, N x M_pred x d, for the affine level
        head)."""
        N, n_tok, _ = tokens.shape
        h = self.tok(tokens)  # N x n_tok x d
        d = h.shape[-1]
        dh = d // self.h
        k, v = self.kv(h).chunk(2, -1)
        q = self.q_anchor(h[:, 0])[:, None] + self.q_lead(lead_splines(tau, self.n_lead, tau_max=self.tau_max))[None]
        J = q.shape[1]
        qh = q.view(N, J, self.h, dh).transpose(1, 2)  # N x h x J x dh
        kh, vh = (t.view(N, n_tok, self.h, dh).transpose(1, 2) for t in (k, v))
        sc = qh @ kh.transpose(-1, -2) / math.sqrt(dh)
        sc = sc.masked_fill(~valid[:, None, None], -1e9)
        x = q + self.o((sc.softmax(-1) @ vh).transpose(1, 2).reshape(N, J, d))
        x = x + self.ffn(self.ln1(x))
        h = self.ln2(x)
        if not self.detach_extra:
            out = self.out(h)
        else:
            k, W, b = self.n_main, self.out.weight, self.out.bias
            out = torch.cat([F.linear(h, W[:k], b[:k]), F.linear(h.detach(), W[k:], b[k:])], -1)
        return (out, h) if return_h else out


class CalNet(nn.Module):
    """v731 f_LSA (tiny transformer, ~11k parameters at d 24): per variable, the input tokens = the M group tokens + the global token
    (reg: N x (M + 1) x n_reg: mean, log std, slope, position, length, global flag (, c_in); the position also as sinusoids of the
    group's middle step (pos, steps from the window end) and the variable's spatial embedding vpos (the encoder's pos_v input)) ->
    one self-attention layer over the tokens -> n_g equal future bins as queries (horizon-free lead splines + the variable + the
    last group's context) cross-attend the tokens -> N x n_g x n_out raw outputs (zero-started: level change, log-scale change,
    logit c1 (shift to the previous bin), logit c2 (shift inside the bin) (, u_b, s_p logit)). A variable is its own sequence: its
    statistics are already in variable space (no token-to-variable projection)."""

    def __init__(self, d=24, heads=2, n_lead=6, tau_max=4096.0, n_reg=6, patch=0, n_out=4):
        super().__init__()
        self.n_lead, self.tau_max = n_lead, tau_max
        self.emb_r = nn.Linear(n_reg, d)
        self.emb_t = nn.Linear(16, d)
        self.emb_v = nn.Linear(32, d)
        self.emb_p = nn.Linear(patch + 1, d) if patch else None
        self.ln_e, self.ln_f, self.ln_d, self.ln_o = (nn.LayerNorm(d) for _ in range(4))
        self.sa = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffe = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.q_lead = nn.Linear(n_lead, d)
        self.q_ctx = nn.Linear(d, d)
        self.ca = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffd = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.out = nn.Linear(d, n_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, reg, valid, raw, tau, vpos, pos):
        from models.components.net import step_pe
        ev = self.emb_v(vpos)[:, None]
        h = self.emb_r(reg) + self.emb_t(step_pe(pos, 8)) + ev
        pad = ~valid
        if raw is not None:
            h = torch.cat([h, self.emb_p(raw)], 1)
            pad = torch.cat([pad, torch.zeros(raw.shape[:2], dtype=torch.bool, device=raw.device)], 1)
        x = self.ln_e(h)
        h = h + self.sa(x, x, x, key_padding_mask=pad, need_weights=False)[0]
        h = h + self.ffe(self.ln_f(h))
        q = self.q_lead(lead_splines(tau, self.n_lead, tau_max=self.tau_max))[None] + self.q_ctx(h[:, 0])[:, None] + ev
        x = q + self.ca(q, h, h, key_padding_mask=pad, need_weights=False)[0]
        x = x + self.ffd(self.ln_d(x))
        return self.out(self.ln_o(x))


class CalRNN(nn.Module):
    """v731 b6: the tiny recurrent f_LSA (~9k parameters at d 24). A GRU reads the group tokens (global token first, then the groups
    from the oldest to the last: the state = the window's regime history), then a GRU cell rolls out over the n_g equal future bins:
    step input = lead embedding + the variable + the previous bin's predicted statistics, the state carries the input summary and
    what was already predicted. Same interface and zero-started output as CalNet."""

    def __init__(self, d=24, n_lead=6, tau_max=4096.0, n_reg=6, patch=0, n_out=4):
        super().__init__()
        self.n_lead, self.tau_max = n_lead, tau_max
        self.emb_r = nn.Linear(n_reg, d)
        self.emb_t = nn.Linear(16, d)
        self.emb_v = nn.Linear(32, d)
        self.emb_p = nn.Linear(patch + 1, d) if patch else None
        self.enc = nn.GRU(d, d, batch_first=True)
        self.cell = nn.GRUCell(d, d)
        self.q_lead = nn.Linear(n_lead, d)
        self.prev = nn.Linear(n_out, d)
        self.ln_o = nn.LayerNorm(d)
        self.out = nn.Linear(d, n_out)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, reg, valid, raw, tau, vpos, pos):
        from models.components.net import step_pe
        M = reg.shape[1] - 1
        order = [M] + list(range(M - 1, -1, -1))  # the global token, then the oldest group ... the last group (slot 0)
        ev = self.emb_v(vpos)
        x = (self.emb_r(reg) + self.emb_t(step_pe(pos, 8)) + ev[:, None])[:, order] * valid[:, order, None].to(reg.dtype)
        if raw is not None:
            x = torch.cat([x, self.emb_p(raw)], 1)
        h = self.enc(x)[1][0]
        lead = self.q_lead(lead_splines(tau, self.n_lead, tau_max=self.tau_max))
        prev = reg.new_zeros(len(reg), self.out.out_features)
        outs = []
        for j in range(len(tau)):
            h = self.cell(lead[j][None] + ev + self.prev(prev), h)
            prev = self.out(self.ln_o(h))
            outs.append(prev)
        return torch.stack(outs, 1)


def periodic_basis(H, periods, G, n_harm, device, dtype):
    """v627 F5: the zero-mean harmonics of the detected periods over the leads 1..H that the 16-step group centring
    removes: per period P with H >= 2 P (at least two cycles: no level leak), harmonics k = 1..n_harm with P / k >= 2 G
    (shorter ones pass the group centring anyway); sin / cos columns centred over the leads (the projection has zero mean
    over the horizon). -> (Phi: H x K, Q: H x K) with the projection d -> (d Q) Phi^T, or None (no such harmonic)."""
    t = torch.arange(1, H + 1, dtype=torch.float64)
    cols = []
    for P in periods:
        P = int(P)
        if P <= 0 or H < 2 * P:
            continue
        for k in range(1, n_harm + 1):
            if P / k < 2 * G:
                break
            w = 2 * math.pi * k * t / P
            cols += [torch.sin(w), torch.cos(w)]
    if not cols:
        return None
    Phi = torch.stack(cols, 1)
    Phi = Phi - Phi.mean(0, keepdim=True)
    A = Phi.T @ Phi
    A = A + 1e-6 * A.diagonal().mean() * torch.eye(len(A), dtype=torch.float64)
    Q = Phi @ torch.linalg.inv(A)
    return Phi.to(device=device, dtype=dtype), Q.to(device=device, dtype=dtype)
