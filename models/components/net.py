"""
TSv6 (v600 = a copy of components/v5_net.py at v527), steps 3-6. TSv5 round 20, steps 3-6 (design: test/analysis_v5/tsv5_r20_review.md, section "R20 final design").

  3 embedding   ViT patches P_c x 16, stride 8, anchored at the window end: P_c adjacent (seriated) variables share a
                patch (fixed groups) when C x 11 > 200. Factorised: the mean over the P_c variables of
                (Linear(16 -> Cm) patch + the variable embedding + the local frame offsets) + the time position
                (+ M1: the phase of the detected periods). M2: one statistics token per row (LN + Linear of the
                row's global statistics), appended after the patch tokens.
  4 encoder     2 blocks of global attention over the N_in tokens; score bias = a cross-row bias (start -4) + the
                shared relative-time bias b(dt) (a small MLP of the signed lag, near-zero start).
  5 decoder     5 stages, each generating all N_out = rows x H / 16 future tokens:
                  X_i = X + FFN_i(LN X + e_i)                              (f_stage_i, from the encoder output X)
                  T_i = T_{i-1} + CrossAttn(LN T_{i-1} + q(t, pos[, phase][, stat_i]), LN X_i)  (f_cross_shared)
                  T_i = T_i + SelfAttn(LN T_i)  (R21, shared; the future tokens see each other: lead coherence;
                                                 R22 D-a: within each row only, stages < dec_self_stages)
                  T_i = T_i + FFN'_i(LN T_i)                               (f_ffn_stage_i)
                T_{-1} = T_init of the segment's lead bin (doubling bins from lead 48).
  6 head        per lead bin (shared by the stages): T + FFN_bin(LN T) -> W_bin (Cm -> 32, zero start) -> per variable
                a zero-started affine of its own input summary -> 32-step windows, Hann overlap-add (hop 16).
                + B1 (R21) the linear path: per lead bin a zero-started Linear(x~ last skip_len steps -> the bin's
                leads), shared by the variables, added to every stage (v4's skip; RLinear-like, low variance at long
                leads). Dropout grows with the horizon: dropout + dropout_per_bin x (lead bins - 2), <= 0.5 (v4).
                6-A (R21): the lead bins >= basis_from_bin (leads > 96) give no free windows but the coefficients of a
                lead basis, one set per row and bin (the mean of the bin's tokens): 4 Bernstein polynomials over the
                bin's lead range (a smooth level / trend) + cos / sin of the harmonics k = 1..basis_harmonics of the
                detected periods (undamped, phase-locked; v43 evidence: the best long-lead basis). Low variance.
                R22 F-3 (stage_head band, the default; full = R21 above): the bin FFNs are shared by the stages, and
                stage s has its own output Linear(Cm -> r_s), r_s = 16 / 2^(L-1-s) = 1 / 2 / 4 / 8 / 16 values per
                16-step token (knots every 16 / 8 / 4 / 2 / 1 steps: the Nyquist spacing of the MSPR cuts), Hann
                overlap-add at the knot spacing (about band-limited: white knots leak < 10% past the knot Nyquist) + a per-variable (scale, shift) per
                stage. Every stage adds its band: z_s = sum_{s' <= s} band_s' (N-HiTS-like; the last = the forecast).
  R23 (normalised settings; design test/analysis_v5/tsv5_r23_research.md):
    S2  segment statistics tokens: per input 16-step segment and row, Linear((mu_k - ref) / sigma, log sigma_k /
        sigma, the slope across the segment / sigma) + the segment time + the variable embedding + a type
        embedding, after the row's patch tokens (the level path keeps the non-stationarity; the patches carry the
        stationarised detail; TimeBridge's split).
    D-A stage 0 = the statistics stage: its tokens give, per future segment and variable, the frame change
        (level, log scale (, skew, log tail)) through a zero-started head (replaces the StatPredictor MLP); it adds
        no band.
    F-B the detail bands (stages 1-4: 2 / 4 / 8 / 16 knots per token) have each 16-step segment's mean removed and
        no per-variable shift: the frame owns the level, the detail cannot move it.
  R24 (all settings; design test/analysis_v5/tsv5_r24_research.md):
    C-1 the convex patch copy (block 6): every future token j of a row attends (one head, the row's own patch
        tokens, score = content q(T_j) . k(X_i) + a lag bias b(t_j - t_i) + kappa_p cos(2 pi (t_j - t_i) / P_p),
        kappa started at copy_prior for each detected period: the in-phase patches) and copies the attended patches'
        values: c_j = g_bin sum_i a_ji x~_i (16 steps = one token), zero-started gate per lead bin. A convex
        combination of observed values: affine-equivariant whatever the norm, the window's own amplitude at any
        lead (the seasonal mean when the weights sit on the in-phase patches). Added to every band stage (F-B:
        centred per segment).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def step_pe(pos, n=16, max_period=2048.0):
    """pos (...) in steps (signed) -> (..., 2 n) sinusoids with periods log-spaced in [2, max_period]."""
    periods = torch.exp(torch.linspace(math.log(2.0), math.log(max_period), n, device=pos.device, dtype=pos.dtype))
    ang = 2 * math.pi * pos.unsqueeze(-1) / periods
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)


def rank_pe(r, n=8):
    """a variable's seriation rank (...) -> (..., 2 n) sinusoids with wavelengths log-spaced in [4, 4096] (C-free)."""
    lam = torch.exp(torch.linspace(math.log(4.0), math.log(4096.0), n, device=r.device, dtype=r.dtype))
    ang = 2 * math.pi * r.unsqueeze(-1) / lam
    return torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)


class FFN(nn.Sequential):
    def __init__(self, d, d_ff, drop):
        super().__init__(nn.Linear(d, d_ff), nn.GELU(), nn.Dropout(drop), nn.Linear(d_ff, d))


class Attn(nn.Module):
    """pre-LN multi-head attention with an additive bias (self, or cross to kv); q_add is added to the normalised
    query. -> the residual branch only."""

    def __init__(self, d, heads, drop, cross=False):
        super().__init__()
        assert d % heads == 0, f"width {d} must be a multiple of n_heads {heads}"
        self.h, self.p = heads, drop
        self.ln_q = nn.LayerNorm(d)
        self.ln_kv = nn.LayerNorm(d) if cross else None
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, kv=None, bias=None, q_add=None):
        B, L, d = x.shape
        xn = self.ln_q(x)
        src = xn if kv is None else self.ln_kv(kv)
        if q_add is not None:
            xn = xn + q_add
        S = src.shape[1]
        q = self.q(xn).view(B, L, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(src).view(B, S, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0)
        return self.drop(self.o(a.transpose(1, 2).reshape(B, L, d)))


class Block(nn.Module):
    """pre-LN transformer block (self-attention with an additive bias + FFN ratio 2)."""

    def __init__(self, d, heads, drop):
        super().__init__()
        self.attn = Attn(d, heads, drop)
        self.ln_f = nn.LayerNorm(d)
        self.ffn = FFN(d, 2 * d, drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x, bias=None):
        x = x + self.attn(x, bias=bias)
        return x + self.drop(self.ffn(self.ln_f(x)))


class RelTime(nn.Module):
    """the shared relative-time bias b_h(dt): a small MLP of the signed lag dt = t_query - t_key (steps), started
    near 0 (small random output layer: a zero one behind the zero-started heads would delay its first layer by two
    steps). forward(tq, tk) -> h x len(tq) x len(tk)."""

    def __init__(self, heads, hidden=32):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(32, hidden), nn.GELU(), nn.Linear(hidden, heads))
        nn.init.normal_(self.mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tq, tk):
        return self.mlp(step_pe(tq[:, None] - tk[None])).permute(2, 0, 1)


def overlap_add(c, H, L):
    """c: (..., J, 2 L) window values centred on the segments (centre of window j = step L j + L / 2) -> (..., H):
    periodic Hann windows, hop L (they sum to 1 inside), normalised by the window sum at the two ends."""
    w = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(2 * L, device=c.device, dtype=c.dtype) / (2 * L))

    def fold(v):
        a = F.pad(v[..., :L], [0, 0, 0, 1])  # first halves at block j
        b = F.pad(v[..., L:], [0, 0, 1, 0])  # second halves at block j + 1
        return (a + b).flatten(-2)[..., L // 2:L // 2 + H]
    return fold(c * w) / fold(w.expand(*c.shape[-2:])).clamp(min=1e-3)


def seg_mean(z, L):
    """z: N x H -> the means of the L-step segments (N x ceil(H / L); the last segment over its valid steps)."""
    N, H = z.shape
    J = math.ceil(H / L)
    pad = J * L - H
    zp = F.pad(z, (0, pad)).view(N, J, L)
    cnt = torch.full((J,), float(L), device=z.device, dtype=z.dtype)
    cnt[-1] = L - pad
    return zp.sum(2) / cnt


def seg_centre(z, L):
    """F-B: z minus its L-step segment means (N x H)."""
    return z - seg_mean(z, L).repeat_interleave(L, 1)[:, :z.shape[1]]


# ------------------------------------------------------------------------------------------ 3 embedding
class Embedding(nn.Module):
    """B x C x n_in x P patches (normalised, seriation order) -> B x (rows n_in) x Cm tokens (row-major) and the
    variables' own summaries B x C x Cm.
    v610 C1 (2D segment tokens, `token_groups` G > 0 and C > G): a token is (variable group g) x (time segment k),
    X_gk = sum_c pool_cg e_ck with the soft assignment a_c = softmax_g(logit_c) (C x G, learned; started on the
    contiguous seriation blocks, ~0.95 on the own block), pool = a normalised per group; the tokens' count is G n_in
    whatever C. The forecast returns to the variables through a (spread) and the variables' own summaries."""

    def __init__(self, C, P_c, d, P, n_tok_feat, groups=0, film=False, dct=False, bdn=False):
        super().__init__()
        self.C, self.P_c = C, P_c
        self.soft = groups > 0 and C > groups
        self.rows = groups if self.soft else math.ceil(C / P_c)
        self.patch = nn.Linear(P, d)
        # rev 9 (tok_dct): the patch enters through the fixed orthonormal DCT-II, c = D p (coefficient k = the band of frequency k / 2P): the same linear
        # class as Linear(P, d), but decorrelated and ordered by band, i.e. the tokenizer speaks the MSPR band language of the stages (the octave
        # bands {0}, {1}, {2-3}, {4-7}, {8-15} are the stages' knot counts r_s = 1, 2, 4, 8, 16)
        self.use_dct = bool(dct)
        if dct:
            k, n = torch.arange(P, dtype=torch.float32)[:, None], torch.arange(P, dtype=torch.float32)[None]
            D = torch.cos(math.pi * (n + 0.5) * k / P) * math.sqrt(2.0 / P)
            D[0] = D[0] / math.sqrt(2.0)
            self.register_buffer("D_dct", D)
        # rev 12 (tok_type bdn, the band-divisive tokenizer): the DCT coefficients c of a patch are grouped into the octave bands b = {0}, {1}, {2-3}, {4-7}, ..
        # (n_b coefficients each) and DIVIDED per band by the band's own energy, u_b = c_b / sqrt(sigma_b^2 + rho_b^2), rho_b^2 = mean(c_b^2) (the
        # generalised divisive normalisation of Balle et al. restricted to the band, the pool = the band; sigma_b > 0 learned, started at 1 = the unit of
        # the normalised input). The token is the pair (shape of every band, energy of every band): e = W u + V a, a_b = 1/2 log(1 + rho_b^2 / sigma_b^2)
        # (V zero-started). Same parameters as the linear embedding + (n_bands x d + n_bands); no extra block. Why: (1) the energy of a patch falls steeply
        # with the band (the MSPR band scales 0.58 ... 0.06): the linear map lets the lowest band dominate the token, the divisive map gives every band the
        # same footing (condition number of the token covariance -> 1 over the bands) while the energy a_b stays available, compressed; (2) the stages
        # of the decoder are these bands, so the tokens are read in the language they are written in; (3) a gain change of one band (a louder or calmer
        # patch) moves a_b and leaves u_b unchanged: shape and loudness are separated, which the stage forecast needs separate (loudness = the stage's
        # statistics, shape = its knots). sigma_b -> inf gives back the linear embedding (the arm .0).
        self.bdn = bool(bdn)
        if self.bdn:
            assert dct, "tok_type bdn needs tok_dct (the bands are the DCT octaves)"
            edges = [0, 1]
            while edges[-1] < P:
                edges.append(min(2 * edges[-1], P))
            band = torch.cat([torch.full((b - a,), i) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))])
            M = F.one_hot(band, len(edges) - 1).float()
            self.register_buffer("band_M", M / M.sum(0, keepdim=True))  # P x n_b: the mean over the band's coefficients
            self.register_buffer("band_of", band)
            self.log_sigma = nn.Parameter(torch.zeros(len(edges) - 1))
            self.energy = nn.Linear(len(edges) - 1, d)
            nn.init.zeros_(self.energy.weight)
            nn.init.zeros_(self.energy.bias)
        self.feat = nn.Linear(n_tok_feat, d) if n_tok_feat else None
        # rev 8 (film): the token statistics (group level offset, scale ratio, slope) also MODULATE the patch embedding, e = W p (1 + gamma(f)) + beta(f)
        # (zero-started): a statistic that changes how a pattern is read (a rise of 1 sigma_local vs of 1 sigma_global) cannot be expressed by an
        # additive offset
        self.film = nn.Linear(n_tok_feat, 2 * d) if (film and n_tok_feat) else None
        if self.film is not None:
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        self.spatial = nn.Parameter(rank_pe(torch.arange(C, dtype=torch.float32)))  # e_c (16), learned
        self.pos_v = nn.Linear(32, d)
        self.pos_t = nn.Linear(32, d)
        row = (torch.arange(C) * self.rows) // C if self.soft else torch.arange(C) // P_c
        A = F.one_hot(row, self.rows).float()
        self.register_buffer("row_of", row)
        self.register_buffer("A", A / A.sum(0, keepdim=True))  # C x rows: the mean over a row's variables
        if self.soft:
            self.group_logit = nn.Parameter(4.0 * F.one_hot(row, self.rows).float())

    def pooled(self):
        return self.soft or self.P_c > 1

    def assign(self):
        """C x rows: each variable's weights over the rows (sum 1): soft (C1) or the fixed row."""
        return self.group_logit.softmax(-1) if self.soft else F.one_hot(self.row_of, self.rows).to(self.A.dtype)

    def pool_w(self):
        """C x rows: the pooling weights (each row's column sums to 1)."""
        if not self.soft:
            return self.A
        a = self.assign()
        return a / a.sum(0, keepdim=True).clamp(min=1e-6)

    def pool(self, E):
        """B x C x ... -> B x rows x ... (identity without pooling)."""
        return torch.einsum("bc...,cr->br...", E, self.pool_w()) if self.pooled() else E

    def spread(self, c, w=None):
        """B x rows x ... -> B x C x ... (identity without pooling); w: B x C x rows per-window weights (v611
        spread_dynamic) instead of the assignment."""
        if not self.pooled():
            return c
        if w is not None:
            return torch.einsum("br...,bcr->bc...", c, w)
        return torch.einsum("br...,cr->bc...", c, self.assign()) if self.soft else c[:, self.row_of]

    def var_pos(self):
        """the variables' spatial input (C x 32): sinusoid of the rank + the learned embedding e_c."""
        r = torch.arange(self.C, device=self.spatial.device, dtype=self.spatial.dtype)
        return torch.cat([rank_pe(r), self.spatial], 1)

    def row_pos(self):
        """the rows' spatial input (rows x 32): the mean of their variables'."""
        return self.pool_w().T @ self.var_pos()

    def forward(self, xp, feats, t_in, extra=None):
        """extra: B x C x n_in x d added per variable before pooling (C2: the segment statistics in the tokens)."""
        if self.bdn:
            c = xp @ self.D_dct.T
            rho2 = (c * c) @ self.band_M  # ... x n_b
            sig2 = (2 * self.log_sigma).exp()
            E = self.patch(c / (sig2 + rho2).sqrt()[..., self.band_of]) + self.energy(0.5 * torch.log1p(rho2 / sig2))
        else:
            E = self.patch(xp @ self.D_dct.T if self.use_dct else xp)
        if self.film is not None and feats is not None:
            gam, bet = self.film(feats).chunk(2, -1)
            E = E * (1 + gam) + bet
        E = E + self.pos_v(self.var_pos())[None, :, None]
        if self.feat is not None and feats is not None:
            E = E + self.feat(feats)
        if extra is not None:
            E = E + extra
        own = E.mean(2)
        X = self.pool(E)
        X = X + self.pos_t(step_pe(t_in))[None, None]
        return X.reshape(X.shape[0], -1, X.shape[-1]), own


class Star(nn.Module):
    """v611 var_mix star (SOFTS' STar Aggregate-Redistribute, O(C)): the variables' own summaries (B x C x d) ->
    a core = the softmax(over C)-weighted mean of MLP(own), redistributed: own + MLP([own, core]) (zero-started
    output: the start = v610). Permutation equivariant over the variables."""

    def __init__(self, d, drop):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.gen = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.fuse = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, d))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, own):
        h = self.gen(self.ln(own))  # B x C x d
        core = (h.softmax(1) * h).sum(1, keepdim=True)  # B x 1 x d
        return own + self.fuse(torch.cat([own, core.expand_as(own)], -1))


# ------------------------------------------------------------------------------------------ 4-6 network
class Network(nn.Module):
    """embedding -> encoder -> 5-stage decoder -> per-bin heads. forward -> [z_s] ((B C) x H, in frame units; MSPR:
    every stage, else the last only), own summaries (B x C x Cm), the linear path ((B C) x H or None; B1, added by
    the model outside the lead shrink N4)."""

    def __init__(self, C, S, H, cfg, n_tok_feat, n_stat, mspr, n_row_stat=0, n_phase=0, normed=False, n_seg_feat=0,
                 n_frame_out=0, n_fut_feat=0, sep0=False, n_dec_stat=0):
        super().__init__()
        from models.components.frame import lead_bins, token_rows
        g = lambda k, dflt: getattr(cfg, k, dflt)  # noqa: E731
        d, heads = int(g("d_model", 64)), int(g("n_heads", 4))
        xb = float(g("cross_bias_init", -4.0))
        self.L = int(g("mspr_stages", 5))
        self.P, self.stride = int(g("patch_len", 16)), int(g("patch_stride", 8))
        self.seg = int(g("out_segment", 16))
        # R23 (normalised settings only): S2 segment statistics tokens, D-A the statistics stage, F-B zero-mean detail
        self.n_seg_in = math.ceil(S / self.seg) if (normed and n_seg_feat) else 0
        # v610 C1/C2: the segment statistics join the aligned patch tokens (patch_len = stride = out_segment, the
        # window a multiple of it: patch k = segment k) instead of separate tokens
        self.seg_in_tok = bool(self.n_seg_in and g("seg_stats_in_tokens", False))
        if self.seg_in_tok:
            assert self.P == self.stride == self.seg and S % self.seg == 0, \
                "seg_stats_in_tokens needs patch_len = patch_stride = out_segment and S a multiple of it"
        self.n_seg_tok = 0 if self.seg_in_tok else self.n_seg_in  # the separate segment statistics tokens per row
        groups = int(g("token_groups", 0) or 0)
        self.n_in, self.P_c, self.rows = token_rows(C, S, self.P, self.stride, int(g("token_max", 200)),
                                                    self.n_seg_tok)
        if groups > 0 and C > groups:  # C1: soft variable groups (the row count = G whatever C, no token budget)
            self.P_c, self.rows = 1, groups
        first = int(g("lead_bin_first", 48))
        self.bins = lead_bins(H, self.seg, first)
        self.n_bins = max(self.bins) + 1
        # B1: the regularisation grows with the capacity (one lead bin per doubling of the horizon), as v4's cap_drop
        drop = min(float(g("dropout", 0.2)) + float(g("dropout_per_bin", 0.0)) * max(self.n_bins - 2, 0), 0.5)
        self.drop = drop
        self.C, self.S, self.d, self.mspr, self.h = C, S, d, mspr, heads
        self.emb = Embedding(C, self.P_c, d, self.P, n_tok_feat, groups, film=bool(g("tok_film", False)), dct=bool(g("tok_dct", False)),
                             bdn=str(g("tok_type", "linear")) == "bdn")
        assert self.emb.rows == self.rows
        # v611: the variables talk through a pooled core (STAR, on the own summaries) and mix the rows' forecasts
        # with per-window weights (assignment + a zero-started Linear(own), spread_dynamic; rows only)
        self.star = Star(d, drop) if str(g("var_mix", "none")) == "star" else None
        self.dyn = None
        if bool(g("spread_dynamic", False)) and self.emb.pooled():
            self.dyn = nn.Linear(d, self.rows)
            nn.init.zeros_(self.dyn.weight)
            nn.init.zeros_(self.dyn.bias)
        self.rel = RelTime(heads)  # shared by the encoder and the decoder cross-attention
        self.n_stat_tok = 1 if n_row_stat else 0  # M2: one statistics token per row
        if n_row_stat:
            self.stat_ln = nn.LayerNorm(n_row_stat)
            self.stat_tok = nn.Linear(n_row_stat, d)
            self.stat_type = nn.Parameter(torch.randn(d) * 0.02)
        self.phase = nn.Linear(n_phase, d) if n_phase else None  # M1: the phase of the detected periods
        if self.n_seg_in:  # S2: one statistics token per input segment and row
            self.seg_tok = nn.Linear(n_seg_feat, d)
            self.seg_type = nn.Parameter(torch.randn(d) * 0.02)
        n_enc = int(g("enc_layers", 2))
        self.enc = nn.ModuleList(Block(d, heads, drop) for _ in range(n_enc))
        self.enc_x = nn.Parameter(torch.full((n_enc, heads), xb))
        L = self.L
        # v610 C3: stage_input_ffn false = the stages read the encoder output X itself (the stage embedding goes to
        # the queries); stage_shared = one post-FFN for all stages; dec_progressive = stage s runs ceil(J / m_s)
        # tokens of m_s segments (m_s = the band's knot hop), upsampled x2 into the next stage
        self.stage_in = bool(g("stage_input_ffn", True))
        self.stage_shared = bool(g("stage_shared", False))
        self.progressive = bool(g("dec_progressive", False))
        self.shared_head = bool(g("head_shared", False))
        if self.stage_in:
            self.stage_ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(L))
            self.stage_ffn = nn.ModuleList(FFN(d, d, drop) for _ in range(L))
        self.stage_emb = nn.Parameter(torch.randn(L, d) * 0.02)
        self.q_t, self.q_v = nn.Linear(32, d), nn.Linear(32, d)
        self.q_stat = nn.Linear(n_stat, d) if n_stat else None
        # v625 sync (lsa_frame_query): the LSA future frame per future token -> the decoder queries; a zero matrix
        # created without random draws (the start and the random stream = without it)
        self.fut_q = nn.Parameter(torch.zeros(d, n_fut_feat)) if n_fut_feat else None
        # v731 lsa10 stage_cond (detach | attach | none): stage s >= 1 reads the previous stage's cumulative forecast (the mean
        # per token and its change to the previous token, in the decoder's normalised units) through a zero-started matrix
        self.cond_mode = str(g("stage_cond", "none"))
        assert self.cond_mode in ("none", "detach", "attach"), self.cond_mode
        self.stage_cond = None
        if self.cond_mode != "none":
            self.stage_cond = nn.Linear(2, d)
            nn.init.zeros_(self.stage_cond.weight)
            nn.init.zeros_(self.stage_cond.bias)
        self.cross = None if str(g("dec_mix", "cs")) == "joint" else Attn(d, heads, drop, cross=True)  # f_cross_shared (rev 11 joint: the one joint attention is self_attn)
        # rev 5 (stage0_sep): the FIRST stage (the coarsest forecast + the local statistics) has its own cross / self attention, post FFN and
        # head FFN; the stages 1.. share theirs. n_dec_stat > 0: the statistics head reads the stage-0 tokens (the LSA network is
        # integrated with the decoder): n_dec_stat values per future token
        self.sep0 = bool(sep0)
        if self.sep0:
            self.cross0 = Attn(d, heads, drop, cross=True)
        self.dec_x = nn.Parameter(torch.full((heads,), xb))
        self.dec_self = bool(g("dec_self_attn", True))
        self.self_stages = int(g("dec_self_stages", self.L))  # D-a (R22): the self-attention in stages < this only
        self.self_row = bool(g("dec_self_rowwise", False))  # D-a: within each row (hard), else rows + the soft bias
        # rev 11 (dec_mix): cs = cross-attention then (stage 0) self-attention, two softmaxes (the rev 5-10 decoder) | joint = ONE attention per stage
        # over the keys [encoder tokens ; the other future tokens]: a single softmax decides, per query, between the input evidence and its
        # sibling forecasts (no separate self-attention block: fewer parameters, the future tokens coordinate in EVERY stage); the score bias is
        # the relative-time bias of each part (+ the soft cross-row bias).
        self.joint = str(g("dec_mix", "cs")) == "joint"
        assert not (self.joint and self.progressive), "dec_mix joint needs dec_progressive false"
        if self.joint:
            self.dec_self, self.self_row, self.self_stages = True, False, 0
        # rev 11 (dec_link fb): stage connection by FORECAST FEEDBACK (next-scale style): stage s >= 1 receives the previous stage's forecast patch of its
        # own token (16 values, the tokenizer's DCT coefficients) through a zero-started Linear(P, d) added to the tokens; none = the latent residual only
        self.link = str(g("dec_link", "none"))
        assert self.link in ("none", "fb"), self.link
        self.fb = None
        if self.link == "fb":
            self.fb = nn.Linear(self.seg, d)
            nn.init.zeros_(self.fb.weight)
            nn.init.zeros_(self.fb.bias)
        if self.dec_self:  # R21: f_self_shared after the cross-attention (the same bias family: rows + lags)
            self.self_attn = Attn(d, heads, drop, cross=self.joint)
            if self.sep0 and not self.joint:
                self.self_attn0 = Attn(d, heads, drop)
            if not self.self_row:  # D-a row-wise: no cross-row scores, no cross-row bias
                self.self_x = nn.Parameter(torch.full((heads,), xb))
        n_post = (2 if self.sep0 else 1) if self.stage_shared else L
        self.post_ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_post))
        self.post_ffn = nn.ModuleList(FFN(d, d, drop) for _ in range(n_post))
        nb, r = self.n_bins, int(g("bin_ffn_ratio", 4))
        self.T_init = nn.Parameter(torch.randn(nb, d) * 0.02)
        nh = 1 if self.shared_head else nb  # C3: one horizon-free head FFN for all the lead bins
        self.bin_ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(nh))
        self.bin_ffn = nn.ModuleList(FFN(d, r * d, drop) for _ in range(nh))
        self.bin_out_ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(nh))
        if self.sep0:  # the first stage's own head FFN (per lead bin)
            self.bin_ln0 = nn.ModuleList(nn.LayerNorm(d) for _ in range(nh))
            self.bin_ffn0 = nn.ModuleList(FFN(d, r * d, drop) for _ in range(nh))
            self.bin_out_ln0 = nn.ModuleList(nn.LayerNorm(d) for _ in range(nh))
        # rev 8: the LSA network is part of every stage's head: the stage's head trunk (the lead-bin FFN on its tokens) feeds two read-outs, the
        # NORMALISED OUTPUT (the band knots) and the LOCAL STATISTICS of the stage's forecast (level, log std per future segment).
        # lsa_pred: stage = a statistics read-out per stage | shared = one read-out for all stages | one = one statistics group, read at the last stage.
        # latent_out: every stage decodes its own full normalised output from its tokens; the residual connection between the stages is the
        # latent token (T = T + ...), not the output space (v6/v7 cumulative band sums)
        self.n_dec_stat = int(n_dec_stat)
        self.stat_mode = str(g("lsa_pred", "stage")) if self.n_dec_stat else ""
        assert self.stat_mode in ("", "stage", "shared", "one", "pool"), self.stat_mode
        # rev 10: n_st values per future segment: (level, log std) (+ u, the uncertainty of the level: lsa_dec_u); pool = ONE statistics group read from
        # the trunk features of ALL the stages' future tokens (softmax-weighted over the stages, horizon-free)
        self.n_st = 3 if bool(g("lsa_dec_u", False)) else 2
        self.latent_out = bool(g("latent_out", False))
        # rev 9 (dec_lagmix): the future tokens start as T_j = T_init_j + sum_i G(t_j - t_i) * X_i, G(lag) = MLP(sinusoids of the lag) in R^d (signed,
        # zero-started, horizon-free: a function of the lead - input time lag only). The cross-attention is a CONVEX average of the input tokens;
        # a trend, a seasonal difference or an extrapolation needs signed weights. This is the latent-space linear predictor: tokenizer (P -> d),
        # lag mixing (n_in -> J tokens), head (d -> output knots) = a low-rank linear forecaster in the common latent space that attention refines.
        self.lagmix = None
        if bool(g("dec_lagmix", False)):
            self.lagmix = nn.Sequential(nn.Linear(32, d), nn.GELU(), nn.Linear(d, d))
            nn.init.zeros_(self.lagmix[-1].weight)
            nn.init.zeros_(self.lagmix[-1].bias)
        self.stats = []
        self._st = {}
        self.first = first
        self.band = str(g("stage_head", "full")) == "band"  # F-3 (R22)
        self.stat_stage = normed and n_frame_out > 0 and bool(g("stats_stage", False))  # D-A (R23)
        self.zero_mean = normed and bool(g("detail_zero_mean", False))  # F-B (R23)
        # v625 sync (lsa_centre path): the owner's centring replaces the per-segment one (set by the model; the mod
        # shape stays that of zero_mean)
        self.seg_centre_on = self.zero_mean
        assert self.band or not (self.stat_stage or self.zero_mean), "stats_stage / detail_zero_mean need stage_head band"
        assert self.band or not (self.progressive or self.shared_head), "dec_progressive / head_shared need stage_head band"
        assert self.shared_head or not self.progressive, "dec_progressive needs head_shared"
        self.s0 = 1 if self.stat_stage else 0  # the first band stage
        self.basis_from = int(g("basis_from_bin", 2)) if (bool(g("head_basis", True)) and not self.band) else 10 ** 6
        self.K_h = int(g("basis_harmonics", 6))
        self.register_buffer("basis_periods", torch.zeros(int(g("template_periods", 2)), dtype=torch.long))
        self.n_basis = 4 + 2 * len(self.basis_periods) * self.K_h
        if self.band:  # F-3: per bin and stage, r_s knot values per token; per variable and stage (scale, shift)
            self.rates = [max(1, self.seg // 2 ** (L - 1 - s)) for s in range(L)]
            # C3 progressive: stage s's token = m_s segments (m_s = 16 / r_s: one token per knot hop x 16 knots);
            # the statistics stage runs at the first band stage's resolution
            self.m = [self.seg // r if self.progressive else 1 for r in self.rates]
            if self.stat_stage and L > 1:
                self.m[0] = self.m[1]
            self.knots = [r * m for r, m in zip(self.rates, self.m)]  # knot values per token
            self.band_W = nn.ModuleList(nn.ModuleList(nn.Linear(d, k, bias=False) for k in self.knots[self.s0:])
                                        for _ in range(nh))
            self.mod = nn.Linear(d, (1 if self.zero_mean else 2) * L)  # F-B: the scale only (a shift is a level)
            outs = [w for ws in self.band_W for w in ws]
            if self.stat_mode:  # rev 8: the statistics read-out: 2 values (level, log std) per future segment of the token (m_s segments)
                nv = L if self.stat_mode == "stage" else 1
                self.st_W = nn.ModuleList(nn.ModuleList(nn.Linear(d, self.n_st * max(self.m)) for _ in range(nv)) for _ in range(nh))
                outs += [w for ws in self.st_W for w in ws]
                for w in outs[-nh * nv:]:
                    nn.init.zeros_(w.bias)
                    if self.n_st == 3:  # u starts small (softplus(-4) = 0.018): no shrinkage at the start
                        w.bias.data.view(-1, 3)[:, 2] = -4.0
                if self.stat_mode == "pool":
                    assert self.shared_head and not self.progressive, "lsa_pred pool needs head_shared and the tokens at the segment resolution"
                    self.pool_w = nn.Parameter(torch.zeros(L))
        else:
            self.bin_W = nn.ModuleList(nn.Linear(d, self.n_basis if b >= self.basis_from else 2 * self.seg,
                                                 bias=False) for b in range(nb))
            self.mod = nn.Linear(d, 4 * self.seg)  # per variable: (scale, shift) of its window values
            outs = list(self.bin_W)
        for w in outs:
            nn.init.zeros_(w.weight)  # the start = the frame
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)
        self.copy = bool(g("copy_head", False))  # C-1 (R24)
        if self.copy:
            assert self.P == self.seg, "copy_head needs patch_len == out_segment (a patch fills a future token)"
            dc = int(g("copy_dim", 32))
            self.copy_ln_q, self.copy_ln_k = nn.LayerNorm(d), nn.LayerNorm(d)
            self.copy_q, self.copy_k = nn.Linear(d, dc), nn.Linear(d, dc)
            self.copy_rel = RelTime(1)
            self.copy_rel.mlp[-1] = nn.Linear(32, 1, bias=False)  # one head: a constant score is softmax-invariant
            nn.init.normal_(self.copy_rel.mlp[-1].weight, std=0.02)
            self.copy_gate = nn.Parameter(torch.zeros(nb))  # the start = the frame
            # the in-phase prior kappa_p cos(2 pi dt / P_p) per detected period (set_periods: copy_prior)
            self.copy_prior = float(g("copy_prior", 3.0))
            self.copy_kappa = nn.Parameter(torch.zeros(int(g("template_periods", 2))))
        if self.stat_stage:  # D-A: per future segment and variable, the frame change; zero start = the hold
            self.fut_own = nn.Linear(d, d)
            self.fut_ln = nn.LayerNorm(d)
            self.fut_W = nn.Linear(d, n_frame_out)
            nn.init.zeros_(self.fut_W.weight)
            nn.init.zeros_(self.fut_W.bias)
        # B1: the linear path, per lead bin over the bin's full lead range (the same weights for any H inside it)
        self.skip_len = int(g("skip_len", 96) or 0)
        self.skip_rank = int(g("skip_rank", 0) or 0)  # v610 C3: the low-rank linear path (a shared down-projection)
        self.lin = nn.ModuleList()
        self.lin_down = nn.Linear(self.skip_len, self.skip_rank) if (self.skip_len and self.skip_rank) else None
        if self.lin_down is not None and str(g("skip_init", "default")) == "dct":
            # v611: the down-projection starts as the first skip_rank orthonormal DCT-II rows (the smooth content of
            # the last skip_len steps at its own scale: the zero-started up-projections move at v600's pace)
            n, k = self.skip_len, torch.arange(self.skip_rank, dtype=torch.float32)[:, None]
            W = torch.cos(math.pi * (torch.arange(n, dtype=torch.float32)[None] + 0.5) * k / n) * math.sqrt(2.0 / n)
            W[0] /= math.sqrt(2.0)
            self.lin_down.weight.data.copy_(W)
            nn.init.zeros_(self.lin_down.bias)
        if self.skip_len:
            full = lead_bins(first * 2 ** max(nb - 1, 0), self.seg, first)
            n_src = self.skip_rank or self.skip_len
            for b in range(nb):
                self.lin.append(nn.Linear(n_src, self.seg * sum(1 for v in full if v == b)))
            for lin in self.lin:
                nn.init.zeros_(lin.weight)  # the start = the frame
                nn.init.zeros_(lin.bias)

    def spread_(self, c):
        """the rows' values to the variables (v611 spread_dynamic: with this window's weights)."""
        return self.emb.spread(c, getattr(self, "_w", None))

    def linear_path(self, xl, H):
        """xl: (B C) x skip_len (the last normalised input steps) -> (B C) x H (only the bins H reaches)."""
        if self.lin_down is not None:
            xl = self.lin_down(xl)
        out, n = [], 0
        for lin in self.lin:
            if n >= H:
                break
            out.append(lin(xl))
            n += lin.out_features
        return torch.cat(out, 1)[:, :H]

    def times(self, device, dtype, J):
        """signed centre times: input patches (<= 0, 0 = the last input step) and future segments (leads > 0)."""
        start = (self.S - self.P) % self.stride
        t_in = start + torch.arange(self.n_in, device=device, dtype=dtype) * self.stride + (self.P - 1) / 2 - (self.S - 1)
        t_out = self.seg * torch.arange(J, device=device, dtype=dtype) + (self.seg + 1) / 2
        return t_in, t_out

    def set_periods(self, per):
        """the detected periods for the 6-A harmonics (init_from_data; all settings)."""
        self.basis_periods.zero_()
        for i, P in enumerate(per[:len(self.basis_periods)]):
            self.basis_periods[i] = int(P)
        if self.copy:  # C-1: the copy starts on the in-phase patches (the seasonal mean of the window)
            self.copy_kappa.data.copy_((self.basis_periods > 0).to(self.copy_kappa.dtype) * self.copy_prior)

    def bin_range(self, b):
        """the lead range of bin b (leads, from 1)."""
        return (1.0, float(self.first)) if b == 0 else (self.first * 2.0 ** (b - 1), self.first * 2.0 ** b)

    def basis(self, b, j0, nj, device, dtype):
        """6-A: the basis on the 32-step windows of the segments j0 .. j0 + nj - 1 of bin b -> nj x 2 L x F."""
        L = self.seg
        tau = (L * (j0 + torch.arange(nj, device=device, dtype=dtype))[:, None] - L / 2 + 1
               + torch.arange(2 * L, device=device, dtype=dtype)[None])  # nj x 2 L (leads)
        lo, hi = self.bin_range(b)
        u = ((tau - lo) / (hi - lo)).clamp(0, 1)
        cols = [(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3]
        k = torch.arange(1, self.K_h + 1, device=device, dtype=dtype)
        for P in self.basis_periods.tolist():
            if P <= 0:
                cols += [torch.zeros_like(tau)] * (2 * self.K_h)
                continue
            ok = (P / k >= 2.0).to(dtype)  # below Nyquist only
            a = 2 * math.pi * tau[..., None] * k / P
            cols += list((torch.cos(a) * ok).unbind(-1)) + list((torch.sin(a) * ok).unbind(-1))
        return torch.stack(cols, -1)

    def biases(self, t_in, t_out, J, dtype):
        """the encoder / decoder score biases: the cross-row bias + the relative-time bias (0 to and from the
        statistics tokens, which have no time). Token order: R x n timed tokens (row-major: the patches, then the
        segment statistics, S2), then R statistics tokens."""
        R, n = self.rows, len(t_in)  # n: the timed tokens per row (the patches + the segment statistics)
        dev = t_in.device
        r_in = torch.arange(R, device=dev).repeat_interleave(n)
        i_in = torch.arange(n, device=dev).repeat(R)
        if self.n_stat_tok:
            r_in = torch.cat([r_in, torch.arange(R, device=dev)])
            i_in = torch.cat([i_in, torch.full((R,), n, device=dev)])
        pad = lambda b: F.pad(b, (0, 1, 0, 1)) if self.n_stat_tok else b  # noqa: E731  (the no-time index n)
        rel_in = pad(self.rel(t_in, t_in))[:, i_in][:, :, i_in]  # h x N_in x N_in
        diff_in = (r_in[:, None] != r_in[None]).to(dtype)
        enc = [(rel_in + xb[:, None, None] * diff_in)[None].to(dtype) for xb in self.enc_x]
        dec, slf = self.dec_biases(t_in, t_out, J, dtype)
        return enc, dec, slf

    def dec_biases(self, t_in, t_out, J, dtype):
        """the decoder's cross / self score biases for J future tokens at the centre times t_out (C3 progressive:
        per stage)."""
        R, n = self.rows, len(t_in)
        dev = t_in.device
        r_in = torch.arange(R, device=dev).repeat_interleave(n)
        i_in = torch.arange(n, device=dev).repeat(R)
        if self.n_stat_tok:
            r_in = torch.cat([r_in, torch.arange(R, device=dev)])
            i_in = torch.cat([i_in, torch.full((R,), n, device=dev)])
        r_out = torch.arange(R, device=dev).repeat_interleave(J)
        i_out = torch.arange(J, device=dev).repeat(R)
        rel_x = (F.pad(self.rel(t_out, t_in), (0, 1)) if self.n_stat_tok else self.rel(t_out, t_in))[:, i_out][:, :, i_in]
        diff_x = (r_out[:, None] != r_in[None]).to(dtype)
        dec = (rel_x + self.dec_x[:, None, None] * diff_x)[None].to(dtype)
        slf = None
        if self.dec_self and self.self_row:  # D-a: per row, J x J (the lags only)
            slf = self.rel(t_out, t_out)[None].to(dtype)
        elif self.dec_self:
            diff_o = (r_out[:, None] != r_out[None]).to(dtype)
            rel_o = self.rel(t_out, t_out)[:, i_out][:, :, i_out]
            slf = (rel_o + self.self_x[:, None, None] * diff_o)[None].to(dtype)
        return dec, slf

    def head(self, T, own, B, H, J):
        """T: B x rows x J x d -> (B C) x H."""
        c, j0 = [], 0
        for b in range(self.n_bins):
            nj = sum(1 for v in self.bins[:J] if v == b)
            if nj == 0:
                continue
            h = T[:, :, j0:j0 + nj]
            h = h + self.bin_ffn[b](self.bin_ln[b](h))
            if b >= self.basis_from:  # 6-A: one coefficient set per row and bin
                coef = self.bin_W[b](self.bin_out_ln[b](h.mean(2)))  # B x rows x F
                c.append(torch.einsum("brf,jif->brji", coef, self.basis(b, j0, nj, h.device, h.dtype)))
            else:
                c.append(self.bin_W[b](self.bin_out_ln[b](h)))
            j0 += nj
        c = self.spread_(torch.cat(c, 2))  # B x C x J x 2 L
        a, s = self.mod(own).chunk(2, -1)  # B x C x 2 L
        c = c * (1 + a[:, :, None]) + s[:, :, None]
        return overlap_add(c, H, self.seg).reshape(B * self.C, H)

    def head_band(self, T, own, B, H, J, s):
        """F-3: stage s's band. T: B x rows x J_s x d (J_s = ceil(J / m_s) tokens of m_s segments) -> (B C) x H
        (knots every seg / r_s steps, Hann overlap-add)."""
        r = self.rates[s]
        want = bool(self.stat_mode) and (self.stat_mode not in ("one", "pool") or s == self.L - 1)
        v_ = s if self.stat_mode == "stage" else 0
        m_s = self.m[s]
        st = []
        ln_, ffn_, oln_ = (self.bin_ln0, self.bin_ffn0, self.bin_out_ln0) if (self.sep0 and s == 0) else (self.bin_ln, self.bin_ffn, self.bin_out_ln)
        if self.shared_head:  # C3: one head for every lead (no lead bins)
            h = T + ffn_[0](ln_[0](T))
            ho = oln_[0](h)
            c = self.band_W[0][s - self.s0](ho).flatten(2)  # B x rows x (J_s m_s r)
            if self.stat_mode == "pool":
                self._ho.append(ho)
            elif want:
                st = self.st_W[0][v_](ho)[..., :self.n_st * m_s]
        else:
            c, j0 = [], 0
            for b in range(self.n_bins):
                nj = sum(1 for v in self.bins[:J] if v == b)
                if nj == 0:
                    continue
                h = T[:, :, j0:j0 + nj]
                h = h + ffn_[b](ln_[b](h))
                ho = oln_[b](h)
                c.append(self.band_W[b][s - self.s0](ho))  # B x rows x nj x r
                if want:
                    st.append(self.st_W[b][v_](ho)[..., :self.n_st * m_s])
                j0 += nj
            c = torch.cat(c, 2).flatten(2)  # B x rows x (J r): the knots in lead order
            if want:
                st = torch.cat(st, 2)
        if want and self.stat_mode == "pool":  # all the stages' future tokens -> the one statistics group
            w = torch.softmax(self.pool_w, 0)
            st = self.st_W[0][0](sum(w[i] * h_ for i, h_ in enumerate(self._ho)))
            self._ho = []
        if want:  # B x rows x J_s x n_st m_s -> B x C x (J_s m_s) x n_st -> (B C) x (J_s m_s) x n_st: (level, log std (, u)) per future segment
            st = st.reshape(B, st.shape[1], -1, self.n_st)
            self._st[s] = self.spread_(st).flatten(0, 1)
        c = self.spread_(c)
        if self.zero_mean:
            c = c * (1 + self.mod(own)[..., s, None])
        else:
            a, sh = self.mod(own).chunk(2, -1)  # B x C x L
            c = c * (1 + a[..., s, None]) + sh[..., s, None]
        hop = self.seg // r
        if hop == 1:
            z = c[..., :H].reshape(B * self.C, H)
        else:
            z = overlap_add(c[..., None].expand(*c.shape, 2 * hop), H, hop).reshape(B * self.C, H)
        return seg_centre(z, self.seg) if self.seg_centre_on else z

    def frame_head(self, T, own, B, J):
        """D-A: the statistics stage's tokens (B x rows x J x d) -> the frame change per variable and future segment
        ((B C) x J x n_frame_out)."""
        h = self.spread_(T)  # B x C x J_0 x d
        h = h + self.fut_own(own)[:, :, None]
        D = self.fut_W(self.fut_ln(h)).flatten(0, 1)  # (B C) x J_0 x n_frame_out
        m = self.m[0] if self.band else 1
        if m > 1:  # C3 progressive: the coarse frame change, linear between the coarse token centres
            D = F.interpolate(D.transpose(1, 2), scale_factor=m, mode="linear", align_corners=False)
            D = D.transpose(1, 2)[:, :J]
        return D

    def copy_head(self, T, X, xp, B, H, J, t_in, t_out, bins):
        """C-1: T: B x rows x J x d (the last stage), X: B x rows x n_in x d (the encoder's patch tokens), xp:
        B x C x n_in x P (the patch values, network units) -> (B C) x H: per token the convex combination of the
        row's patches, x the lead bin's gate."""
        q = self.copy_q(self.copy_ln_q(T))
        k = self.copy_k(self.copy_ln_k(X))
        dt = t_out[:, None] - t_in[None]
        s = torch.einsum("brjc,bric->brji", q, k) / math.sqrt(q.shape[-1]) + self.copy_rel(t_out, t_in)[0]
        for i, P in enumerate(self.basis_periods.tolist()):
            if P > 0:
                s = s + self.copy_kappa[i] * torch.cos(2 * math.pi * dt / P)
        a = self.emb.spread(s.softmax(-1))  # B x C x J x n_in, rows sum to 1 (C1: a convex mix of the groups')
        c = torch.einsum("bcji,bcip->bcjp", a, xp) * self.copy_gate[bins][:, None]
        return c.reshape(B * self.C, J * self.P)[:, :H]

    def cond_feats(self, acc, B, J, Js, m):
        """v731 lsa10: the previous stage's cumulative forecast ((B C) x H) -> B x rows x J_s x 2 (token mean, change to the
        previous token)."""
        a = acc.detach() if self.cond_mode == "detach" else acc
        mu = seg_mean(a, self.seg)  # (B C) x J
        if m > 1:
            mu = torch.cat([mu, mu[:, -1:].expand(-1, Js * m - J)], 1).view(-1, Js, m).mean(2)
        d1 = mu - torch.cat([mu[:, :1], mu[:, :-1]], 1)
        return self.emb.pool(torch.stack([mu, d1], -1).view(B, self.C, Js, 2))

    def fb_feats(self, acc, B, J, Js):
        """rev 11: the previous stage's output ((B C) x H, normalised units) -> B x rows x J x d: per 16-step token the DCT of its patch, pooled to the rows."""
        a = acc.detach()
        a = F.pad(a, (0, J * self.seg - a.shape[1])).view(-1, J, self.seg)
        dct = getattr(self.emb, "dct", None)
        if dct is not None:
            a = a @ dct.T
        return self.emb.pool(self.fb(a).view(B, self.C, J, -1)).reshape(B, self.rows * J, -1)

    def future_self(self, T, B, J, bias, own=False, att=None):
        """the decoder self-attention over the future tokens (B x (rows J) x d); D-a: within each row. own: the first stage's own."""
        att = att if att is not None else (self.self_attn0 if own else self.self_attn)
        if not self.self_row:
            return att(T, bias=bias)
        R, d = self.rows, self.d
        return att(T.reshape(B * R, J, d), bias=bias).reshape(B, R * J, d)

    def forward(self, xp, tok_feats, stage_stats, B, H, row_stats=None, ph_in=None, ph_out=None, xl=None,
                seg_feats=None, fut_feats=None, xc=None):
        """xp: B x C x n_in x P, tok_feats: B x C x n_in x 2 or None (the local frame offsets), stage_stats:
        B x C x L x n_stat or None, row_stats: B x C x F or None (M2), ph_in / ph_out: B x n_in / J x n_phase or None
        (M1: the phase of the patch / segment centres), xl: (B C) x skip_len or None (B1: the linear path input),
        seg_feats: B x C x n_seg_in x F or None (S2). -> [z_s], own, the linear path, the frame change ((B C) x J x
        n_frame_out; D-A) or None. fut_feats: B x C x J x F or None (v625 sync: the LSA future frame per future
        token, added to the decoder queries through fut_q)."""
        J = math.ceil(H / self.seg)
        assert J <= len(self.bins), f"horizon {H} beyond the trained lead bins ({len(self.bins)} segments)"
        dev, dt = xp.device, xp.dtype
        t_in, t_out = self.times(dev, dt, J)
        R, d = self.rows, self.d
        extra = None
        if self.seg_in_tok:  # C1/C2: the segment statistics are features of the aligned patch tokens
            extra = self.seg_tok(seg_feats) + self.seg_type  # B x C x n_in x d
        X, own = self.emb(xp, tok_feats, t_in, extra)
        if self.star is not None:  # v611: the variables' summaries exchange through the STAR core
            own = self.star(own)
        self._w = None if self.dyn is None else self.emb.assign()[None] + self.dyn(own)  # B x C x rows
        if self.phase is not None and ph_in is not None:
            X = (X.view(B, R, self.n_in, d) + self.phase(ph_in)[:, None]).reshape(B, R * self.n_in, d)
        t_tok = t_in
        if self.n_seg_tok:  # S2: the segment statistics tokens after each row's patches (centre times, 0 = last step)
            n = self.n_seg_tok
            t_seg = self.seg * torch.arange(n, device=dev, dtype=dt) + (self.seg - 1) / 2 - (self.seg * n - 1)
            E = self.seg_tok(seg_feats) + self.emb.pos_v(self.emb.var_pos())[None, :, None]  # B x C x n x d
            E = self.emb.pool(E)
            E = E + self.emb.pos_t(step_pe(t_seg))[None, None] + self.seg_type
            X = torch.cat([X.view(B, R, self.n_in, d), E], 2).reshape(B, -1, d)
            t_tok = torch.cat([t_in, t_seg])
        if self.n_stat_tok:
            sv = self.emb.pool(self.stat_tok(self.stat_ln(row_stats)))  # B x rows x d
            X = torch.cat([X, sv + self.stat_type + self.emb.pos_v(self.emb.row_pos())[None]], 1)
        enc_b, dec_b, self_b = self.biases(t_tok, t_out, J, dt)
        for blk, bias in zip(self.enc, enc_b):
            X = blk(X, bias=bias)
        st = None
        if self.q_stat is not None and stage_stats is not None:
            st = self.q_stat(self.emb.pool(stage_stats))  # B x rows x L x d
        bins = torch.tensor(self.bins[:J], device=dev)
        zl = self.linear_path(xl, H) if (len(self.lin) and xl is not None) else None
        q_v = self.q_v(self.emb.row_pos())[:, None]  # R x 1 x d
        Qf = None
        if self.fut_q is not None and fut_feats is not None:  # v625 sync: B x rows x J x d
            Qf = self.emb.pool(F.linear(fut_feats, self.fut_q))

        def stage_queries(m):
            """the stage's token count, centre times, queries (B x (R J_s) x d) and decoder biases (m segments per
            token: the C3 progressive resolution; m = 1 = every segment)."""
            if m == 1:
                Js, to, b_x, b_s, ph = J, t_out, dec_b, self_b, ph_out
            else:
                Js = math.ceil(J / m)
                to = m * self.seg * torch.arange(Js, device=dev, dtype=dt) + (m * self.seg + 1) / 2
                b_x, b_s = self.dec_biases(t_tok, to, Js, dt)
                ph = None if ph_out is None else ph_out[:, ::m][:, :Js]  # M1: the phase at the first segment
            qs = (self.q_t(step_pe(to))[None] + q_v)[None]  # 1 x R x J_s x d
            if self.phase is not None and ph is not None:
                qs = qs + self.phase(ph)[:, None]
            qs = qs.expand(B, R, Js, d)
            if Qf is not None:  # v625 sync: the mean of the frame features over the token's m segments
                Qm = F.pad(Qf, (0, 0, 0, Js * m - J)).view(B, R, Js, m, d).sum(3)
                cnt = torch.full((Js,), float(m), device=dev, dtype=dt)
                cnt[-1] = m - (Js * m - J)
                qs = qs + Qm / cnt[:, None]
            return Js, qs.reshape(B, R * Js, d), b_x, b_s

        ms = self.m if (self.band and self.progressive) else [1] * self.L
        Js, q, b_x, b_s = stage_queries(ms[0])
        T = self.T_init[bins[::ms[0]][:Js]][None, None].expand(B, R, Js, d).reshape(B, R * Js, d)
        if self.lagmix is not None:
            assert ms[0] == 1, "dec_lagmix needs the decoder tokens at the segment resolution (dec_progressive false)"
            G = self.lagmix(step_pe(t_out[:, None] - t_in[None]))  # J x n_in x d (the lag table)
            Xp = X[:, :R * self.n_in].view(B, R, self.n_in, d)
            T = T + (torch.einsum("jid,brid->brjd", G, Xp) / math.sqrt(self.n_in)).reshape(B, R * Js, d)
        zs, acc, Df, prev_acc = [], 0.0, None, None
        self._st = {}
        self._ho = []
        for s in range(self.L):
            if s > 0 and ms[s] != ms[s - 1]:  # C3: upsample the coarse tokens into the next stage
                f = ms[s - 1] // ms[s]
                Jp = Js
                Js, q, b_x, b_s = stage_queries(ms[s])
                T = T.view(B, R, Jp, d).repeat_interleave(f, 2)[:, :, :Js].reshape(B, R * Js, d)
            if self.stage_in:
                Xs = X + self.stage_ffn[s](self.stage_ln[s](X) + self.stage_emb[s])
                qa = q
            else:  # C3: the stages share the encoder output; the stage identity goes to the queries
                Xs, qa = X, q + self.stage_emb[s]
            if st is not None:
                qa = qa + st[:, :, s, None].expand(B, R, Js, d).reshape(B, R * Js, d)
            if self.stage_cond is not None and prev_acc is not None:  # v731 lsa10
                qa = qa + self.stage_cond(self.cond_feats(prev_acc, B, J, Js, ms[s])).reshape(B, R * Js, d)
            s0_ = self.sep0 and s == 0
            if self.fb is not None and prev_acc is not None:  # rev 11: the previous stage's forecast patch of each token
                T = T + self.fb_feats(prev_acc, B, J, Js)
            if self.joint:  # rev 11: one softmax over [encoder tokens ; future tokens]
                T = T + self.self_attn(T, kv=torch.cat([Xs, T], 1), bias=torch.cat([b_x, b_s], -1), q_add=qa)
            else:
                T = T + (self.cross0 if s0_ else self.cross)(T, kv=Xs, bias=b_x, q_add=qa)
            if self.dec_self and s < self.self_stages:
                T = T + self.future_self(T, B, Js, b_s, own=s0_)
            k = (0 if s == 0 else 1) if (self.stage_shared and self.sep0) else (0 if self.stage_shared else s)
            T = T + self.post_ffn[k](self.post_ln[k](T))
            if self.stat_stage and s == 0:  # D-A: the statistics stage gives the frame, no band
                Df = self.frame_head(T.view(B, R, Js, d), own, B, J)
                acc = xp.new_zeros(B * self.C, H)
                if self.mspr:
                    zs.append(acc)
            elif self.band:  # F-3: every stage adds its band
                zb = self.head_band(T.view(B, R, Js, d), own, B, H, J, s)
                acc = zb if self.latent_out else acc + zb  # rev 8: the stage's own full output (latent residual) | the cumulative band sum
                prev_acc = acc
                if self.mspr or s == self.L - 1:
                    zs.append(acc)
            elif self.mspr or s == self.L - 1:
                zs.append(self.head(T.view(B, R, J, d), own, B, H, J))
        self.stats = [self._st.get(k) for k in range(self.L)]
        if self.copy:  # C-1: the copy joins every band stage (not the statistics stage)
            assert Js == J, "copy_head needs the last stage at the full resolution"
            n_tok = self.n_in + self.n_seg_tok
            Xp = X[:, :R * n_tok].reshape(B, R, n_tok, d)[:, :, :self.n_in]
            cp = self.copy_head(T.view(B, R, J, d), Xp, xp if xc is None else xc, B, H, J, t_in, t_out, bins)
            if self.seg_centre_on:
                cp = seg_centre(cp, self.seg)
            k0 = self.s0 if self.mspr else 0
            zs = [z + cp if i >= k0 else z for i, z in enumerate(zs)]
        return zs, own, zl, Df
