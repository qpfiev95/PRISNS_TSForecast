"""
TSv7 (model_name: TSv7; components/v7_frame.py, v7_net.py, v7_lsa.py; configs configs/models/ts_benchmark/v7/, ew/v7/).
v731 = TSv6 v627 b3 (TSv6.py and v6_*.py stay as they are) taken block by block into a new line, after the 2026-11-04
ablation (run/v6/run_ablation.sh, results_ablation.xlsx; plan reports/TSv6 v628 MSPR and LSA improvements.md):
  block 1 tokenizer: tok3 is the default (overlapped stride-8 patches + separate segment-statistics tokens, token_max 400).
  block 2 MSPR: K = 5 stages, shared decoder (stage-based FFN, shared cross / self attention, shared head FFN).
  block 3 LSA: lsa3 base (best on PRI_v11, ETTh1 MSE); the uncertainty / non-stationarity step is redesigned here.
  v731 block 3, lsa_stats coarse (lsa4) | mixture (lsa5), ablation variants a3_lsa4 / a3_lsa5 (configs/models/ablation/variants_v731.txt):
    no f_qpred. Stage 0 runs first in the plain frame y0 = base + s_A z0; the future-group statistics are extracted from y0
    (lsa_predict_coarse): level = y0's group means (trained against the coarsest MSPR label's group means, lsa_stat_target x0),
    scale / u / sigma / v from a small head on y0's features (lsa4) or the soft assignment of y0's level to the input regimes and
    the law of total variance (lsa5: v = the between-regime share); sigma by beta-NLL, v against the coarsest label's trend share.
The code below is TSv6's (history of the rounds follows); each v73x round states its change at the top of this docstring.

TSv6 (model_name: TSv6; components/v6_frame.py, components/v6_net.py; config configs/models/ts_benchmark/v6/b2.yaml;
design log test/analysis_v6/tsv6_research.md). v600 = a copy of TSv5 v527 (frozen: TSv5.py, v5_*.py, v5/*.yaml);
the v6 rounds change it block by block from setting b2. The TSv5 history below still describes the code.

TSv5 round 20 (design: test/analysis_v5/tsv5_r20_review.md, section "R20 final design";
components: components/v5_frame.py (steps 0, 1, 2, 7) and components/v5_net.py (steps 3-6), now v6_*.py).

Settings (2 x 3): `mspr` false / true (a / b) x `norm` none / ns2 / ext (0 / 1 / 2).
  a: no MSPR -- one target, the last stage read out, final loss only, no stage statistics.
  b: MSPR -- the multi-version labels MSPR_s([x, y]) train the stage forecasts; stage s = MSPR_s([x, forecast_s]) on
     the future (R21: the same operator as its label), stat_s in the queries.
  none: raw input, no denorm | ns2: mean / std frames (alpha = 0: RevIN) | ext: + seasonal template (<= 2 periods,
  phased by t0, amplitude gamma), the filtered level (kappa, Kalman start), end level, fluctuations, robust shape.

  0 MSPR views -> 1 statistics (nested windows) -> 2 frames per 16-step segment, x~ = (x - template - m) / s ->
  3 ViT patches (P_c x 16, stride 8; + the phase of the detected periods, M1; + one statistics token per row, M2)
  -> 4 encoder (2 blocks) -> 5 5-stage decoder (future tokens by cross-attention)
  -> 6 per-lead-bin heads (zero start) + Hann overlap-add + B1 the per-bin linear path of x~ (zero start)
  -> 7 future frames per 16-step segment (hold + a zero-init change, the same family and alpha as the norm; B2a: the
  level change bounded and decaying, B tanh(D / B) e^(-tau / T_delta), T_delta <= delta_T_max) + the template at the
  future phases. R21 (7-C): the template amplitude is measured per window (1-A) and relaxes with the lead to gamma
  (7-A); the held level relaxes with the lead towards the window mean, beta (1 - e^(-tau / T_m)) (7-B):
  F_s = m^ (+ level mix) (+ template) + s^ z_s, Y_stage[s] = MSPR_s([x, F_s]) on the future (b), F_s (a).
  R22: N1 the future level is the predicted one, m^ = ref + B tanh(D / B) e^(-tau / T_delta), not through alpha_m
  (alpha_m frames the input only; future_level frame = R21); N4 the network part shrinks with the lead,
  F_s = m^ (+ ...) + s^ (g(tau) z_s + z_lin), g = 1 / (1 + tau / T_g), T_g = T_min + e^(theta) per channel (start
  ~2000 steps); F-3 / D-a in components/v5_net.py (stage band heads, row-wise self-attention in the coarse stages).
  R23 (normalised settings; test/analysis_v5/tsv5_r23_research.md): one owner of the level per lead. The frame
  change D comes from the decoder's stage 0 (D-A, the statistics stage; stats_stage false = the R22 StatPredictor);
  S2 adds the input segment statistics tokens; F-B the detail bands are zero-mean per 16-step segment; F-C the linear
  path is split: its segment means join the level change (bounded, decaying), the rest joins the detail; the level
  change decays as 1 / (1 + tau / T_delta) (level_decay hyper; exp = R21); 7-B off in the configs:
  F_s = m^ (+ template) + s^ (g(tau) z_s + z_lin - seg mean(z_lin)), m^ = ref + B tanh((D + seg mean(z_lin)) / B) d(tau).
  R24 (test/analysis_v5/tsv5_r24_research.md): A-0 norm none works in the shift-free coordinate of the last value
  (anchor last: the network sees x - x_S, the forecast = x_S + network; NLinear's coordinate; shift-equivariant,
  the start = the last value); M1 the phase of the detected periods in every setting (phase_all; the periods are
  detected from the training series in all settings); C-1 the convex patch copy in components/v5_net.py.
  R25 (normalised settings; test/analysis_v5/tsv5_r25_revin.md): K1 the held level of the future frame is replaced
  by the ordinary-kriging anchor curve A(tau) = w(tau).x~ (sum w = 1: shift / scale equivariant) from the training
  semivariogram of the deseasonalised series (pooled over <= krig_groups seriation blocks, normalised gamma(1) = 1;
  RevIN mean / last value / Kalman EMA are its white-noise / random-walk / local-level cases), the variogram
  trained through a zero-started log-lag spline correction exp(theta . B(h)); K2 the denorm scale follows the lead,
  s(tau) = e^eta sigma_K(tau) sqrt(f^2 / 2), sigma_K^2 the kriging variance, f^2 = ((S - 1) fl^2 + k c sigma^2) /
  (S - 1 + k) the window's increment power shrunk to c sigma^2 (scale-equivariant; k from the Gaussian NLL at init),
  constant per 16-step segment: F = A + (frame change) (+ template) + S_f rho(tau) (z + z_lin), rho = s(tau) / sigma.
  loss = MAE(final) + stage_loss_weight x mean_s MAE(Y_stage[s], MSPR_s([x, y])) (b) + stat_loss_weight x L_stat
  (normalised; scale-free, the level term x stat_level_weight; on the deseasonalised labels).

TSv6 v620, norm lsa (setting b3 = MSPR + LSA; components/v6_lsa.py; configs v6/v620; log tsv6_research.md section 8): LSA
replaces the statistics, the norm and the future frame (no template, kriging, Kalman level, StatPredictor / statistics
stage): hard BIC segments of the coarsest MSPR view (M <= M_max, the last = the current regime), Q_in = {m0, s0,
m_k, s_k, u_k} (u = the von Neumann ratio / 2), the regime-shrunk RevIN input frame, f_qpred (Q_in only, at the end of
the last segment) -> M_pred = ceil(M_max H / S) future groups (level, scale, u), the denorm at the last stage
y = m_out + s_out g(u_out) z (lsa_denorm last: the earlier stages in the held regime frame m_A + sigma_0 z; all: the
predicted frame without the gate). loss = MAE + stages + stat_loss_weight x |future group statistics - Q_out|.

TSv6 v621, lsa_level decay (configs v6/v621; log section 8.3): the level at lead tau from the two uncertainties,
m(tau) = m0 + e^(-tau / T) (m_A + kappa (x_S - m_A) - m0), kappa = 1 / (1 + c u_0 n_0): u_0 (within the regime) weights
the last value, T (the persistence of the regimes, per variable) the reversion to m0; T, c closed-form start
(fit_lsa_level), then learned. Random walk -> the last value, noise -> RevIN; lsa_level hold = v620.

TSv6 v623 (configs v6/v623; log sections 8.6-8.8): the level of the forecast has one owner (LSA) and no phase-free
drift. (1) the per-segment frame uses the segment scale too (lsa_alpha_s_init 1). (2) lsa_denorm first: the
denormalisation at the first MSPR stage, y_0 = L + S_f z_0 - W gm(S_f z_0), the later stages add the gated detail around
it, y_s = L + d_s - W gm(d_s), d_s = S_f (z_0 + g (z_s - z_0)); L = base + W dm (W: the mean-preserving path), so every
stage's future-group means are exactly the LSA levels m = gm(base) + dm (lsa_level_owner shared: no centring, the
ablation). (3) lsa_parity: f_qpred's level change is odd in the input (D(Q) - D(Q~)) / 2, its scale / u even
(D(Q) + D(Q~)) / 2, Q~ = the mirrored tokens (the location feature negated): no input-free drift; the periodic even part
is the closed-form seasonal template (template true with norm lsa: zero-mean profiles of the detected periods).
(4) lsa_band_norm: the update of stage s >= 1 is standardised per band, S_f r_s g (z_s - z_{s-1}), r_s = the input
window's band-s std / s0 (the band's share of the window scale: scale-free, shift- and reflection-invariant), so the
decoder predicts unit-scale fluctuations in every band; the stage loss is standardised the same way (stage 0 / s0,
band s / the input band-s std).

TSv6 v624 (configs v6/v624; log 8.9): with the level owned by LSA the centring removes the decoder's window-specific
periodic corrections (P >= 48), so the template is the only owner of the periodic shape. R1 window_profile: the window's
own residual periodic shape (per detected period P <= S: the mean of the last floor(S / P) cycles of the input minus the
template, zero-mean, shrunk by n_c / (n_c + k)) is added to the template at every lead, in phase (even, periodic: no
drift). period_refine: each detected period is refined by epoch folding within +- 3 % (Weather 141 -> 144).

TSv6 v625 (configs v6/v625; log 8.10; docx statistic_proposed.docx 9.12): lsa_nonstat, the non-stationarity v in [0, 1]
of a bin = the adjusted R^2 of a linear trend inside it (the share of the bin's variance that is drift; 0: one mean and
std describe the bin). v is measured on the equal l_min-step input bins (a token feature per segment = the mean over its
bins, and globally), f_qpred predicts it per future group (4th output, logit change from the last segment's v_0, even
under parity), the statistics loss gets |v_out - v_y| (the three v624 terms keep their weight), and the gate becomes
g = 1 / (1 + gamma (u (1 - v))^2): only the stationary share of a noise-like group is shrunk (zero start = v624's start).
v625 revision (log 8.11; trained v625 below v624 on Exchange / ETTh1 720): on the public splits v per bin is not
predictable on Exchange at any lead (corr ~ 0) and only weakly on ETT (corr 0.2-0.5, fading with the lead), and a
window-level v in the decay rate gives no held-out gain. So v now reaches the forecast only where it is learned to help:
lsa_v_net false (v in f_qpred only; the main network's statistics token = v624's), the v feature / output zero-initialised
without random draws (same seed: the initial weights = v624's), lsa_v_detach (the v loss trains only f_qpred's v
read-out), lsa_v_gate learned (g = 1 / (1 + gamma (u (1 - lambda v))^2), lambda per variable in [-1, 1] from 0).
v625 sync (log 8.12): the decoder synchronised with the LSA frame. lsa_centre path: with the level owned by LSA the
owner's d - W gm(d) is the only centring (v624 also removed each 16-step segment's mean inside the network, F-B: a slow
band became a 16-step sawtooth, jump ratio at the group boundaries 5.6 -> 1.0 for bands 0-2). lsa_frame_query: f_qpred
runs first (lsa_predict) and its future frame per decoder token -- (level path - m_A) / s_A, log(S_f / s_A), u_out, in
the decoder's input frame, detached -- joins the decoder queries through a zero matrix (net.fut_q, no random draws).
Same seed: v624's weights + zeros, the same start forecast.
TSv6 v627 (configs v6/v627; log 8.14; report docs/reports/TSv6 v625 results and LSA simplification.md): a simpler future-
statistics step, every part behind its own flag (defaults = v625).
F1 lsa_level_head affine: f_qpred's level change is linear in the signed, scale-free deviations a = ((m_k - m0) / s0 per
   segment, (x_S - m0) / s0) with weights from an even trunk, dm_j = s0 B tanh(sum_i a_i w_ij(e) / B): odd, shift / scale
   equivariant by construction (no mirrored pass; no input-free drift). The even trunk = f_qpred on the tokens with the
   location feature replaced by its absolute value. Zero start (qpred_aff created as zeros, no random draws).
F2 lsa_scale_head even: the log-scale / u (/ v / sigma) outputs from the same even trunk (one pass instead of two).
F3 lsa_unc nll: one more f_qpred output, the level uncertainty log sigma_j = log s_A + D_sigma (the std of the group-mean
   error of the predicted level), trained by beta-NLL (lsa_unc_beta) on the detached level residual, read out without
   gradient into the trunk; used (detached) to shrink the learned level change (lsa_unc_shrink: x 1 / (1 + eta
   (sigma / s0)^2), eta >= 0 per variable from 0), as the detail gate (lsa_gate_src sigma: g = 1 / (1 + gamma (sigma /
   S)^2)) and as the third decoder frame feature (lsa_fq_third sigma: log(sigma / S) instead of u).
F4 lsa_nonstat false (v removed: inert in v625, log 8.13).
v627 revision (log 8.15; the first v627 Exchange-720 run: unc_nll ~ 87 and slowly falling, the val MAE rising from the
start): two closed-form starts, each behind a flag, both odd / even by construction and horizon-free (lead splines).
R1 lsa_level_init ridge: a direct level term raw += sum_{i,k,b} a_i e_k phi_b(tau_j) C_ikb (a: the signed deviations of F1,
   e: LSA_NE even, scale-free features of the last regime, phi: LSA_NB lead splines; C pooled over the variables), fitted
   in init_from_data by ridge on the start's group-mean residuals, lambda by a 4-block time cross-validation of the
   training windows, kept only if it beats no correction in every held-out block (lsa_ridge_wins 4) (probe: ETTm1 96 .349 -> .328, 720 .454 -> .440; ETTh1 /
   Exchange: no gain on the hold-out -> zero). Trained afterwards (closed-form group).
R2 lsa_unc_init fit: log sigma_j = log s0 + (1/2) sum_{k,b} e_k phi_b(tau_j) D_kb + D_sigma: the log-variance of the
   (R1-corrected) start's level residual regressed on e x phi (+1.27 = -E log chi2_1), then the exact Gaussian scale
   per future group folded back in, in init_from_data (probe: the level
   error grows 0.55 -> 9.7 s0 over Exchange-720; test NLL 42.8 (sigma = s0) -> 4.5).
F5 lsa_centre periodic: the owner centring removes only the aperiodic part of the detail's group means: the projection
   on the zero-mean harmonics of the detected periods (H >= 2 P, P / k >= 2 l_min; periodic_basis) passes, so the
   decoder can correct a P >= 48 cycle (ETTm1 P 96); the projection has zero mean over the horizon (no level leak).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.components.frame import (
    MSPR, StatPredictor, analyse, detect_periods, extend_variogram, fit_profiles, frame, kalman_gain, kriging,
    lead_splines, level_weights, n_features, refine_period, segment_stats, semivariogram, seriation, shape_stats)
from models.components.lsa import (
    N_TOK, CalNet, CalRNN, QPred, bic_segments, group_conf, calib_gains, future_groups, group_mean, half_shift_T, lead_bin, lsa_nonstat,
    lsa_stats, lsa_tokens, mean_preserving_path, periodic_basis, shift_evidence, shift_T, slot_moments, slot_slope, split_evidence,
    trend_share)
from models.components import plugin_norm as v7_plugin_norm
from models.components.net import Network, seg_centre, seg_mean

NORMS = ("none", "ns2", "ext", "lsa")
LSA_NE, LSA_NB = 6, 6  # v627 R1 / R2: even features of the last regime, lead splines
N_CS = 6  # v731 lsa7: regime-consistency features per future group
N_CF = 6  # v731 lsa4: features of the stage-0 forecast per future group
N_FQ = 3  # v625 sync: the LSA future-frame features per future token ((level - m_A) / s_A, log(S / s_A), u)
LSA_T_HOLD, LSA_C_HOLD = 1e6, 1e4  # v621: no decay (T >> H), kappa ~ 0: the decay level = the v620 hold of m_A
LSA_T_GRID = (LSA_T_HOLD, 1536.0, 768.0, 384.0, 192.0, 96.0, 48.0)  # the closed-form start grids (init_from_data)
LSA_C_GRID = (LSA_C_HOLD, 4.0, 1.0, 0.5, 0.25, 0.125, 1.0 / 16, 1e-4)
SKEW_IDX = 9  # ext features: [delta (3), rho (3), (e - mu) / sigma, v_mu, v_sigma, skew, tail, (MSPR ...)]


class Model(nn.Module):
    def __init__(self, configs, cfg_data=None):
        super().__init__()
        g = lambda k, dflt: getattr(configs, k, dflt)  # noqa: E731
        self.configs = configs
        C = int(g("input_channel", 1) or 1)
        S, H = int(g("seq_len", 96)), int(g("pred_len", 96))
        self.C, self.S = C, S
        self.mspr_on = bool(g("mspr", True))
        self.norm = str(g("norm", "ext"))
        assert self.norm in NORMS, f"norm must be one of {NORMS}, got {self.norm}"
        self.normed, self.ext = self.norm != "none", self.norm == "ext"
        self.mspr = MSPR(S, int(g("mspr_stages", 5)), str(g("mspr_transform", "dct")))
        self.L = self.mspr.L
        self.mspr_cuts = str(g("mspr_cuts", "geometric"))  # rev 4: geometric (log-spaced periods) | energy (equal DCT energy per stage band, fitted in init_from_data)
        assert self.mspr_cuts in ("geometric", "energy")
        self.lsa = self.norm == "lsa"  # v620: LSA (components/v6_lsa.py)
        self.lsa_in_slope = self.lsa_skip_global = False  # v731 cal1 rev 3 (set below for norm lsa)
        self.n_feat = n_features(self.ext, self.mspr_on, self.L) if self.normed else 0
        if self.lsa:
            self.lsa_M = int(g("lsa_m_max", 6))  # D2: hard segments, M <= M_max
            self.lsa_G = int(g("lsa_l_min", 16))  # the segment grid = the shortest segment (steps)
            # v731 cal1: the groups are the tokens of the statistics step: N_tokens = M Ct (lsa_n_tokens = N_tokens, Ct = the
            # token rows: C, or token_groups when C is larger) -> M = N_tokens / Ct, capped by lsa_m_max and S / l_min
            self.lsa_groups = str(g("lsa_groups", "greedy"))  # greedy (BIC binary segmentation) | uniform (M equal groups)
            assert self.lsa_groups in ("greedy", "uniform"), self.lsa_groups
            n_tok_lsa = int(g("lsa_n_tokens", 0))
            if n_tok_lsa > 0:
                Ct = C if C <= int(g("token_groups", 16)) else int(g("token_groups", 16))
                gl_ = int(g("patch_stride", 8)) if str(g("lsa_m_per", "grid")) == "tok" else self.lsa_G  # rev 5 tok: one group per temporal token (stride)
                self.lsa_M = int(max(2, min(self.lsa_M, n_tok_lsa // Ct, S // gl_)))
            self.lsa_bic = float(g("lsa_bic", 2.0))  # the BIC penalty: lsa_bic sigma_e^2 log S per split
            self.lsa_denorm = str(g("lsa_denorm", "last"))  # D7: last | all | first (v623)
            assert self.lsa_denorm in ("last", "all", "first"), self.lsa_denorm
            # v623: f_qpred's level odd / scale and u even in the input (mirrored tokens); the level owner with
            # lsa_denorm first (lsa: the detail of every stage has zero future-group means | shared: not centred)
            self.lsa_parity = bool(g("lsa_parity", False))
            self.lsa_owner = str(g("lsa_level_owner", "lsa"))
            assert self.lsa_owner in ("lsa", "shared"), self.lsa_owner
            # v623 (4): the stage updates and the stage loss standardised per MSPR band (lsa_denorm first, MSPR)
            self.lsa_band_norm = bool(g("lsa_band_norm", False)) and self.mspr_on and self.lsa_denorm == "first"
            self.lsa_B = float(g("lsa_level_bound", 3.0))  # the predicted level change, |.| <= B s0
            # v621: the level at lead tau from the two uncertainties (hold: v620, m_A at every lead)
            self.lsa_level = str(g("lsa_level", "hold"))
            assert self.lsa_level in ("hold", "decay"), self.lsa_level
            # v622 LSA-out: the future-group statistics synchronized with the output (lsa_frame) and self-calibrated
            self.lsa_sync = bool(g("lsa_sync", False))
            self.lsa_nb = int(g("lsa_calib_bins", 8))  # horizon-free lead bins of the gains (16, 32, .. steps)
            self.lsa_beta = float(g("lsa_calib_beta", 0.99))  # the EMA of the calibration moments per batch
            self.lsa_target = str(g("lsa_stat_target", "raw"))  # raw: the group means of y | x0: of MSPR_0([x, y])
            assert self.lsa_target in ("raw", "x0"), self.lsa_target
            assert not (self.lsa_sync and self.lsa_denorm == "first"), "lsa_denorm first replaces lsa_sync (v622)"
            # v625: the non-stationarity v of the bins (input token feature, f_qpred's 4th output, in the gate and loss)
            self.lsa_nonstat = bool(g("lsa_nonstat", False))
            self.lsa_ntok = N_TOK + (1 if self.lsa_nonstat else 0)
            # v625 revision (log 8.11): v reaches the forecast only where it is learned to help. lsa_v_net: v also in
            # the main network's statistics token (first v625: true; it changes that token's LayerNorm and the random
            # init of the whole network); lsa_v_detach: f_qpred's v read-out without gradient into its trunk;
            # lsa_v_gate: learned (g = 1 / (1 + gamma (u (1 - lambda v))^2), lambda in [-1, 1] per variable, start 0 =
            # v624's gate) | fixed (lambda = 1, the first v625) | off (v not in the gate)
            self.lsa_v_net = self.lsa_nonstat and bool(g("lsa_v_net", False))
            self.lsa_v_detach = bool(g("lsa_v_detach", True))
            self.lsa_v_gate = str(g("lsa_v_gate", "learned"))
            assert self.lsa_v_gate in ("learned", "fixed", "off"), self.lsa_v_gate
            # v625 sync (log 8.12): the decoder synchronised with the LSA frame. lsa_centre path: with the level owned
            # by LSA (denorm first, owner lsa) the decoder's bands are not centred per 16-step segment (F-B) -- the
            # owner's d - W gm(d) is the only centring (segment: v624, a slow band becomes a 16-step sawtooth);
            # lsa_frame_query: f_qpred runs before the decoder and its future frame per future token ((level - m_A)
            # / s_A, log(S / s_A), u; detached) joins the decoder queries through a zero-started matrix
            self.lsa_centre = str(g("lsa_centre", "segment"))
            assert self.lsa_centre in ("segment", "path", "periodic"), self.lsa_centre
            self.lsa_fq = bool(g("lsa_frame_query", False))
            # v627 F1-F3, F5 (module docstring; F4 = lsa_nonstat false)
            self.lsa_lhead = str(g("lsa_level_head", "mirror"))  # mirror (v623-v625) | affine (F1)
            assert self.lsa_lhead in ("mirror", "affine"), self.lsa_lhead
            self.lsa_shead = str(g("lsa_scale_head", "mirror"))  # mirror (half-sum under parity) | even (F2)
            assert self.lsa_shead in ("mirror", "even"), self.lsa_shead
            # v731 lsa_stats: qpred (f_qpred reads Q_in: v620-v627) | coarse (lsa4) | mixture (lsa5): the future statistics
            # are extracted from the stage-0 forecast in the plain frame (see lsa_predict_coarse)
            self.lsa_stats = str(g("lsa_stats", "qpred"))
            assert self.lsa_stats in ("qpred", "coarse", "mixture"), self.lsa_stats
            self.lsa_cs = self.lsa_stats != "qpred"
            if self.lsa_cs:
                assert self.lsa_denorm == "first" and self.lsa_owner == "lsa" and not self.lsa_fq and not self.lsa_nonstat, \
                    "lsa_stats coarse / mixture: denorm first, owner lsa, no frame query, no v feature"
            # v731 lsa4-lsa10 parts (each behind its flag; see lsa_predict_coarse)
            self.lsa_cshr = bool(g("lsa_cs_shrink", False))  # lsa4' / lsa5': the level change shrunk by 1 / (1 + eta (sigma / s0)^2)
            self.lsa_cons = bool(g("lsa_consist", False))  # lsa7: tiny network on regime-consistency features (mixture)
            self.lsa_trend = str(g("lsa_trend", "none"))  # lsa6: none | damped (the coarsest view's slope, damped)
            self.lsa_bandden = bool(g("lsa_band_den", False))  # lsa8: per-band, per-bin mixture scales (mixture)
            self.lsa_robust = bool(g("lsa_robust", False))  # lsa9: median / MAD regime statistics
            assert self.lsa_trend in ("none", "damped"), self.lsa_trend
            assert self.lsa_stats == "mixture" or not (self.lsa_cons or self.lsa_bandden), "lsa_consist / lsa_band_den need mixture"
            assert self.lsa_cs or not (self.lsa_cshr or self.lsa_cons or self.lsa_bandden or self.lsa_trend != "none")
            # v732 ablation flags (defaults = v731)
            self.lsa_frame_mode = str(g("lsa_frame", "local"))  # input frame: local (regime-shrunk, learned) | global (m0, s0) | data (dataset mean / std)
            self.lsa_out = str(g("lsa_out", "stats"))  # denorm: stats (f_LSA bins) | global (m0 + s0 z, ReVIN) | data (dataset mean / std)
            self.lsa_in_unc = bool(g("lsa_in_unc", True))  # false: u and v are not input features (tokens, frame offsets, start values)
            self.lsa_in_view = str(g("lsa_in_view", "fine"))  # f_LSA's regime tokens from the finest input | the coarsest view X_0
            self.lsa_uv = str(g("lsa_uv", "net"))  # u_b, s_p: net (f_LSA heads) | mix (closed form) | mixnet (tiny net on mixture features) | coarse (head on y0)
            self.lsa_gate_on = bool(g("lsa_gate_on", True))
            # v731 calibration (lsa_out cal): every stage ReVIN-denormalised (m0 + s0 z, the decoder owns the level), then
            # the local denorm as a zero-start calibration of the predicted bin means / stds (see lsa_calibrate_out);
            # lsa_out local: m_A + s_A z (the last regime's local statistics held, no prediction)
            self.lsa_seg_src = str(g("lsa_seg_src", "coarse"))  # regime segmentation (BIC) on the coarsest view | the raw input
            self.lsa_cal_in = str(g("lsa_cal_in", "tok"))  # f_LSA reads: tok (regime tokens) | y0 (+ the coarse forecast's bin features)
            assert self.lsa_seg_src in ("coarse", "raw") and self.lsa_cal_in in ("tok", "y0")
            assert self.lsa_frame_mode in ("local", "global", "data") and self.lsa_out in ("stats", "global", "data", "local", "cal", "cal2")
            self.lsa_cal2 = self.lsa_out == "cal2"  # cal2: the confidence-weighted local denorm with the CalNet transformer
            self.lsa_cal = self.lsa_out in ("cal", "cal2")
            self.lsa_shift = str(g("lsa_shift", "bic"))  # rev 4: bic (description-length posterior, novel) | test (rev 3: 5 % two-sample test)
            assert self.lsa_shift in ("bic", "test")
            import models.components.lsa as _vl
            _vl.BIC_SHIFT = self.lsa_shift == "bic"
            self.lsa_cal_stage = str(g("lsa_cal_stage", "first"))  # rev 5: first = the local denorm of the coarsest stage, the later stages shifted by its correction
            # (no denorm of their own) | each = every stage has its own B future groups (m_k, s_k) = the stage-0 groups + a refinement
            self.lsa_in_mode = str(g("lsa_in_frame", "local"))  # rev 7: none (a: the raw input) | global (b: the ReVIN frame) | local (c: the local group frames)
            assert self.lsa_in_mode in ("none", "global", "local"), self.lsa_in_mode
            self.lsa_in_global = self.lsa_in_mode in ("none", "global")  # the groups reach the encoder as tokens only
            # rev 8 (lsa_cal_net dec): lsa_pred stage | shared | one (net: the statistics read-outs of the stage heads); lsa_den local | global | first
            # (local: every stage is denormalised by its own predicted local statistics | global: m0 + s0 z at every stage | first: global at the first
            # stage, the later stages' details added in the normalised units, no denorm); latent_out: every stage decodes its own normalised output
            self.lsa_den = str(g("lsa_den", "local"))
            assert self.lsa_den in ("local", "global", "first"), self.lsa_den
            # rev 10: lsa_bin input = the output bins have the length of the input groups (S // M; the remainder joins the oldest input group / the last
            # bin) | ratio = ceil(M H / S) bins (rev 8/9); lsa_dec_u: the third statistic u (the uncertainty of the level) shrinks the predicted
            # level / std towards the global frame and discounts the shift test; lsa_dec_mm: stage 0 (mean, std), the later stages (min, max)
            # of their increment, y_k = y_(k-1) + increment (output-space residual); lsa_shape global: the shape is the stage output in the
            # global frame (not re-standardised per bin), the predicted std acts as a gain
            self.lsa_bin = str(g("lsa_bin", "ratio"))
            self.lsa_shape = str(g("lsa_shape", "bin"))
            self.lsa_dec_mm = bool(g("lsa_dec_mm", False))
            assert self.lsa_bin in ("ratio", "input") and self.lsa_shape in ("bin", "global")
            self.stage0_sep = bool(g("stage0_sep", False))  # rev 5: the first stage has its own decoder blocks + head FFN
            assert self.lsa_cal_stage in ("none", "first", "each")  # none = x.1: the global denorm only (no local statistics)
            self.lsa_cal_cin = bool(g("lsa_cal_cin", False))  # v731 b5: c_in (group_conf) of every input group is a CalNet input feature
            self.lsa_cal_net = str(g("lsa_cal_net", "attn"))  # attn: tiny transformer with cross-attention | rnn: tiny GRU
            assert self.lsa_cal_net in ("attn", "rnn", "dec"), self.lsa_cal_net
            # rev 3: the group slope joins the local frame and the tokens; the skip / copy paths read the GLOBAL input frame (the frame of
            # the stages z: y = m0 + s0 z), the encoder reads the locally normalised patches + the group statistics as features
            self.lsa_in_slope = bool(g("lsa_in_slope", False))
            self.lsa_skip_global = str(g("lsa_skip_frame", "local")) == "global"
            self.lsa_cal_base = str(g("lsa_cal_base", "global"))  # global: dm, dl from (m0, s0) = ReVIN start | local: from the last group (m_A, s_A) (b7: no global denorm)
            self.lsa_cal_c = str(g("lsa_cal_c", "learn"))  # learn: c1 (shift to the previous bin), c2 (shift inside the bin) predicted | none: c1 = 1, c2 = 0
            self.lsa_cal_raw = bool(g("lsa_cal_raw", False))  # CalNet also reads the raw (normalised) input patches
            self.lsa_cal_B = float(g("lsa_cal_B", 2.0))  # |level change| <= B s0 around the coarse forecast's bin mean
            self.lsa_cal_L = float(g("lsa_cal_L", 0.69))  # |log-scale change| <= L (std within [1/2, 2] x the coarse forecast's)
            self.lsa_cal_fin = str(g("lsa_cal_fin", "none"))  # none | up: the finest stage calibrated with u_b, s_p
            self.lsa_z0b = float(g("lsa_z0_bound", 0.0))  # soft bound R tanh(z / R) of the coarsest normalised forecast (0 = off)
            assert self.lsa_cal_c in ("learn", "derive", "none", "c1") and self.lsa_cal_fin in ("none", "up")
            assert self.lsa_cal_base in ("global", "local"), self.lsa_cal_base
            # c31 (2026-11-22): lsa_cal_base local also in the decoder-integrated denorm (lsa_cal_net dec, lsa_denorm_bins): the bin level /
            # log std are offsets from the last input group (m_A, log s_A), not from ReVIN (m0, log s0): no global denorm, the local one only
            assert not (self.lsa_cal_base == "local" and self.lsa_shape == "global"), "lsa_cal_base local needs lsa_shape bin"
            if self.lsa_cal:
                assert not self.lsa_cs and self.lsa_denorm == "first" and self.lsa_owner == "shared" \
                    and self.lsa_centre == "segment" and not self.lsa_fq, \
                    "lsa_out cal: denorm first, owner shared, centre segment, no frame query"
            assert self.lsa_in_view in ("fine", "coarse") and self.lsa_uv in ("net", "mix", "mixnet", "coarse")
            if self.lsa_cal2:
                self.lsa_gate_on = False  # u_b, s_p act through lsa_cal_fin
            self.lsa_fixed = self.lsa_out in ("global", "data", "local")  # no future statistics to learn
            if self.lsa_fixed:
                assert not self.lsa_cs and self.lsa_denorm == "first" and self.lsa_owner == "shared" \
                    and self.lsa_centre == "segment" and not self.lsa_nonstat and not self.lsa_fq, \
                    "lsa_out global / data / local: denorm first, owner shared, centre segment, no nonstat / frame query"
                self.lsa_gate_on = False
            self.lsa_uvx = (self.lsa_uv != "net") and not self.lsa_fixed and self.lsa_gate_on
            assert not self.lsa_uvx or (not self.lsa_cs and not self.lsa_nonstat and self.lsa_denorm == "first"), "lsa_uv flags"
            self.lsa_unc = str(g("lsa_unc", "none"))  # none | nll (F3)
            assert self.lsa_unc in ("none", "nll"), self.lsa_unc
            unc = self.lsa_unc == "nll"
            self.lsa_unc_beta = float(g("lsa_unc_beta", 0.5))
            self.lsa_unc_w = float(g("lsa_unc_weight", 1.0))
            self.lsa_unc_shrink = unc and bool(g("lsa_unc_shrink", True))
            self.lsa_gate_src = str(g("lsa_gate_src", "u"))  # u (D7) | sigma (F3)
            self.lsa_fq3 = str(g("lsa_fq_third", "u"))  # the third decoder frame feature: u_out | log(sigma / S) (F3)
            assert self.lsa_gate_src in ("u", "sigma") and self.lsa_fq3 in ("u", "sigma")
            assert unc or (self.lsa_gate_src == "u" or self.lsa_cs) and self.lsa_fq3 == "u", \
                "lsa_gate_src / lsa_fq_third sigma need lsa_unc nll (lsa_gate_src sigma: or lsa_stats coarse / mixture)"
            self.lsa_sig_i = (3 + (1 if self.lsa_nonstat else 0)) if unc else None  # f_qpred's sigma output
            # v627 revision R1 / R2: closed-form starts of the level correction and of sigma (init_from_data)
            self.lsa_linit = str(g("lsa_level_init", "none"))  # none | ridge
            assert self.lsa_linit in ("none", "ridge"), self.lsa_linit
            self.lsa_sinit = str(g("lsa_unc_init", "none"))  # none | fit (needs lsa_unc nll)
            assert self.lsa_sinit in ("none", "fit") and (unc or self.lsa_sinit == "none"), self.lsa_sinit
            self.lsa_rwins = int(g("lsa_ridge_wins", 4))  # R1: kept if it wins in >= this many of the 4 CV time blocks
            self._lsa_W = {}
            n_tok_net = self.lsa_ntok if self.lsa_v_net else N_TOK
            self.n_feat = n_tok_net * (self.lsa_M + 1) + (2 * self.L if (self.mspr_on and self.lsa_cal_net != "dec") else 0)
        # rev 8: with the decoder-integrated LSA the input is read at the finest scale only: no MSPR view of the input at inference
        self.lsa_dec = bool(self.lsa and getattr(self, "lsa_cal2", False) and self.lsa_cal_net == "dec")
        n_stat = 2 if (self.mspr_on and self.normed and not self.lsa_dec) else 0
        tmpl = (self.ext or self.lsa) and bool(g("template", True))  # v623: the template with norm lsa too
        n_per = int(g("template_periods", 2))
        self.phase_all = bool(g("phase_all", False))  # M1 in every setting (R24)
        n_frame = 2 + (2 if self.ext else 0)  # the frame change per future segment: level, log scale (, skew, tail)
        self.net = Network(C, S, H, configs, (3 + int(self.lsa_in_slope) if self.lsa else 2) if self.normed else 0, n_stat, self.mspr_on,
                           n_row_stat=self.n_feat, n_phase=4 * n_per if (tmpl or self.phase_all) else 0, normed=self.normed,
                           n_seg_feat=3 if bool(g("seg_stat_tokens", False)) else 0, n_frame_out=n_frame,
                           n_fut_feat=N_FQ if (self.lsa and self.normed and self.lsa_fq) else 0,
                           sep0=self.lsa and self.stage0_sep, n_dec_stat=1 if self.lsa_dec else 0)
        self.P, self.stride = self.net.P, self.net.stride
        if self.lsa and self.lsa_centre in ("path", "periodic"):  # v625 sync / v627 F5: one centring, the owner's
            assert self.lsa_denorm == "first" and self.lsa_owner == "lsa", \
                "lsa_centre path / periodic need lsa_denorm first, owner lsa"
            self.net.seg_centre_on = False
        self._lsa_P = {}
        if self.normed:
            self.alpha_m = nn.Parameter(torch.zeros(C))  # frame weights (0 = RevIN), closed-form group
            self.alpha_s = nn.Parameter(torch.zeros(C))
            if self.lsa:  # D4: the regime-shrunk RevIN weights in [0, 1]; f_qpred; the uncertainty gate (D3, D7)
                assert not self.net.stat_stage, "norm lsa: f_qpred gives the future frame (stats_stage: false)"
                assert not bool(g("krig", False)), "norm lsa replaces the kriging frame (krig: false)"
                self.alpha_m.data.fill_(float(g("lsa_alpha_m_init", 1.0)))
                self.alpha_s.data.fill_(float(g("lsa_alpha_s_init", 0.0)))
                nv = 1 if self.lsa_nonstat else 0  # v625: the v feature / output, zero-initialised (v624's draws)
                nu = 1 if self.lsa_unc == "nll" else 0  # v627 F3: the sigma output, zero-initialised (no draws)
                det = (self.lsa_v_detach if nv else True) and (bool(g("lsa_unc_detach", True)) if nu else True)
                qd = int(g("lsa_qpred_d", 16))
                if self.lsa_cs:  # v731: no f_qpred; lsa4 a small head on the coarse forecast's features, lsa5 closed form
                    assert self.lsa_lhead == "mirror" and self.lsa_unc == "none" and self.lsa_linit == "none" \
                        and self.lsa_sinit == "none" and self.lsa_gate_src == "sigma", "lsa_stats coarse / mixture flags"
                    if self.lsa_stats == "coarse":
                        self.qpred = nn.Sequential(nn.Linear(N_CF, qd), nn.GELU(), nn.Linear(qd, 4))
                        nn.init.zeros_(self.qpred[-1].weight)
                        nn.init.zeros_(self.qpred[-1].bias)
                    else:
                        self.qpred = nn.Module()  # lsa5: the regime mixture has no network
                        self.lsa_mixT = nn.Parameter(torch.full((C,), math.log(float(S))))  # the recency prior exp(-age / T)
                        self.lsa_sigm = nn.Parameter(torch.zeros(C))  # log multiplier of the level uncertainty
                elif not (self.lsa_fixed or self.lsa_cal2):
                    self.qpred = QPred(qd, int(g("lsa_qpred_heads", 2)), n_feat=self.lsa_ntok,
                                       n_out=3 + nv + nu, extra_in=nv, extra_out=nv + nu, detach_extra=det)
                if self.lsa_cal2:  # v731 cal2: the tiny transformer f_LSA; u_b / s_p weights of the finest stage (zero start)
                    n_reg = 6 + int(self.lsa_cal_cin)  # mean, log std, slope, position, log length, global flag (, c_in)
                    n_out = 4 + (2 if self.lsa_cal_fin == "up" else 0)  # dm, dl, c1, c2 (, u_b, s_p)
                    if self.lsa_cal_net == "dec":
                        assert self.lsa_cal_fin == "none", "lsa_cal_net dec: no u_b / s_p"
                    elif self.lsa_cal_net == "rnn":
                        self.lsa_calnet = CalRNN(int(g("lsa_cal_d", 24)), n_reg=n_reg, patch=16 if self.lsa_cal_raw else 0, n_out=n_out)
                    else:
                        self.lsa_calnet = CalNet(int(g("lsa_cal_d", 24)), int(g("lsa_qpred_heads", 2)), n_reg=n_reg,
                                                 patch=16 if self.lsa_cal_raw else 0, n_out=n_out)
                    if self.lsa_cal_fin == "up":
                        self.lsa_gam = nn.Parameter(torch.zeros(C))
                        self.lsa_kap = nn.Parameter(torch.zeros(C))
                if self.lsa_cal and not self.lsa_cal2:  # calibration weights of the predicted bin level / log scale (zero start = ReVIN)
                    self.lsa_rm = nn.Parameter(torch.zeros(C))
                    self.lsa_rs = nn.Parameter(torch.zeros(C))
                    if self.lsa_cal_in == "y0":  # f_LSA also reads the coarse forecast's bin features (zero start)
                        self.lsa_calhead = nn.Sequential(nn.Linear(N_CF, qd), nn.GELU(), nn.Linear(qd, 3 + nv))
                        nn.init.zeros_(self.lsa_calhead[-1].weight)
                        nn.init.zeros_(self.lsa_calhead[-1].bias)
                if self.lsa_uvx:  # v732 b.6-b.8: u_b and s_p from the regime mixture / from the coarse forecast
                    if self.lsa_uv in ("mix", "mixnet"):
                        self.lsa_mixT = nn.Parameter(torch.full((C,), math.log(float(S))))  # the recency prior exp(-age / T)
                    if self.lsa_uv in ("mixnet", "coarse"):
                        self.lsa_uvnet = nn.Sequential(nn.Linear(N_CS if self.lsa_uv == "mixnet" else N_CF, qd), nn.GELU(),
                                                       nn.Linear(qd, 2))
                        nn.init.zeros_(self.lsa_uvnet[-1].weight)
                        nn.init.zeros_(self.lsa_uvnet[-1].bias)
                if self.lsa_cshr:
                    self.lsa_ceta = nn.Parameter(torch.full((C,), 1.0))
                if self.lsa_cons:
                    self.cons = nn.Sequential(nn.Linear(N_CS, qd), nn.GELU(), nn.Linear(qd, 3))
                    nn.init.zeros_(self.cons[-1].weight)
                    nn.init.zeros_(self.cons[-1].bias)
                if self.lsa_trend == "damped":
                    self.lsa_kb = nn.Parameter(torch.zeros(C))
                    self.lsa_logTb = nn.Parameter(torch.full((C,), math.log(max(S / 2.0, 16.0))))
                if self.lsa_bandden:
                    self.lsa_bgain = nn.Parameter(torch.ones(C, self.L - 1))
                if self.lsa_lhead == "affine":  # v627 F1: the weights of the signed deviations (M segments + x_S), zeros
                    self.qpred_aff = nn.Parameter(torch.zeros(self.lsa_M + 1, qd))
                    self.qpred_aff_b = nn.Parameter(torch.zeros(self.lsa_M + 1))
                if self.lsa_unc_shrink:  # v627 F3: the shrinkage of the learned level change by sigma (0 = none)
                    self.lsa_ueta = nn.Parameter(torch.zeros(C))
                if self.lsa_linit == "ridge":  # v627 R1: the closed-form odd level term (zeros until init_from_data)
                    self.lsa_lvC = nn.Parameter(torch.zeros(self.lsa_M + 1, LSA_NE, LSA_NB))
                if self.lsa_sinit == "fit":  # v627 R2: the closed-form log-variance of the level residual
                    self.lsa_sgC = nn.Parameter(torch.zeros(LSA_NE, LSA_NB))
                if self.lsa_gate_on:
                    self.lsa_gamma = nn.Parameter(torch.full((C,), float(g("lsa_gate_init", 0.0))))
                if self.lsa_frame_mode != "local":  # the input frame is fixed (global: m0, s0 = RevIN; data: dataset statistics)
                    self.alpha_m.data.zero_()
                    self.alpha_s.data.zero_()
                    self.alpha_m.requires_grad_(False)
                    self.alpha_s.requires_grad_(False)
                if (self.lsa_nonstat or self.lsa_uvx) and self.lsa_gate_on and self.lsa_v_gate == "learned":
                    self.lsa_vlam = nn.Parameter(torch.zeros(C))
                if self.lsa_level == "decay":  # v621: per variable the regime time constant T = 1 / lambda (steps; log)
                    # and the end-value weight c of kappa = 1 / (1 + c u_0 n_0); closed-form start in init_from_data
                    # (the defaults = no decay, kappa ~ 0: the v620 hold of m_A)
                    self.lsa_logT = nn.Parameter(torch.full((C,), math.log(LSA_T_HOLD)))
                    self.lsa_logc = nn.Parameter(torch.full((C,), math.log(LSA_C_HOLD)))
                if self.lsa_sync:  # v622: the running moments of the two level corrections per variable and lead bin:
                    # E a_q^2, E a_q a_z, E a_z^2, E a_q r, E a_z r (start: identity, gains (1, 1) = v621's full use)
                    self.register_buffer("lsa_mom", torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0]).repeat(C, self.lsa_nb, 1))
            elif not self.net.stat_stage:  # D-A (R23): the decoder's stage 0 gives the frame change instead
                self.pred = StatPredictor(self.n_feat + self.net.d, n_frame)
            self.lin_split = bool(g("linear_split", False)) and self.net.skip_len > 0  # F-C (R23)
            self.decay = str(g("level_decay", "exp"))  # exp: e^(-tau / T_delta) (R21) | hyper: 1 / (1 + tau / T_delta)
            assert self.decay in ("exp", "hyper"), self.decay
            # B2a: the predicted level change is bounded (delta_bound sigma; 0 = unbounded, no decay: R20) and fades
            # with the lead (time constant T_delta, learned, in [16, delta_T_max] steps), as v4's correction
            self.d_bound = float(g("delta_bound", 1.0) or 0.0)
            self.td_max = float(g("delta_T_max", 96))
            if not self.lsa:  # LSA: f_qpred's level change is bounded (lsa_level_bound), the lead law is learned
                self.log_td = nn.Parameter(torch.tensor(math.log(float(g("delta_T_init", 48)))))
            # N1 (R22): the future level = the predicted one (direct) | through alpha_m as the input frame (frame: R21)
            self.level_direct = str(g("future_level", "frame")) == "direct"
            # N4 (R22): g(tau) = 1 / (1 + tau / T_g) on the network part, T_g = T_min + e^theta (closed-form group)
            self.shrink_on = bool(g("lead_shrink", False))
            self.tg_min = float(g("lead_shrink_T_min", 48))
            if self.shrink_on:
                self.log_tg = nn.Parameter(torch.full((C,), math.log(float(g("lead_shrink_T_init", 2000)) - self.tg_min)))
        # K1 / K2 (R25, normalised): the kriging anchor curve and the lead scale of the future frame
        self.krig = self.normed and bool(g("krig", False))
        self.krig_scale = self.krig and bool(g("krig_scale", False))
        if self.krig:
            gs = math.ceil(C / min(C, int(g("krig_groups", 16))))
            self.krig_gs, self.krig_K = gs, math.ceil(C / gs)  # contiguous seriation blocks of gs variables
            self.krig_nug = float(g("krig_nugget", 1e-3))  # x gamma(1)
            # v610 C2: R1 robust anchor (krig_robust: per group, the random-walk variogram gamma(h) = h where the last
            # value beats the fitted kriging on the later training windows); R3 the weights cached at evaluation
            self.krig_robust = bool(g("krig_robust", False))
            self.krig_cache = bool(g("krig_cache", True))
            self._krig_w = None
            self.krig_hmax = S + max(H, int(g("krig_max_lead", 720)))  # beyond: a linear tail (horizon-free)
            self.register_buffer("krig_g", torch.arange(self.krig_hmax + 1).float()[None].repeat(self.krig_K, 1))
            self.krig_theta = nn.Parameter(torch.zeros(self.krig_K, 4))  # the variogram correction, zero start
            if self.krig_scale:
                self.register_buffer("krig_c", torch.ones(C))  # E fl^2 / sigma^2 per channel (training windows)
                self.krig_logk = nn.Parameter(torch.tensor(math.log(32.0)))  # the shrinkage (init: the NLL grid)
                self.krig_eta = nn.Parameter(torch.zeros(self.krig_K))  # log scale multiplier per group
        # A-0 (R24, norm none): the shift-free coordinate of the last value (none: R23, the raw input)
        self.anchor = str(g("anchor", "none")) if not self.normed else "none"
        assert self.anchor in ("none", "last"), self.anchor
        # n-ablation (2026-11-22, components/v7_plugin_norm.py): a plug-in normaliser (SAN / Dish-TS / FAN) in place of
        # LSA (norm none, no anchor): the network forecasts in its frame, every stage forecast is denormalised by it
        self.plug_name = str(g("plugin_norm", "none"))
        self.plug = v7_plugin_norm.build(self.plug_name, S, H, C, g)
        if self.plug is not None:
            assert self.norm == "none", "plugin_norm needs norm none (it replaces LSA)"
            self.anchor = "none"
            self.plug_w = float(g("plug_aux_w", 1.0))
        self.kappa_logit = nn.Parameter(torch.zeros(C)) if self.ext else None  # the Kalman gain at init
        self.tmpl_on = (self.ext or self.lsa) and bool(g("template", True))
        self.n_per = int(g("template_periods", 2))
        self.p_max = int(g("template_max_period", 1008))
        if self.tmpl_on:
            self.gamma = nn.Parameter(torch.ones(C, self.n_per))  # template amplitudes (1 = the training profile)
            self.register_buffer("periods", torch.zeros(self.n_per, dtype=torch.long))
            self.register_buffer("prof", torch.zeros(self.n_per, C, self.p_max))
        # 1-A / 7-A: the template amplitude measured per window (least squares on the components, shrunk to gamma by
        # n_cycles / (n_cycles + amp_shrink)), relaxed with the lead back to gamma (T_a per period, learned)
        self.amp_win = self.tmpl_on and bool(g("amp_window", True))
        self.amp_k = float(g("amp_shrink", 1.0))
        self.amp_T0 = float(g("amp_T_init", 2.0))  # periods
        # v624 R1: the window's own residual periodic profile (mean of its last floor(S / P) cycles of x - template,
        # zero-mean, shrunk by n_c / (n_c + k)) added to the template at every lead; P > S: none
        self.win_prof = self.tmpl_on and bool(g("window_profile", False))
        self.win_prof_k = float(g("window_profile_k", 2.0))
        # v624: every detected period refined by epoch folding within +- 3 % (the ACF peak can sit a few steps off)
        self.per_refine = bool(g("period_refine", False))
        if self.amp_win:
            self.log_ta = nn.Parameter(torch.zeros(self.n_per))  # init_from_data: log(amp_T_init x P)
        # 7-B: the held level relaxes with the lead towards the window mean (closed-form grid start at init)
        self.mix_on = self.ext and bool(g("level_mix", True))
        if self.mix_on:
            self.mix_beta = nn.Parameter(torch.zeros(C))
            self.log_tm = nn.Parameter(torch.full((C,), math.log(96.0)))
        self.stage_view = str(g("stage_view", "joint"))  # joint (= the labels' operator) | future (R20)
        self.stage_target = str(g("stage_target", "cumulative"))  # cumulative (the MSPR versions) | increment (R20)
        self.register_buffer("perm", torch.arange(C))  # seriation: rank -> channel
        self.register_buffer("chan_std", torch.ones(C))
        self.register_buffer("chan_mean", torch.zeros(C))
        self.register_buffer("band_scale", torch.ones(self.L))
        self.floor = float(g("scale_floor", 0.05))
        self.seg_out = self.net.seg
        self.interp = bool(g("frame_interp", False))
        self.stage_w = float(g("stage_loss_weight", 0.1)) if self.mspr_on else 0.0
        self.stat_w = float(g("stat_loss_weight", 0.1)) if self.normed else 0.0
        self.level_w = float(g("stat_level_weight", 0.25))
        self.loss_scale = str(g("loss_scale", "data"))
        assert self.loss_scale in ("data", "frame"), self.loss_scale
        # c15 (2026-11-21): the error of the forecast terms (final output + MSPR stage outputs): mae |e| (default, every
        # earlier run) | mse e^2 (the stage terms then divide by the squared band scales); the LSA statistics loss stays MAE
        self.fc_loss = str(g("fc_loss", "mae")).replace("+", "_")  # mae | mse | mse_mae (c22, 2026-11-21: e^2 + |e|)
        assert self.fc_loss in ("mae", "mse", "mse_mae"), self.fc_loss
        self.p_err = {"mae": 1, "mse": 2, "mse_mae": 3}[self.fc_loss]  # 3 = the sum of both
        self.diag = bool(g("diagnostics", True))
        net = self.net
        self.record_info = {"setting": ("b" if self.mspr_on else "a") + str(NORMS.index(self.norm)),
                            "tokens_in": net.rows * (net.n_in + net.n_seg_tok + net.n_stat_tok), "tokens_out": net.rows * math.ceil(H / net.seg),
                            "rows": net.rows, "P_c": net.P_c, "lead_bins": net.n_bins, "dropout": round(net.drop, 3),
                            "skip_len": net.skip_len, "delta_bound": getattr(self, "d_bound", None),
                            "amp_window": self.amp_win, "level_mix": self.mix_on, "stage_view": self.stage_view,
                            "dec_self_attn": net.dec_self, "basis_from_bin": min(net.basis_from, 99),
                            "stage_head": "band" if net.band else "full",
                            "dec_self": f"{'row' if net.self_row else 'all'}<{net.self_stages}" if net.dec_self else "off",
                            "future_level": ("direct" if self.level_direct else "frame") if self.normed else None,
                            "lead_shrink": getattr(self, "shrink_on", None),
                            "stats_stage": net.stat_stage, "detail_zero_mean": net.zero_mean,
                            "linear_split": getattr(self, "lin_split", None), "seg_tokens": net.n_seg_tok,
                            "seg_in_tok": net.seg_in_tok, "soft_groups": net.emb.soft, "dec_progressive": net.progressive,
                            "head_shared": net.shared_head, "stage_input_ffn": net.stage_in, "skip_rank": net.skip_rank,
                            "anchor": self.anchor, "copy_head": net.copy, "phase": net.phase is not None,
                            "krig": ("anchor+scale" if self.krig_scale else "anchor") if self.krig else None,
                            "level_decay": getattr(self, "decay", None) if getattr(self, "d_bound", 0) > 0 else None,
                            "lsa": f"M{self.lsa_M}/l{self.lsa_G}/bic{self.lsa_bic:g}/{self.lsa_denorm}/{self.lsa_level}"
                                   + (f"/sync{self.lsa_nb}/{self.lsa_target}" if self.lsa_sync else "")
                                   + ("/parity" if self.lsa_parity and "mirror" in (self.lsa_lhead, self.lsa_shead) else "")
                                   + (f"/owner-{self.lsa_owner}" if self.lsa_denorm == "first" else "")
                                   + ("/bandnorm" if self.lsa_band_norm else "")
                                   + (f"/wprof{self.win_prof_k:g}" if self.win_prof else "")
                                   + ("/pref" if self.per_refine else "")
                                   + (f"/nonstat-{self.lsa_v_gate}" + ("-net" if self.lsa_v_net else "")
                                      + ("-det" if self.lsa_v_detach else "") if self.lsa_nonstat else "")
                                   + (f"/centre-{self.lsa_centre}" if self.lsa_centre != "segment" else "")
                                   + ("/fquery" if self.lsa_fq else "")
                                   + ("/affine" if self.lsa_lhead == "affine" else "")
                                   + ("/evenS" if self.lsa_shead == "even" else "")
                                   + (f"/unc{self.lsa_unc_beta:g}" + ("-shrink" if self.lsa_unc_shrink else "")
                                      + ("-gate" if self.lsa_gate_src == "sigma" else "")
                                      + ("-fq" if self.lsa_fq3 == "sigma" else "") if self.lsa_unc == "nll" else "")
                                   + ("/lvl-ridge" if self.lsa_linit == "ridge" else "")
                                   + ("/sig-fit" if self.lsa_sinit == "fit" else "")
                            if self.lsa else None}
        if self.plug is not None:
            self.record_info["plugin_norm"] = self.plug_name
        self._dg = {}

    # --------------------------------------------------------------------------------------------- helpers
    def rows(self, t, B):
        """a per-channel table (C) -> rows (B C) in seriation order."""
        return t[self.perm].repeat(B)

    def expand(self, m, s, T):
        """per-segment frames (N x n) -> per-step (N x T): constant, or linear between the segment centres."""
        n = m.shape[1]
        if not self.interp or n == 1:
            idx = torch.clamp(torch.arange(int(T), device=m.device) * int(n) // int(T), max=int(n) - 1)  # int: FLOPs tracing
            return m[:, idx], s[:, idx]
        c = (torch.arange(n, device=m.device, dtype=m.dtype) + 0.5) * T / n - 0.5
        t = torch.arange(T, device=m.device, dtype=m.dtype)
        pos = torch.clamp(torch.searchsorted(c, t) - 1, 0, n - 2)
        w = ((t - c[pos]) / (c[pos + 1] - c[pos])).clamp(0, 1)
        ls = torch.log(s)
        return m[:, pos] * (1 - w) + m[:, pos + 1] * w, torch.exp(ls[:, pos] * (1 - w) + ls[:, pos + 1] * w)

    def out_segments(self, H, device, dtype):
        """the future segments (16 steps): their count and lead centres."""
        n = int(math.ceil(H / self.seg_out))
        lo = torch.arange(n, device=device, dtype=dtype) * self.seg_out + 1
        hi = torch.clamp(lo + self.seg_out - 1, max=int(H))
        return n, (lo + hi) / 2

    def refine_periods(self, ser, mask, t_abs, per, msg):
        """v624 period_refine: each detected period -> refine_period (epoch folding within +- 3 %), duplicates dropped."""
        if not self.per_refine or not per:
            return per
        out = []
        for P in per:
            Q = refine_period(ser, mask, t_abs, P)
            if all(abs(Q - o) > 2 for o in out):
                out.append(Q)
        if out != list(per):
            msg.append(f"[TSv7] periods refined by epoch folding: {list(per)} -> {out}")
        return out

    def template_active(self):
        return self.tmpl_on and int(self.periods[0]) > 0

    def components(self, t0, T, B):
        """the unit seasonal components (amplitude 1 = the training profile) at the absolute rows t0 .. t0 + T - 1
        -> {period slot: (B C) x T} (seriation order, data units)."""
        ph = t0.long()[:, None] + torch.arange(T, device=t0.device)[None]  # B x T
        out = {}
        for p in range(self.n_per):
            P = int(self.periods[p])
            if P <= 0:
                continue
            v = self.prof[p][:, :P][:, ph % P].permute(1, 0, 2) * self.chan_std[None, :, None]  # B x C x T
            out[p] = v[:, self.perm].reshape(B * self.C, T)
        return out

    def template(self, t0, T, B):
        """the training template gamma x components -> (B C) x T."""
        return sum(self.rows(self.gamma[:, p], B)[:, None] * c for p, c in self.components(t0, T, B).items())

    def seasonal(self, u, t0, H, B):
        """the template in the window (N x S) and at the leads 1..H (N x H), and the window amplitudes (N x n).
        amp_window (1-A): a = gamma + lam (a^ - gamma), a^ = the least squares of the centred window on the centred
        components, lam = (S / P) / (S / P + amp_shrink); 7-A: the lead amplitude gamma + (a - gamma) e^(-tau / T_a)."""
        N, S = u.shape
        comps = self.components(t0, S + H, B)
        ps = list(comps)
        g = torch.stack([self.rows(self.gamma[:, p], B) for p in ps], 1)  # N x n
        a_in = g
        if self.amp_win:
            X = torch.stack([comps[p][:, :S] for p in ps], 2)
            X = X - X.mean(1, keepdim=True)  # N x S x n
            y = (u - u.mean(1, keepdim=True))[:, :, None]
            G = X.transpose(1, 2) @ X
            eye = torch.eye(len(ps), device=u.device, dtype=u.dtype)
            G = G + (1e-3 * G.diagonal(dim1=1, dim2=2).mean(1) + 1e-8)[:, None, None] * eye
            a_hat = torch.linalg.solve(G, X.transpose(1, 2) @ y)[..., 0].clamp(-1.0, 3.0)
            c = torch.tensor([S / float(self.periods[p]) for p in ps], device=u.device, dtype=u.dtype)
            a_in = g + (c / (c + self.amp_k)) * (a_hat - g)
            tau = torch.arange(1, H + 1, device=u.device, dtype=u.dtype)
            dec = torch.exp(-tau[None] / torch.exp(self.log_ta[ps])[:, None])  # n x H
            a_out = g[:, :, None] + (a_in - g)[:, :, None] * dec[None]  # N x n x H
        else:
            a_out = g[:, :, None].expand(N, len(ps), H)
        tin = sum(a_in[:, i, None] * comps[p][:, :S] for i, p in enumerate(ps))
        tout = sum(a_out[:, i] * comps[p][:, S:] for i, p in enumerate(ps))
        if self.win_prof:
            tout = tout + self.window_profile(u - tin, ps, H)
        return tin, tout, a_in

    def window_profile(self, r, ps, H):
        """v624 R1: the window's residual periodic shape at the leads 1..H (N x H). Per detected period P <= S (in
        order, each on the residual of the previous): q = the mean of the last n_c = floor(S / P) cycles of r (the input
        minus the template), zero-mean over the cycle, shrunk by n_c / (n_c + k) (empirical Bayes: one cycle = one noisy
        draw of the shape), held at every lead in phase (lead tau has the phase of window step S - 1 + tau). Even and
        periodic: adds no drift (lsa_parity), and the 16-step group means it adds belong to the template, not the level."""
        N, S = r.shape
        out = r.new_zeros(N, H)
        for p in ps:
            P = int(self.periods[p])
            nc = S // P
            if nc < 1:
                continue
            seg = r[:, S - nc * P:].reshape(N, nc, P).mean(1)
            q = (seg - seg.mean(1, keepdim=True)) * (nc / (nc + self.win_prof_k))  # column j = window step S - nc P + j
            out = out + q[:, torch.arange(H, device=r.device) % P]
            r = r - q[:, (torch.arange(S, device=r.device) - (S - nc * P)) % P]
        return out

    def level_mix(self, ref, mu, H, B):
        """7-B: the change of the held level with the lead, beta (1 - e^(-tau / T_m)) (mu - ref) -> N x H."""
        tau = torch.arange(1, H + 1, device=ref.device, dtype=ref.dtype)
        beta = self.rows(self.mix_beta.clamp(0, 1), B)
        Tm = self.rows(torch.exp(self.log_tm), B)
        return beta[:, None] * (1 - torch.exp(-tau[None] / Tm[:, None])) * (mu - ref)[:, None]

    def stage_out(self, u, F_, s):
        """block 0: the stage-s forecast from its full forecast F_ (N x H): the MSPR view s of [input, F_] on the
        future (joint: the labels' operator, so F_ = y gives exactly the label), or of F_ alone (future, R20)."""
        if s >= self.L - 1:
            return F_
        if self.stage_view == "future":
            return self.mspr.view(F_, s)
        S = u.shape[1]
        return self.mspr.view(torch.cat([u, F_], 1), s)[:, S:]

    def phase_feats(self, t_abs):
        """M1: sin / cos of 2 pi k t / P (k = 1, 2) for the detected periods at the absolute times t_abs (B x n) ->
        B x n x 4 n_per (zeros for an empty period slot)."""
        out = []
        per = self.net.basis_periods  # the detected periods (= the template's with an active template)
        for p in range(len(per)):
            P = int(per[p])
            for k in (1, 2):
                if P > 0:
                    a = 2 * math.pi * k * torch.remainder(t_abs, P) / P
                    out += [torch.sin(a), torch.cos(a)]
                else:
                    out += [torch.zeros_like(t_abs)] * 2
        return torch.stack(out, -1)

    def delta_T(self):
        return torch.exp(self.log_td).clamp(float(self.seg_out), self.td_max)

    def level_change(self, D0, tau_k):
        """B2a: the predicted level change (sigma units, N x n_seg) -> bounded and decaying with the lead (exp: R21;
        hyper, R23: 1 / (1 + tau / T_delta), T_delta up to delta_T_max)."""
        if self.d_bound <= 0:
            return D0
        r = tau_k / self.delta_T()
        dec = 1.0 / (1.0 + r) if self.decay == "hyper" else torch.exp(-r)
        return self.d_bound * torch.tanh(D0 / self.d_bound) * dec[None]

    def lead_T(self):
        return self.tg_min + torch.exp(self.log_tg)

    def lead_shrink(self, H, B, device, dtype):
        """N4: g(tau) = 1 / (1 + tau / T_g) per row -> N x H (None: off)."""
        if not getattr(self, "shrink_on", False):
            return None
        tau = torch.arange(1, H + 1, device=device, dtype=dtype)
        return 1.0 / (1.0 + tau[None] / self.rows(self.lead_T(), B)[:, None])

    def skip_input(self, xn):
        """B1: the last skip_len normalised input steps ((B C) x S -> (B C) x skip_len; left replicate pad)."""
        n = self.net.skip_len
        if not n:
            return None
        S = xn.shape[1]
        return xn[:, S - n:] if S >= n else torch.cat([xn[:, :1].expand(len(xn), n - S), xn], 1)

    def level(self, u, B):
        """the filtered level of the rows u ((B C) x S) with the per-channel gain kappa."""
        k = torch.sigmoid(self.rows(self.kappa_logit, B))
        return (level_weights(k, u.shape[1]) * u).sum(1)

    def krig_variogram(self, n):
        """K1: the normalised variograms of the groups (K x n), the training one x exp(theta . B(h)) (the log-lag
        splines of the frame predictor; theta = 0: the closed form)."""
        h = torch.arange(n, device=self.krig_g.device, dtype=self.krig_g.dtype)
        return extend_variogram(self.krig_g, n) * torch.exp(lead_splines(h, 4) @ self.krig_theta.T).T

    def krig_weights(self, S, H, dtype):
        """K1 weights / variances (kriging()); R3: cached at evaluation (they depend on the variogram parameters
        only, fixed then): the anchor costs C S H multiply-adds per window instead of a solve per forward."""
        key = (S, H, dtype, self.krig_g.device)
        if not self.training and self.krig_cache and self._krig_w is not None and self._krig_w[0] == key:
            return self._krig_w[1]
        w, var = kriging(self.krig_variogram(S + H).double(), S, H, self.krig_nug)
        w, var = w.to(dtype), var.to(dtype)
        if not self.training and self.krig_cache:
            self._krig_w = (key, (w.detach(), var.detach()))
        return w, var

    def train(self, mode=True):
        if mode and getattr(self, "krig", False):
            self._krig_w = None  # R3: the cache follows the parameters (they change in training only)
        return super().train(mode)

    def load_state_dict(self, state_dict, strict=True, **kw):
        if getattr(self, "krig", False):
            self._krig_w = None
        return super().load_state_dict(state_dict, strict=strict, **kw)

    def krig_frame(self, u, sig, H, B):
        """K1 / K2 on the deseasonalised rows u ((B C) x S, seriation order) -> the anchor curve (N x H) and the
        lead scale relative to sigma (N x H, constant per 16-step segment; None without K2)."""
        S = u.shape[1]
        C, gs = self.C, self.krig_gs
        w, var = self.krig_weights(S, H, u.dtype)
        U = u.reshape(B, C, S)
        A = torch.cat([U[:, k * gs:(k + 1) * gs] @ w[k] for k in range(self.krig_K)], 1).reshape(B * C, H)
        if not self.krig_scale:
            return A, None
        k = torch.exp(self.krig_logk)
        fl2 = u.diff(dim=1).pow(2).mean(1)
        f2 = ((S - 1) * fl2 + k * self.rows(self.krig_c, B) * sig ** 2) / (S - 1 + k)
        grp = torch.arange(C, device=u.device) // gs  # rank -> group
        v = var.clamp(min=1e-4)[grp] * torch.exp(2 * self.krig_eta[grp])[:, None]  # C x H
        rho = torch.sqrt(v[None] * (f2 / 2).view(B, C, 1)).reshape(B * C, H) / sig[:, None]
        rho = seg_mean(rho, self.seg_out).repeat_interleave(self.seg_out, 1)[:, :H]  # the frame is per segment
        return A, rho.clamp(1e-2, 1e2)

    def patches(self, v):
        """N x S (x F) -> N x n_in x P (x F ...): 16-step patches, stride 8, anchored at the window end."""
        start = (v.shape[1] - self.P) % self.stride
        return v[:, start:].unfold(1, self.P, self.stride)

    # ---------------------------------------------------------------------------------------------- forward
    def analyse_input(self, u, B, tin=None):
        """steps 0-2 on the rows u ((B C) x S): the template removal, statistics, the input frames, the network
        inputs."""
        if tin is not None:
            u = u - tin
        N, S = u.shape
        C, n_in = self.C, self.net.n_in
        if not self.normed:  # A-0: x - x_S (anchor last) or the raw input
            anc = u[:, -1] if self.anchor == "last" else None
            xn = u if anc is None else u - anc[:, None]
            return dict(u=u, xn=xn, anc=anc, xp=self.patches(xn).reshape(B, C, n_in, self.P))
        if self.lsa:
            return self.analyse_lsa(u, B)
        floor = self.floor * self.rows(self.chan_std, B)
        st = analyse(u, floor, self.ext, self.mspr.views(u) if self.mspr_on else None)
        mu, sig = st["mu"], st["sigma"]
        ref = self.level(u, B) if self.ext else mu
        a_m, a_s = self.rows(self.alpha_m, B), self.rows(self.alpha_s, B)
        pad = (-S) % self.seg_out
        up = torch.cat([u[:, :1].expand(N, pad), u], 1) if pad > 0 else u
        mu_k, sig_k = segment_stats(up, up.shape[1] // self.seg_out, floor)
        m_k, s_k = frame(ref, sig, mu_k, sig_k, a_m, a_s)
        M, Sx = self.expand(m_k, s_k, up.shape[1])
        M, Sx = M[:, pad:], Sx[:, pad:]
        xn = (u - M) / Sx
        F_ = st["feats"]
        off = torch.stack([(M - ref[:, None]) / sig[:, None], torch.log(Sx / sig[:, None])], 2)  # N x S x 2
        tf = self.patches(off).mean(-1).clamp(-10, 10)  # the local frame offsets per patch (M2: no broadcast)
        sf = None
        if self.mspr_on:
            sf = torch.stack([F_[:, -2 * self.L:-self.L], F_[:, -self.L:]], 2).reshape(B, C, self.L, 2)
        seg = self.seg_feats(up, mu_k, sig_k, ref, sig, B)
        return dict(u=u, xn=xn, xp=self.patches(xn).reshape(B, C, n_in, self.P), st=st, ref=ref, a_m=a_m, a_s=a_s,
                    floor=floor, tok_feats=tf.reshape(B, C, n_in, -1), feats=F_, stage_feats=sf,
                    row_stats=F_.reshape(B, C, -1), seg_feats=seg)

    def seg_feats(self, up, mu_k, sig_k, ref, sig, B):
        """S2: per input 16-step segment (mu_k - ref) / sigma, log sigma_k / sigma, the slope / sigma (None: off)."""
        if not self.net.n_seg_in:
            return None
        N, L = len(up), self.seg_out
        w = up.view(N, -1, L)
        tc = torch.arange(L, device=up.device, dtype=up.dtype) - (L - 1) / 2
        slope = (w * tc).sum(2) / tc.pow(2).sum() * L  # the change across the segment
        return torch.stack([(mu_k - ref[:, None]) / sig[:, None], torch.log(sig_k / sig[:, None]),
                            slope / sig[:, None]], 2).clamp(-10, 10).reshape(B, self.C, -1, 3)

    def lsa_segments(self, u, floor):
        """LSA 1 + 2 on the rows u (N x S) -> the slot of every step (N x S, 0 = the last segment), the count M (N),
        the statistics (lsa_stats)."""
        N, S = u.shape
        G = self.lsa_G
        if self.lsa_groups == "uniform":  # v731 b4+: M equal groups counted from the window end (slot 0 = the last)
            Mu = self.lsa_M
            if self.lsa_bin == "input":  # rev 10: the groups have the length Lg = S // M (the remainder joins the oldest group)
                slot = ((S - 1 - torch.arange(S, device=u.device)) // max(1, S // Mu)).clamp(max=Mu - 1)[None].expand(N, S).contiguous()
            else:
                slot = ((S - 1 - torch.arange(S, device=u.device)) * Mu // S)[None].expand(N, S).contiguous()
            return slot, torch.full((N,), Mu, device=u.device, dtype=torch.long), lsa_stats(u, slot, Mu, floor, robust=self.lsa_robust)
        pad = (-S) % G
        x0 = u if self.lsa_seg_src == "raw" else self.mspr.view(u, 0)  # the coarsest MSPR view (v731 cal: the raw input)
        x0 = torch.cat([x0[:, :1].expand(N, pad), x0], 1) if pad > 0 else x0
        sig2 = torch.maximum(u.diff(dim=1).abs().median(1).values / 0.6745, 1e-3 * floor).pow(2) / 2  # noise (MAD)
        slot, M = bic_segments(x0 - x0.mean(1, keepdim=True), sig2, self.lsa_M, G, self.lsa_bic)
        slot = slot[:, pad:]
        q = lsa_stats(u, slot, self.lsa_M, floor, robust=self.lsa_robust)
        if self.lsa_nonstat:  # v625: v per segment (the mean over its l_min-step bins) and over the window
            q["v"], q["v_all"] = lsa_nonstat(u, slot, self.lsa_M, G, floor)
            q["v"] = q["v"] * q["valid"].to(u.dtype)
        return slot, M, q

    def analyse_lsa(self, u, B):
        """LSA steps 1-3 on the rows u ((B C) x S): segments, Q_in, the regime-shrunk RevIN frame, the network inputs
        (the per-patch frame offsets + u, the Q_in tokens as the row statistics (+ MSPR), the S2 segment features)."""
        N, S = u.shape
        C, n_in = self.C, self.net.n_in
        floor = self.floor * self.rows(self.chan_std, B)
        # v623: the statistics are closed-form measurements of the input, without gradient (with the template, u =
        # x - tin depends on its amplitude; the backward of std / sqrt on a flat stretch is 0 / 0 = NaN); the
        # normalised input below keeps the gradient through u
        ud = u.detach()
        slot, M, q = self.lsa_segments(ud, floor)
        st = analyse(ud, floor, False, self.mspr.views(ud) if (self.mspr_on and not self.lsa_dec) else None)
        m0, s0 = q["m0"], q["s0"]
        a_m = self.rows(self.alpha_m, B).clamp(0, 1)
        a_s = self.rows(self.alpha_s, B).clamp(0, 1)
        mu_k = m0[:, None] + a_m[:, None] * q["w"] * q["m"]  # D4: the regime-shrunk RevIN frame per segment
        ls_k = torch.log(s0)[:, None] + a_s[:, None] * q["w"] * torch.log(q["s"] / s0[:, None])
        Mx, Sx = mu_k.gather(1, slot), torch.exp(ls_k).gather(1, slot)
        bk = bk_eff = None
        if self.lsa_in_global:  # rev 5 b7: the encoder reads the global (ReVIN) frame; the group statistics reach it as tokens only
            Mx, Sx = m0[:, None].expand_as(u), s0[:, None].expand_as(u)
            if self.lsa_in_mode == "none":  # rev 7 a: no input normalisation (the benchmark series are already scaled by the dataset)
                Mx, Sx = torch.zeros_like(u), torch.ones_like(u)
        if self.lsa_in_slope:  # rev 3: the group slope too (the same reliability shrink and weight as the mean): detrended groups
            bk = slot_slope(ud, slot, self.lsa_M)  # N x M, data units per step
            tt = torch.arange(S, device=u.device, dtype=u.dtype)[None] - ((S - 1) - q["age"]).gather(1, slot)
            bk_eff = a_m[:, None] * q["w"] * bk
            if not self.lsa_in_global:
                Mx = Mx + bk_eff.gather(1, slot) * tt
        if self.lsa_frame_mode == "data":  # v732 a1 / b1: the dataset's mean and std, no instance statistics
            Mx = self.rows(self.chan_mean, B)[:, None].expand_as(u)
            Sx = self.rows(self.chan_std, B)[:, None].expand_as(u)
        xn = (u - Mx) / Sx
        xg = (u - m0[:, None]) / s0[:, None]  # rev 3: the global frame (ReVIN): the frame of the stages z, the skip / copy paths
        uk, mk_, sk_, ak_ = q["u"][:, :self.lsa_M].clone(), m0[:, None] + q["m"], q["s"], q["age"]  # closed-form mixture inputs
        qt = q
        if self.lsa_in_view == "coarse":  # v732 x.4: f_LSA reads the regime statistics of the coarsest view X_0
            qt = lsa_stats(self.mspr.view(ud, 0), slot, self.lsa_M, floor, robust=self.lsa_robust)
            for k_ in ("v", "v_all"):
                if k_ in q:
                    qt[k_] = q[k_]
        if not self.lsa_in_unc:  # v732: no uncertainty / non-stationarity at the input
            qt = dict(qt, u=torch.zeros_like(qt["u"]), u_all=torch.zeros_like(qt["u_all"]))
            if "v" in qt:
                qt["v"], qt["v_all"] = torch.zeros_like(qt["v"]), torch.zeros_like(qt["v_all"])
            q = dict(q, u=torch.zeros_like(q["u"]))
        offs = [(Mx - m0[:, None]) / s0[:, None], torch.log(Sx / s0[:, None]), q["u"].gather(1, slot)]
        if self.lsa_in_slope:  # the slope across one 16-step patch, in s0 units
            offs.append((bk_eff * self.lsa_G / s0[:, None]).gather(1, slot))
        off = torch.stack(offs, 2)
        tf = self.patches(off).mean(-1).clamp(-10, 10)
        tok = lsa_tokens(qt, S, self.lsa_G)
        F_ = (tok if self.lsa_v_net or not self.lsa_nonstat else tok[..., :N_TOK]).flatten(1)  # v625: v in f_qpred only
        sf = None
        if self.mspr_on and not self.lsa_dec:
            Fm = st["feats"][:, -2 * self.L:]
            F_ = torch.cat([F_, Fm], 1)
            sf = torch.stack([Fm[:, :self.L], Fm[:, self.L:]], 2).reshape(B, C, self.L, 2)
        seg = None
        if self.net.n_seg_in:
            pad = (-S) % self.seg_out
            up = torch.cat([ud[:, :1].expand(N, pad), ud], 1) if pad > 0 else ud
            mu16, sig16 = segment_stats(up, up.shape[1] // self.seg_out, floor)
            seg = self.seg_feats(up, mu16, sig16, m0, s0, B)
        lsa = dict(uk=uk, mk=mk_, sk=sk_, agek=ak_, validk=q["valid"], tokens=tok,
                   valid=torch.cat([q["valid"], torch.ones_like(q["valid"][:, :1])], 1), M=M,
                   mA=m0 + q["w"][:, 0] * q["m"][:, 0], sA=torch.exp(ls_k[:, 0]), m0=m0, s0=s0,
                   u0=q["u"][:, 0] if self.lsa_in_unc else torch.full_like(m0, 0.5),
                   n0=q["n"][:, 0], xS=ud[:, -1])
        if self.lsa_cal2:  # rev 3: f_LSA's group tokens (N x (M + 1) x 6): mean, log std, slope, position, log length, global flag
            G, M_ = self.lsa_G, self.lsa_M
            sl_g = (bk * q["n"] / s0[:, None]) if bk is not None else torch.zeros_like(q["m"])  # the change across the group, s0 units
            sl_w = slot_slope(ud, torch.zeros_like(slot), 1)[:, 0] * S / s0 if bk is not None else torch.zeros_like(m0)
            one = torch.ones_like(m0)
            gtok = torch.stack([q["m"] / s0[:, None], torch.log(q["s"] / s0[:, None]), sl_g,
                                ((S - 1) - q["age"]) / (S - 1), torch.log(q["n"].clamp(min=1) / G), torch.zeros_like(sl_g)], 2)
            wtok = torch.stack([0 * one, 0 * one, sl_w, 0.5 * one, math.log(S / G) * one, one], 1)
            lsa["reg"] = torch.cat([gtok * q["valid"].to(u.dtype)[..., None], wtok[:, None]], 1).clamp(-10, 10)
            lsa["pos"] = torch.cat([-q["age"], torch.full_like(m0, -(S - 1) / 2)[:, None]], 1)
        if self.lsa_cal_cin:  # v731 b5: c_in per group (+ the whole window as the global token)
            lsa["cin"] = torch.cat([group_conf(ud, slot, self.lsa_M, floor) * q["valid"].to(ud.dtype),
                                    group_conf(ud, torch.zeros_like(slot), 1, floor)], 1)
        if self.lsa_nonstat:
            lsa["v0"] = q["v"][:, 0] if self.lsa_in_unc else torch.full_like(m0, 0.2)  # v625: the start of the predicted v
        if self.lsa_trend == "damped":  # v731 lsa6: the slope of the coarsest view over the last S / 4 steps (data units / step)
            x0 = self.mspr.view(ud, 0)
            xt = x0[:, -max(16, S // 4):]
            tt = torch.arange(xt.shape[1], device=ud.device, dtype=ud.dtype) - (xt.shape[1] - 1) / 2
            lsa["b0"] = (tt * (xt - xt.mean(1, keepdim=True))).sum(1) / tt.pow(2).sum()
        if self.lsa_bandden:  # v731 lsa8: the std of every band increment in every input regime (N x M x (L - 1))
            V = self.mspr.views(ud)
            lsa["bsd"] = torch.stack([slot_moments(V[k] - V[k - 1], slot, self.lsa_M, 0.01 * floor)[2]
                                      for k in range(1, self.L)], -1)
        return dict(u=u, xn=xn, xp=self.patches(xn).reshape(B, C, n_in, self.P), st=st, ref=m0, floor=floor,
                    tok_feats=tf.reshape(B, C, n_in, -1), feats=F_, stage_feats=sf, row_stats=F_.reshape(B, C, -1),
                    seg_feats=seg, lsa=lsa, xg=xg, xpg=self.patches(xg).reshape(B, C, n_in, self.P))

    def lsa_predict(self, a, H, B):
        """LSA step 4: f_qpred (Q_in only, independent of the decoder) -> the future groups, the level change dm, the
        closed-form level base (N x H), the group levels m_out, log scales ls_out, u_out (, v625: v_out)."""
        if self.lsa_fixed or self.lsa_cal:
            return self.lsa_predict_fixed(a, H, B)
        q = a["lsa"]
        n_g, idx, tau = future_groups(H, self.S, self.lsa_M, q["s0"].device, q["s0"].dtype)
        D, h = self.lsa_qpred(q, tau)  # N x M_pred x 3 (v625: + v, v627: + sigma); h: the even trunk (or None)
        s0 = q["s0"][:, None]
        lsig = None
        e = phi = None
        if self.lsa_linit == "ridge" or self.lsa_sinit == "fit":  # v627 R1 / R2: even features x lead splines
            e, phi = self.lsa_even(q), lead_splines(tau, LSA_NB, tau_max=4096.0)
        if self.lsa_unc == "nll":  # v627 F3: the level uncertainty (data units, log)
            lsig = torch.log(q["sA"])[:, None] + D[..., self.lsa_sig_i].clamp(-10, 10)
            if self.lsa_sinit == "fit":  # v627 R2: around the closed-form log-variance
                lsig = (torch.log(q["s0"])[:, None] + 0.5 * (e @ self.lsa_sgC @ phi.T).clamp(-20, 20)
                        + D[..., self.lsa_sig_i].clamp(-10, 10))
        if self.lsa_lhead == "affine":  # v627 F1: odd by construction, sum_i a_i w_ij(even features)
            wgt = F.linear(h, self.qpred_aff, self.qpred_aff_b)  # N x M_pred x (M + 1)
            raw = (wgt * self.lsa_signed(q)[:, None]).sum(-1)
        else:
            raw = D[..., 0]
        if self.lsa_linit == "ridge":  # v627 R1: + the closed-form odd level term (zero = no correction)
            raw = raw + self.lsa_ridge_term(self.lsa_signed(q), e, phi, self.lsa_lvC)
        if self.lsa_unc_shrink:  # v627 F3: less of the learned change where the level is uncertain (sigma detached)
            r2 = torch.exp(2 * lsig.detach()) / s0.pow(2)
            raw = raw / (1.0 + self.rows(self.lsa_ueta.clamp(min=0), B)[:, None] * r2)
        dm = s0 * self.lsa_B * torch.tanh(raw / self.lsa_B)  # f_qpred's level change (tanh: odd, a soft bound)
        lead = torch.arange(1, H + 1, device=tau.device, dtype=tau.dtype)
        base = self.lsa_base(q, lead, B)  # N x H: the level from Q_in (v620: m_A)
        m_out = self.lsa_base(q, tau, B) + dm  # per future group (the statistics loss)
        ls_out = torch.log(q["sA"])[:, None] + D[..., 1].clamp(-10, 10)
        u_out = (q["u0"][:, None] + D[..., 2]).clamp(0, 2)
        v_out = None
        if self.lsa_nonstat:  # v625: v per future group, logit-space change from the last segment's v (start: v_0)
            v_out = torch.sigmoid(torch.logit(q["v0"].clamp(0.01, 0.99))[:, None] + D[..., 3].clamp(-20, 20))
        if self.lsa_uvx and self.lsa_uv in ("mix", "mixnet"):  # v732 b.6 / b.7: u_b, s_p from the regime mixture
            u_out, v_out = self.lsa_uv_mix(a, m_out.detach(), tau, B)
        return dict(n_g=n_g, idx=idx, tau=tau, dm=dm, base=base, m_out=m_out, ls_out=ls_out, u_out=u_out, v_out=v_out,
                    lsig=lsig)

    def lsa_predict_fixed(self, a, H, B):
        """v732 x.1 / x.2: no future statistics. global: level m0, scale s0 (ReVIN); data: the dataset's mean / std."""
        q = a["lsa"]
        dev, dt = q["s0"].device, q["s0"].dtype
        n_g, idx, tau = future_groups(H, self.S, self.lsa_M, dev, dt)
        N = len(q["s0"])
        if self.lsa_out in ("global", "cal", "cal2"):
            lvl, sc = q["m0"], q["s0"]
        elif self.lsa_out == "local":
            lvl, sc = q["mA"], q["sA"]
        else:
            lvl, sc = self.rows(self.chan_mean, B), self.rows(self.chan_std, B)
        z = torch.zeros(N, n_g, device=dev, dtype=dt)
        return dict(n_g=n_g, idx=idx, tau=tau, dm=z, base=lvl[:, None].expand(N, H), m_out=lvl[:, None] + z,
                    ls_out=torch.log(sc)[:, None] + z, u_out=z, v_out=None, lsig=None, fixed=not self.lsa_cal)

    def lsa_uv_mix(self, a, md, tau, B):
        """v732 b.6 / b.7: u_b (persistence) and s_p (the non-stationarity of the bin) from the soft assignment of the
        bin's level md to the input regimes (responsibilities ~ N(md; m_k, s_k) e^(-age_k / T)): u = sum r u_k, s_p = the
        between-regime share of the total variance (law of total variance). b.7 adds a tiny network on [s_p, novelty,
        assignment entropy, u, lead, distance to the mixture mean] with a zero start (= b.6)."""
        q = a["lsa"]
        mk, sk, valid = q["mk"], q["sk"], q["validk"]
        T = self.rows(torch.exp(self.lsa_mixT), B)[:, None]
        lg = -0.5 * ((md[:, :, None] - mk[:, None]) / sk[:, None]).pow(2) - torch.log(sk)[:, None] - (q["agek"] / T)[:, None]
        r = torch.softmax(lg.masked_fill(~valid[:, None], -1e9), -1)
        mbar = (r * mk[:, None]).sum(-1)
        within = (r * sk[:, None].pow(2)).sum(-1)
        between = (r * (mk[:, None] - mbar[..., None]).pow(2)).sum(-1)
        tot = (within + between).clamp(min=(0.1 * a["floor"][:, None]).pow(2))
        v = (between / tot).clamp(0, 1)
        u = (r * q["uk"][:, None]).sum(-1).clamp(0, 2)
        if self.lsa_uv == "mixnet":
            rd = r.detach()
            nov = (((md[:, :, None] - mk[:, None]) / sk[:, None]).pow(2)).masked_fill(~valid[:, None], 1e6).min(-1).values
            ent = -(rd * torch.log(rd.clamp(min=1e-9))).sum(-1) / math.log(max(self.lsa_M, 2))
            f = torch.stack([v.detach(), torch.log1p(nov.detach()).clamp(max=10), ent, u.detach(),
                             torch.log1p(tau / self.lsa_G)[None].expand_as(md),
                             ((md - mbar.detach()) / tot.detach().sqrt()).clamp(-10, 10)], -1)
            o = self.lsa_uvnet(f)
            u = (u + o[..., 0]).clamp(0, 2)
            v = torch.sigmoid(torch.logit(v.clamp(0.01, 0.99)) + o[..., 1].clamp(-20, 20))
        return u, v

    def lsa_uv_coarse(self, a, y0, md, idx, n_g, tau):
        """v732 b.8: u_b and s_p read from the stage-0 forecast y0 (detached) in the bin: [level offset, local std, jump to the
        previous bin, the trend share of y0 in the bin, lead, 0.5] -> (u change, s_p logit change), the zero start =
        (u_0, 0.2). Trained by the statistics loss: u against the future's persistence, s_p against the trend share of the
        coarsest label."""
        q = a["lsa"]
        sA, mA = q["sA"][:, None], q["mA"][:, None]
        sd = group_mean((y0 - md[:, idx]).pow(2), idx, n_g).clamp(min=0).sqrt()
        jump = md - torch.cat([mA, md[:, :-1]], 1)
        ts = trend_share(y0, idx[None].expand_as(y0), n_g, a["floor"])
        one = torch.ones_like(md)
        f = torch.stack([(md - mA) / sA, sd / sA, jump / sA, ts, torch.log1p(tau / self.lsa_G)[None] * one, 0.5 * one],
                        -1).clamp(-10, 10)
        o = self.lsa_uvnet(f)
        return (q["u0"][:, None] + o[..., 0]).clamp(0, 2), torch.sigmoid(o[..., 1] - 1.386)

    def lsa_calibrate2(self, a, full, fut, H, B):
        """v731 cal1 (rev 3): the local denormalisation, nested in the global one. The stages come ReVIN-denormalised, y = m0 + s0 z
        (z: the decoder's forecast in the global frame, level included). f_LSA (CalNet: a tiny transformer with self- and
        cross-attention over the M group tokens, or CalRNN) reads the groups (mean, log std, slope, position, length (+ c_in), the
        variable's spatial embedding) and predicts for each of the n_g equal future bins (= the input group length):
            dm_j, dl_j   the local mean m_j = m0 + dm_j and log std log s_j = log s0 + dl_j (lsa_cal_base local: around the last group)
            c1_j         P(a distribution shift between bin j - 1 and bin j)  (bin 0: the last input group)
            c2_j         P(a distribution shift inside bin j)
        and the statistics are put on the time axis by two rules of the shift probabilities:
            c1: the path between the bins. Smooth (the mean-preserving piecewise-linear W v) where no shift is expected, a step (v_j
                on the whole bin) where one is: path(v)_t = (1 - l_j) (W v)_t + l_j v_j, l_j = (c1_j + c1_{j+1}) / 2 -- both have
                the bin mean v_j, so every bin mean is kept exactly;
            c2: the trust in the bin's std: a bin with a shift inside has a std that is mostly drift, so its scale change is
                weighted (1 - c2_j) (the level change is the bin mean, always used).
        y' = y + path(dm) + (exp(path((1 - c2) dl)) - 1) (y - m0)   i.e.  y' = mu(t) + sigma(t) z.
        Ranges |dm| <= B_s s0, |dl| <= L (tanh); the output layer starts at zero (the start = ReVIN, base global).
        Finest stage (lsa_cal_fin up, kept as an ablation): the level part weighted 1 / (1 + gamma u_b^2), the within-bin deviation
        by 1 - kappa (1 - s_p)."""
        q = a["lsa"]
        n_g, idx, tau = fut["n_g"], fut["idx"], fut["tau"]
        W = self.lsa_path(idx, n_g, H, tau)
        reg = q["reg"]
        if self.lsa_cal_cin:
            reg = torch.cat([reg, q["cin"][..., None]], -1)
        raw = None
        if self.lsa_cal_raw:
            x = a["xn"].detach()
            n_p = x.shape[1] // 16
            pt = x[:, x.shape[1] - 16 * n_p:].reshape(len(x), n_p, 16).clamp(-10, 10)
            pos = ((torch.arange(n_p, device=x.device, dtype=x.dtype) + 0.5) / n_p)[None, :, None].expand(len(x), -1, -1)
            raw = torch.cat([pt, pos], -1)
        if not self.lsa_dec:
            vpos = self.net.emb.var_pos().detach()[None].expand(B, -1, -1).reshape(len(reg), -1)
            D = self.lsa_calnet(reg, q["valid"], raw, tau, vpos, q["pos"])
        s0, m0 = q["s0"][:, None], q["m0"][:, None]
        Bs, L = self.lsa_cal_B, self.lsa_cal_L
        loc = self.lsa_cal_base == "local"
        bm = (q["mA"][:, None] - m0) if loc else 0.0  # the base of the level change: m0 (ReVIN) | the last group's mean
        bl = torch.log(q["sA"][:, None] / s0) if loc else 0.0
        dm = bm + s0 * Bs * torch.tanh(D[..., 0] / Bs)
        dl = bl + L * torch.tanh(D[..., 1] / L)
        c1_raw, c2_raw = torch.sigmoid(D[..., 2]), torch.sigmoid(D[..., 3])
        if self.lsa_cal_c == "none":
            c1, c2 = torch.ones_like(c1_raw), torch.zeros_like(c2_raw)
        elif self.lsa_cal_c == "c1":  # rev 5 b5: the between-bin confidence only
            c1, c2 = c1_raw, torch.zeros_like(c2_raw)
        else:
            c1, c2 = c1_raw, c2_raw
        lam = 0.5 * (c1 + torch.cat([c1[:, 1:], c1[:, -1:]], 1))  # the step weight of every bin (constant on the bin: keeps its mean)
        lam_t = lam[:, idx]

        def path(v):
            return (1.0 - lam_t) * (v @ W.T) + lam_t * v[:, idx]

        shift, logsc = path(dm), path((1.0 - c2) * dl)
        up = self.lsa_cal_fin == "up"
        if up:
            ub = F.softplus(D[..., 4])
            sp = torch.sigmoid(D[..., 5])
            gam = self.rows(self.lsa_gam.clamp(min=0), B)[:, None]
            kap = self.rows(self.lsa_kap.clamp(0, 1), B)[:, None]
            wu = 1.0 / (1.0 + gam * (ub @ W.T).pow(2))
            ws = 1.0 - kap * (1.0 - (sp @ W.T).clamp(0, 1))
        out = []
        d0 = None
        if self.lsa_dec and self.lsa_cal_stage == "first" and len(full) > 1:  # b.1 b.3 b.4: only the coarsest stage is denormalised; the later
            d0 = shift + (torch.exp(logsc) - 1.0) * (full[0] - m0)  # stages carry its correction (their detail bands are not rescaled)
        for k, y in enumerate(full):
            if d0 is not None:
                out.append(y + d0)
                continue
            sh_k, lg_k = shift, logsc
            if self.lsa_dec and self.lsa_cal_stage == "each" and k > 0:  # b.2: stage k's own groups = stage 0's + a bounded refinement
                L_ = self.L - 1
                dmk = dm + s0 * Bs * torch.tanh(D[..., 4 + k - 1] / Bs)
                dlk = dl + L * torch.tanh(D[..., 4 + L_ + k - 1] / L)
                sh_k, lg_k = path(dmk), path((1.0 - c2) * dlk)
            fin = up and k == len(full) - 1
            yn = y + sh_k * (wu if fin else 1.0) + (torch.exp(lg_k) - 1.0) * (y - m0)
            if fin:
                ybn = group_mean(yn, idx, n_g) @ W.T
                yn = ybn + ws * (yn - ybn)
            out.append(yn)
        fut = dict(fut, m_out=m0 + dm, ls_out=torch.log(s0) + dl, c1_out=c1_raw, c2_out=c2_raw)
        if up:
            fut["ub_out"], fut["sp_out"] = ub, sp
        return out, fut

    def fgroups(self, H, device, dtype):
        """the future bins: ratio -> future_groups (ceil(M H / S) bins); input -> bins of the input group length Lg = S // M (H // Lg bins, the
        remainder joins the last bin)."""
        if self.lsa_bin != "input":
            return future_groups(H, self.S, self.lsa_M, device, dtype)
        Lg = max(1, self.S // self.lsa_M)
        n = max(1, H // Lg)
        idx = (torch.arange(H, device=device) // Lg).clamp(max=n - 1)
        tau = torch.arange(1, H + 1, device=device, dtype=dtype)
        c = torch.zeros(n, device=device, dtype=dtype).index_add(0, idx, tau)
        cnt = torch.zeros(n, device=device, dtype=dtype).index_add(0, idx, torch.ones_like(tau))
        return n, idx, c / cnt

    def lsa_dec_frame(self, a, zs, zl, H, B):
        """rev 8: the decoder-integrated LSA. The stages' heads give, per stage k, the NORMALISED OUTPUT z_k (the stage's own full forecast in the
        global frame y = m0 + s0 z, residual connection in the latent tokens) and the LOCAL STATISTICS of that forecast per future segment
        (level mu, log std lambda; net.stats). lsa_den:
          local   every stage: Denorm(shape_k, stats_k): shape_k = (z_k - bin mean) / bin std (unit std per bin), m_j = m0 + s0 mu_j,
                  log s_j = log s0 + lambda_j, y_k = path(m) + exp(path(log s_eff)) shape_k  (path: the mean-preserving, c1-weighted path)
          global  every stage y_k = m0 + s0 z_k (ReVIN); the statistics group is an auxiliary read-out (trained, not applied)
          first   y_0 = m0 + s0 z_0, y_k = y_0 + (z_k - z_0): the global denorm at the first stage only, the details in the normalised units.
        c1_j (shift between bin j - 1 and j) and c2_j (shift inside bin j) are properties of the forecast, not extra heads:
          c1_j = 1 - exp(-(dm^2 / (s_j s_{j-1}) + (dl / 0.5)^2) / 2), dm / dl the jump of the predicted level / log std,
          c2_j = R^2 of the linear drift of the normalised shape inside the bin (the share of its variance that is a level change).
        The bins are one dense averaging matrix P (n_g x H); the stages are processed in one batch."""
        q = a["lsa"]
        n_g, idx, tau = self.fgroups(H, q["s0"].device, q["s0"].dtype)
        m0, s0 = q["m0"][:, None], q["s0"][:, None]
        zz = [z if zl is None else z + zl for z in zs]
        fut = dict(n_g=n_g, idx=idx, tau=tau, lsa=True, dec=True)
        stats = self.net.stats
        K = len(zz)
        P = F.one_hot(idx, n_g).T.to(m0.dtype)
        P = P / P.sum(1, keepdim=True).clamp(min=1)
        seg = self.seg_out
        bins = []
        for v in stats:
            if v is None:
                bins.append(None)
                continue
            v = v[:, :math.ceil(H / seg)].repeat_interleave(seg, 1)[:, :H]  # per-segment statistics -> the time axis -> the bins
            bins.append(v.transpose(1, 2) @ P.T)  # N x 2 x n_g
        bins = [None if b is None else b.transpose(1, 2) for b in bins]
        rep = lambda t: t.repeat(K, *([1] * (t.dim() - 1)))  # noqa: E731
        if self.lsa_dec_mm:  # rev 10: stage 0 the local denorm (mean, std); stage k the increment z_k - z_(k-1) by its predicted (min, max)
            assert all(b is not None for b in bins), "lsa_dec_mm needs a statistics read-out at every stage (lsa_pred stage | shared)"
            W = self.lsa_path(idx, n_g, H, tau)
            y0, aux = self.lsa_denorm_bins(q["m0"], q["s0"], q["mA"], q["sA"], a["floor"], zz[0], bins[0], W, idx, P)
            full = [y0]
            if K > 1:
                r1 = lambda t: t.repeat(K - 1, *([1] * (t.dim() - 1)))  # noqa: E731
                inc = self.lsa_denorm_mm(r1(q["s0"]), r1(a["floor"]), torch.cat([zz[k] - zz[k - 1] for k in range(1, K)], 0),
                                         torch.cat(bins[1:], 0), idx, n_g).chunk(K - 1, 0)
                for i_ in inc:
                    full.append(full[-1] + i_)
            fut["lsz"] = [aux["lsz"]] + [None] * (K - 1)
        elif self.lsa_den == "global":
            full = [m0 + s0 * z for z in zz]
        elif self.lsa_den == "first":
            y0 = m0 + s0 * zz[0]
            full = [y0] + [y0 + (z - zz[0]) for z in zz[1:]]
        else:
            assert all(b is not None for b in bins), "lsa_den local needs a statistics read-out at every stage (lsa_pred stage | shared)"
            W = self.lsa_path(idx, n_g, H, tau)
            y_, aux = self.lsa_denorm_bins(rep(q["m0"]), rep(q["s0"]), rep(q["mA"]), rep(q["sA"]), rep(a["floor"]), torch.cat(zz, 0),
                                           torch.cat(bins, 0), W, idx, P)
            full = list(y_.chunk(K, 0))
            fut["lsz"] = list(aux["lsz"].chunk(K, 0))
        fut["bins"] = bins
        return full, fut

    def lsa_denorm_bins(self, m0, s0, mA, sA, floor, z, D, W, idx, P):
        """the local denorm of the (stacked) stage outputs z (R x H) with the predicted bin statistics D (R x n_g x (2 | 3)); see lsa_dec_frame.
        rev 10: D[..., 2] = u (lsa_dec_u): w = 1 / (1 + u^2) is the posterior weight of the predicted level / std against the global prior
        (N(0, 1) in s0 units): m_j = m0 + w s0 mu_j; the shift test c1 adds the level variances s0^2 (u_j^2 + u_(j-1)^2) to its scale.
        lsa_shape global: the shape is e = z - (bin mean) in the global frame (no per-bin re-standardisation), the predicted std a gain.
        lsa_cal_base local (c31): m_j = m_A + s0 mu_j, log s_j = log s_A + lambda_j (the last input group, no ReVIN denorm); global: m0, log s0."""
        m0, s0, mA, sA = m0[:, None], s0[:, None], mA[:, None], sA[:, None]
        loc = self.lsa_cal_base == "local"
        H = z.shape[1]
        gm = lambda v: v @ P.T  # noqa: E731  bin means
        ex = lambda v: v[:, idx]  # noqa: E731  bin values on the time axis
        Bs, L = self.lsa_cal_B, self.lsa_cal_L
        lb = torch.log(sA) if loc else torch.log(s0)  # the base log std of the bins
        e = z - ex(gm(z))
        sz = (gm(e * e) + (0.05 * floor[:, None] / s0).pow(2)).sqrt()  # the bin std of the stage output (s0 units)
        zh = e / ex(sz)
        glob = self.lsa_shape == "global"
        if D.shape[-1] == 3:
            u = 3.0 * torch.tanh(F.softplus(D[..., 2]) / 3.0)
            w = 1.0 / (1.0 + u * u)
            up = torch.cat([torch.zeros_like(u[:, :1]), u[:, :-1]], 1)
            uvar = (s0 * s0) * (u * u + up * up)
        else:
            u, w, uvar = None, 1.0, 0.0
        m_j = (mA if loc else m0) + s0 * w * Bs * torch.tanh(D[..., 0] / Bs)
        g_j = w * L * torch.tanh(D[..., 1] / L)  # log std change (bin shape) | log gain (global shape)
        lsz = torch.log(sz.clamp(min=0.25)).detach()  # (clamped: a flat stage output has no scale to take a gain of)
        l_j = lb + g_j + (lsz if glob else 0.0)  # the effective log std of the bin
        mp = torch.cat([mA, m_j[:, :-1]], 1)
        lp = torch.cat([torch.log(sA), l_j[:, :-1]], 1)
        c1 = 1.0 - torch.exp(-0.5 * (((m_j - mp).pow(2) / (torch.exp(l_j + lp) + uvar)) + ((l_j - lp) / 0.5).pow(2)))
        tt = torch.arange(H, device=z.device, dtype=z.dtype)[None]
        tt = tt - ex(gm(tt))
        c2 = gm(tt * zh).pow(2) / (gm(tt * tt) * gm(zh * zh) + 1e-6)
        if self.lsa_cal_c == "none":
            c1u, c2u = torch.ones_like(c1), torch.zeros_like(c2)
        elif self.lsa_cal_c == "c1":
            c1u, c2u = c1, torch.zeros_like(c2)
        else:
            c1u, c2u = c1, c2
        lam = ex(0.5 * (c1u + torch.cat([c1u[:, 1:], c1u[:, -1:]], 1)))
        path = lambda v: (1.0 - lam) * (v @ W.T) + lam * ex(v)  # noqa: E731
        if glob:
            y = path(m_j) + s0 * torch.exp(path((1.0 - c2u) * g_j)) * e
        else:
            y = path(m_j) + torch.exp(path(lb + (1.0 - c2u) * (l_j - lb))) * zh
        return y, dict(lsz=lsz, u=u)

    def lsa_denorm_mm(self, s0, floor, dz, D, idx, n_g):
        """rev 10 (lsa_dec_mm): the increment dz (R x H, s0 units) of a stage over the previous stage, per bin: the predicted (min, max) of the
        increment, mn = c - r, mx = c + r (c = B tanh(D0 / B), r = 0.5 exp(L tanh(D1 / L))); the increment is its bin range-normalised shape
        sh = (dz - mid) / (half + eps) in [-1, 1] mapped onto [mn, mx]: s0 (c + r sh)."""
        s0, floor = s0[:, None], floor[:, None]
        R, H = dz.shape
        Bs, L = self.lsa_cal_B, self.lsa_cal_L
        c = Bs * torch.tanh(D[..., 0] / Bs)
        r = 0.5 * torch.exp(L * torch.tanh(D[..., 1] / L))
        ix = idx[None].expand(R, H)
        lo = dz.new_full((R, n_g), 1e9).scatter_reduce(1, ix, dz, "amin", include_self=False)
        hi = dz.new_full((R, n_g), -1e9).scatter_reduce(1, ix, dz, "amax", include_self=False)
        sh = (dz - ((lo + hi) / 2)[:, idx]) / (((hi - lo) / 2)[:, idx] + 0.05 * floor / s0)
        return s0 * (c[:, idx] + r[:, idx] * sh)

    def lsa_calibrate_out(self, a, full, fut, H, B):
        """v731 calibration (lsa_out cal). full: the stage outputs, every stage ReVIN-denormalised (m0 + s0 z; the decoder owns
        the level). The local denorm = a zero-start correction of the predicted bin statistics: per future bin j the coarse
        forecast's mean ybar_j and std sd_j (stage 0, detached); f_LSA (regime tokens (+ the coarse forecast's bin features)
        -> level change dm_j, log-scale change dl_j, u_b, s_p) gives the bin's local statistics m_j = ybar_j + dm_j,
        std_j = sd_j e^(dl_j) (trained against the labels' bin means / stds). Every stage is mapped to them along the
        mean-preserving path W: y' = y + rho_m W dm + (e^(rho_s W dl) - 1)(y - W gm(y)), rho_m, rho_s in [0, 1] per
        variable from 0 (= ReVIN). The finest stage (the final forecast) only is gated, g(u_b, s_p) = 1 / (1 + gamma
        (u_b (1 - lambda s_p))^2): the calibration weight of the final prediction."""
        q = a["lsa"]
        n_g, idx, tau = fut["n_g"], fut["idx"], fut["tau"] if "tau" in fut else None
        tau = tau if tau is not None else future_groups(H, self.S, self.lsa_M, q["s0"].device, q["s0"].dtype)[2]
        W = self.lsa_path(idx, n_g, H, tau)
        y0 = full[0].detach()
        ybar = group_mean(y0, idx, n_g)
        sd0 = group_mean((y0 - ybar[:, idx]).pow(2), idx, n_g).clamp(min=0).sqrt()
        sd0 = torch.maximum(sd0, 0.05 * a["floor"][:, None])
        D, _ = self.lsa_qpred(q, tau)
        if self.lsa_cal_in == "y0":
            sA, mA, s0 = q["sA"][:, None], q["mA"][:, None], q["s0"][:, None]
            jump = ybar - torch.cat([mA, ybar[:, :-1]], 1)
            one = torch.ones_like(ybar)
            f = torch.stack([(ybar - mA) / sA, sd0 / sA, jump / sA, q["u0"][:, None] * one, torch.log(sA / s0) * one,
                             torch.log1p(tau / self.lsa_G)[None] * one], -1).clamp(-10, 10)
            D = D + self.lsa_calhead(f)
        s0 = q["s0"][:, None]
        dm = s0 * self.lsa_B * torch.tanh(D[..., 0] / (self.lsa_B))
        dl = D[..., 1].clamp(-3, 3)
        m_out = ybar + dm
        ls_out = torch.log(sd0) + dl
        u_out = (q["u0"][:, None] + D[..., 2]).clamp(0, 2)
        v_out = None
        if self.lsa_nonstat:
            v_out = torch.sigmoid(torch.logit(q["v0"].clamp(0.01, 0.99))[:, None] + D[..., 3].clamp(-20, 20))
        if self.lsa_uvx and self.lsa_uv in ("mix", "mixnet"):
            u_out, v_out = self.lsa_uv_mix(a, m_out.detach(), tau, B)
        elif self.lsa_uvx and self.lsa_uv == "coarse":
            u_out, v_out = self.lsa_uv_coarse(a, y0, m_out.detach(), idx, n_g, tau)
        rm = self.rows(self.lsa_rm.clamp(0, 1), B)[:, None]
        rs = self.rows(self.lsa_rs.clamp(0, 1), B)[:, None]
        shift = dm @ W.T
        logsc = dl @ W.T
        gate = self.lsa_gate(u_out, v_out, idx, B)
        out = []
        for k, y in enumerate(full):
            w = gate if k == len(full) - 1 else 1.0  # u_b, s_p: the finest stage only
            yb = group_mean(y, idx, n_g) @ W.T
            out.append(y + w * rm * shift + (torch.exp(w * rs * logsc) - 1.0) * (y - yb))
        fut = dict(fut, m_out=m_out, ls_out=ls_out, u_out=u_out)
        if v_out is not None:
            fut["v_out"] = v_out
        return out, fut

    def lsa_predict_coarse(self, a, z0, H, B):
        """v731 (lsa_stats coarse = lsa4 | mixture = lsa5): the future-group statistics from the stage-0 forecast in the
        plain frame y0 = base + s_A z0 (base: the closed-form decay level; z0 the decoder's coarsest stage), instead of
        f_qpred on Q_in. Level: the group means of y0 (a bounded change dm of the closed-form level; the extracted level
        m_raw is trained by the final loss and by the statistics loss against the coarsest label's group means,
        lsa_stat_target x0). The other statistics are read from y0 without gradient into it (they set the denorm scale and
        the gate of the later stages):
        coarse: a small head on [(m_j - m_A) / s_A, local std of y0 in the group, the jump to the previous group, u_0,
        log(s_A / s_0), log1p(tau_j / G)] -> (log-scale, u, log sigma, v logit), zero output = (s_A, u_0, s_A, v 0.2).
        mixture: the group's level is assigned softly to the input regimes (responsibilities r_jk ~ N(m_j; m_k, s_k) x
        recency prior e^(-age_k / T)); then law of total variance: s_j^2 = sum r s_k^2 + sum r (m_k - mbar_j)^2, the
        non-stationarity v_j = the between-regime share, u_j = sum r u_k, sigma_j^2 = between + (m_j - mbar_j)^2.
        Parts: lsa_cs_shrink (the level change x 1 / (1 + eta (sigma / s_0)^2), eta >= 0 per variable from 1: the learned level
        goes back to the closed-form one where sigma is large; the statistics loss still trains the unshrunk level);
        lsa_trend damped (lsa6: + kappa b_0 T (1 - e^(-tau / T)) in the base, b_0 the slope of the coarsest view, kappa from 0);
        lsa_consist (lsa7: a tiny network on [v, novelty = min_k Mahalanobis of the level to the regimes, assignment entropy,
        u, lead, normalised distance to the mixture mean] -> (log-scale change, level shrink rho = min(1, 2 sigmoid(-o)),
        log sigma change), zero start = identity); lsa_band_den (lsa8: the stage-s detail scale per bin = sqrt(sum_k r_jk
        sb_ks^2), sb_ks the std of band s in input regime k, times a gain per variable and stage, replaces S_f r_s)."""
        q = a["lsa"]
        dev, dt = q["s0"].device, q["s0"].dtype
        n_g, idx, tau = future_groups(H, self.S, self.lsa_M, dev, dt)
        s0, sA, mA = q["s0"][:, None], q["sA"][:, None], q["mA"][:, None]
        lead = torch.arange(1, H + 1, device=dev, dtype=dt)
        base = self.lsa_base(q, lead, B)
        if self.lsa_trend == "damped":  # lsa6
            kap = self.rows(self.lsa_kb, B)[:, None]
            Tb = self.rows(torch.exp(self.lsa_logTb).clamp(min=8.0), B)[:, None]
            raw = kap * q["b0"][:, None] * Tb * (1 - torch.exp(-lead[None] / Tb))
            base = base + s0 * self.lsa_B * torch.tanh(raw / (s0 * self.lsa_B))
        bg = group_mean(base, idx, n_g)
        y0 = base + sA * z0
        mc = group_mean(y0, idx, n_g)
        dm_raw = s0 * self.lsa_B * torch.tanh((mc - bg) / (s0 * self.lsa_B))
        md, yd = (bg + dm_raw).detach(), y0.detach()
        bscale = None
        o = None
        if self.lsa_stats == "coarse":
            sd = group_mean((yd - md[:, idx]).pow(2), idx, n_g).clamp(min=0).sqrt()
            jump = md - torch.cat([mA, md[:, :-1]], 1)
            one = torch.ones_like(md)
            f = torch.stack([(md - mA) / sA, sd / sA, jump / sA, q["u0"][:, None] * one,
                             torch.log(sA / s0) * one, torch.log1p(tau / self.lsa_G)[None] * one], -1).clamp(-10, 10)
            D = self.qpred(f)
            ls_out = torch.log(sA) + D[..., 0].clamp(-10, 10)
            u_out = (q["u0"][:, None] + D[..., 1]).clamp(0, 2)
            lsig = torch.log(sA) + D[..., 2].clamp(-10, 10)
            v_out = torch.sigmoid(D[..., 3] - 1.386)
        else:
            M = self.lsa_M
            tk, valid = q["tokens"][:, :M], q["valid"][:, :M]
            mk = q["m0"][:, None] + tk[..., 0] * s0
            sk = s0 * torch.exp(tk[..., 1])
            uk, age = tk[..., 2], self.lsa_G * torch.expm1(tk[..., 4])
            T = self.rows(torch.exp(self.lsa_mixT), B)[:, None]
            lg = -0.5 * ((md[:, :, None] - mk[:, None]) / sk[:, None]).pow(2) - torch.log(sk)[:, None] - (age / T)[:, None]
            r = torch.softmax(lg.masked_fill(~valid[:, None], -1e9), -1)  # N x n_g x M
            mbar = (r * mk[:, None]).sum(-1)
            within = (r * sk[:, None].pow(2)).sum(-1)
            between = (r * (mk[:, None] - mbar[..., None]).pow(2)).sum(-1)
            tot = (within + between).clamp(min=(0.1 * a["floor"][:, None]).pow(2))
            ls_out = 0.5 * torch.log(tot)
            v_out = (between / tot).clamp(0, 1)
            u_out = (r * uk[:, None]).sum(-1).clamp(0, 2)
            lsig = 0.5 * torch.log(between + (md - mbar).pow(2) + (0.05 * s0).pow(2)) \
                + self.rows(self.lsa_sigm, B)[:, None]
            if self.lsa_cons:  # lsa7
                rd = r.detach()
                nov = (((md[:, :, None] - mk[:, None]) / sk[:, None]).pow(2)).masked_fill(~valid[:, None], 1e6).min(-1).values
                ent = -(rd * torch.log(rd.clamp(min=1e-9))).sum(-1) / math.log(max(M, 2))
                f = torch.stack([v_out.detach(), torch.log1p(nov.detach()).clamp(max=10), ent, u_out.detach(),
                                 torch.log1p(tau / self.lsa_G)[None].expand_as(md),
                                 ((md - mbar.detach()) / tot.detach().sqrt()).clamp(-10, 10)], -1)
                o = self.cons(f)
                ls_out = ls_out + o[..., 0].clamp(-3, 3)
                lsig = lsig + o[..., 2].clamp(-3, 3)
            if self.lsa_bandden:  # lsa8: N x n_g x (L - 1) band variances of the mixture -> the scale paths (N x H)
                bs2 = (r[..., None] * q["bsd"][:, None].pow(2)).sum(2)
                W = self.lsa_path(idx, n_g, H, tau)
                bscale = [torch.exp(0.5 * torch.log(bs2[..., k].clamp(min=1e-12)) @ W.T)
                          * self.rows(self.lsa_bgain[:, k], B)[:, None] for k in range(self.L - 1)]
        rho = 1.0
        if self.lsa_cshr:  # the learned level goes back to the closed-form one where sigma is large
            r2 = torch.exp(2 * lsig.detach()) / s0.pow(2)
            rho = 1.0 / (1.0 + self.rows(self.lsa_ceta.clamp(min=0), B)[:, None] * r2)
        if o is not None:
            rho = rho * torch.clamp(2 * torch.sigmoid(-o[..., 1]), max=1.0)
        dm = dm_raw * rho
        return dict(n_g=n_g, idx=idx, tau=tau, dm=dm, base=base, m_out=bg + dm, m_raw=bg + dm_raw, ls_out=ls_out,
                    u_out=u_out, v_out=v_out, lsig=lsig, bscale=bscale)

    @staticmethod
    def lsa_ridge_term(a, e, phi, Cm):
        """v627 R1: sum_{i,k,b} a_i e_k phi_b(tau_j) C_ikb -> N x M_pred (a: N x (M + 1), e: N x LSA_NE, phi: M_pred x LSA_NB)."""
        return torch.einsum("ni,nk,jb,ikb->nj", a, e, phi, Cm)

    def lsa_even(self, q):
        """v627 R1 / R2: the even, scale-free features of the last regime (N x LSA_NE): 1, u_0, log(s_A / s0), w_0,
        log(n_0 / l_min), |x_S - m0| / s0 (a reflection of the window, a shift or a scaling leaves them unchanged)."""
        s0 = q["s0"]
        return torch.stack([torch.ones_like(s0), q["u0"], torch.log(q["sA"] / s0), q["tokens"][:, 0, 3],
                            torch.log(q["n0"].clamp(min=1) / self.lsa_G),
                            ((q["xS"] - q["m0"]) / s0).abs().clamp(max=10)], 1)

    def lsa_signed(self, q):
        """v627 F1: the signed, scale-free deviations (N x (M + 1)): (m_k - m0) / s0 per segment (empty: 0) and
        (x_S - m0) / s0. A reflection of the window about m0 flips their sign; shift and scale leave them unchanged."""
        return torch.cat([q["tokens"][:, :self.lsa_M, 0], ((q["xS"] - q["m0"]) / q["s0"]).clamp(-10, 10)[:, None]], 1)

    def lsa_gate_e(self, p):
        """the measure of the detail gate per future group: u_out (D7, None) | sigma / S (v627 F3, detached)."""
        if self.lsa_gate_src == "sigma":
            return torch.exp(p["lsig"] - p["ls_out"]).detach()
        return None

    def lsa_frame_feats(self, a, p, H, B):
        """v625 sync (lsa_frame_query): the LSA future frame in the coordinates of the decoder's input (the last
        regime's frame m_A, s_A), per future token (the mean over its out_segment steps): (level path - m_A) / s_A,
        log(S_f / s_A), u_out -> B x C x J x N_FQ, detached (the decoder reads the frame, it does not train it)."""
        q, idx = a["lsa"], p["idx"]
        if self.lsa_denorm == "first":  # the level path of the denorm (Eq. 25: base + W dm)
            Lp = p["base"] + p["dm"] @ self.lsa_path(idx, p["n_g"], H, p["tau"]).T
        else:
            Lp = p["base"] + p["dm"][:, idx]
        sA = q["sA"][:, None]
        third = (p["lsig"] - p["ls_out"]) if self.lsa_fq3 == "sigma" else p["u_out"]  # v627 F3: log(sigma / S)
        f = [(Lp - q["mA"][:, None]) / sA, p["ls_out"][:, idx] - torch.log(sA), third[:, idx]]
        f = torch.stack([seg_mean(v, self.seg_out) for v in f], -1).clamp(-10, 10).detach()  # N x J x N_FQ
        return f.reshape(B, self.C, -1, N_FQ)

    def lsa_frame(self, a, zs, zl, H, B, pre=None):
        """LSA steps 4-5: f_qpred (Q_in only) -> the level, scale and u of the M_pred future groups; the denorm (D7:
        the predicted frame and the gate at the last stage; the earlier stages in the held regime frame, or with
        lsa_denorm all in the predicted frame without the gate)."""
        q = a["lsa"]
        p = pre if pre is not None else self.lsa_predict(a, H, B)
        n_g, idx, tau, dm, base, m_out, ls_out, u_out, v_out = (
            p[k] for k in ("n_g", "idx", "tau", "dm", "base", "m_out", "ls_out", "u_out", "v_out"))
        zz = [z if zl is None else z + zl for z in zs]
        ge = self.lsa_gate_e(p)
        if self.lsa_sync:
            full, fut = self.lsa_sync_frame(q, zz, base, dm, ls_out, u_out, n_g, idx, tau, H, B, v_out, ge)
        elif self.lsa_denorm == "first":
            bs = p.get("bscale")
            r = self.band_ratios(a["u"].detach(), q["s0"], a["floor"]) if (self.lsa_band_norm and bs is None) else None
            full, fut = self.lsa_first_frame(zz, base, dm, ls_out, u_out, n_g, idx, tau, H, B, r, v_out, ge, bs)
            if bs is not None:  # v731 lsa8: the stage loss standardises by the mean band scale
                fut["band_ratio"] = torch.stack([b.mean(1) for b in bs], 1).detach() / q["s0"][:, None]
            if p.get("m_raw") is not None:  # v731: the statistics loss trains the unshrunk extracted level
                fut["m_out"] = p["m_raw"]
        else:
            full, fut = self.lsa_last_frame(q, zz, base, dm, m_out, ls_out, u_out, n_g, idx, B, v_out, ge)
        if self.lsa_cal and not (self.lsa_cal2 and self.lsa_cal_stage == "none"):  # v731: the local denorm as a calibration of the ReVIN stages
            fut["tau"] = tau
            full, fut = (self.lsa_calibrate2 if self.lsa_cal2 else self.lsa_calibrate_out)(a, full, fut, H, B)
            v_out = fut.get("v_out")
        if v_out is not None:
            fut["v_out"] = v_out
        if p.get("fixed"):
            fut["fixed"] = True
        if p.get("lsig") is not None:
            fut["lsig"] = p["lsig"]
        return full, fut

    def lsa_gate(self, u_out, v_out, idx, B, ge=None):
        """D7 the uncertainty gate per lead (N x H): g = 1 / (1 + gamma u^2); v625 (v_out given) g = 1 / (1 + gamma (u (1 -
        lambda v))^2): lambda > 0 keeps the drift share v of a noise-like group, lambda < 0 shrinks it more (an
        unpredictable drift at long leads); lsa_v_gate learned: lambda per variable in [-1, 1] from 0 (= v624's gate),
        fixed: lambda = 1 (the first v625), off: v not in the gate. v627 F3 (ge given): e = sigma / S instead of u."""
        if not self.lsa_gate_on:  # v732 x.1-x.4: no gate, every stage's detail at the full scale
            return 1.0
        e = u_out if ge is None else ge
        if ge is None and v_out is not None and self.lsa_v_gate != "off":
            lam = self.rows(self.lsa_vlam.clamp(-1, 1), B)[:, None] if self.lsa_v_gate == "learned" else 1.0
            e = u_out * (1 - lam * v_out)
        return 1.0 / (1.0 + self.rows(self.lsa_gamma.clamp(min=0), B)[:, None] * e[:, idx].pow(2))

    def lsa_last_frame(self, q, zz, base, dm, m_out, ls_out, u_out, n_g, idx, B, v_out=None, ge=None):
        """v620 (lsa_denorm last | all): the predicted frame and the gate at the last stage; the earlier stages in the
        held regime frame (last) or in the predicted frame without the gate (all)."""
        Mf, Sf = base + dm[:, idx], torch.exp(ls_out)[:, idx]
        gate = self.lsa_gate(u_out, v_out, idx, B, ge)
        full = []
        for i, z in enumerate(zz):
            if i == len(zz) - 1:
                full.append(Mf + Sf * gate * z)
            elif self.lsa_denorm == "all":
                full.append(Mf + Sf * z)
            else:  # D7: the closed-form level and scale (= the predicted frame at the zero start)
                full.append(base + q["sA"][:, None] * z)
        fut = dict(lsa=True, m_out=m_out, ls_out=ls_out, u_out=u_out, idx=idx, n_g=n_g, Mf=Mf, Sf=Sf)
        return full, fut

    def lsa_qpred(self, q, tau):
        """f_qpred -> (D: N x M_pred x 3 (level change, log-scale change, u change; v625: + the v logit change; v627: + log
        sigma), h: the even trunk for the affine level head or None). v623 lsa_parity: one pass on the
        tokens and their mirror Q~ (the window reflected: the location feature (m_k - m0) / s0 negated, the others --
        scale, u, w, age, length -- unchanged); the level the odd part (D - D~) / 2 (a mirrored window gets the mirrored
        level change; no input-free drift), the scale and u (and v625's v) the even part (D + D~) / 2."""
        tok, valid = q["tokens"], q["valid"]
        D = h = None
        if self.lsa_lhead == "mirror" or self.lsa_shead == "mirror":
            if not self.lsa_parity:
                D = self.qpred(tok, valid, tau)
            else:
                N = tok.shape[0]
                sign = torch.ones(tok.shape[-1], device=tok.device, dtype=tok.dtype)
                sign[0] = -1.0
                D2 = self.qpred(torch.cat([tok, tok * sign]), torch.cat([valid, valid]), tau)
                D, Dm = D2[:N], D2[N:]
                D = torch.cat([(D[..., :1] - Dm[..., :1]) / 2, (D[..., 1:] + Dm[..., 1:]) / 2], -1)
        if self.lsa_lhead == "affine" or self.lsa_shead == "even":  # v627 F1 / F2: one pass on the even tokens
            te = torch.cat([tok[..., :1].abs(), tok[..., 1:]], -1)  # |location|: unchanged by the reflection
            De, h = self.qpred(te, valid, tau, return_h=True)
            if D is None:
                D = De
            elif self.lsa_shead == "even":  # the level channel from the mirrored pass, the rest from the even one
                D = torch.cat([D[..., :1], De[..., 1:]], -1)
        return D, h

    def lsa_periodic(self, H, tau):
        """v627 F5: (Phi, Q) of periodic_basis for the detected periods (cached per horizon / periods / device /
        dtype; None: no harmonic to pass, then the path centring)."""
        per = tuple(int(v) for v in self.periods.tolist()) if self.tmpl_on else ()
        key = (H, per, str(tau.device), tau.dtype)
        if key not in self._lsa_P:
            self._lsa_P[key] = periodic_basis(H, per, self.lsa_G, self.net.K_h, tau.device, tau.dtype)
        return self._lsa_P[key]

    def lsa_path(self, idx, n_g, H, tau):
        """the mean-preserving path W (H x n_g, cached per horizon / device / dtype)."""
        key = (H, str(tau.device), tau.dtype)
        if key not in self._lsa_W:
            self._lsa_W[key] = mean_preserving_path(idx, n_g, H, tau.device, tau.dtype)
        return self._lsa_W[key]

    def band_ratios(self, u, s0, floor):
        """v623 (4): r_s = std(X_s - X_{s-1}) / s0 over the input window, s = 1..L-1 (N x (L - 1)); X_s the MSPR views
        of the (deseasonalised) input; the band std floored at 0.1 x the scale floor."""
        V = self.mspr.views(u)
        sd = torch.stack([(V[k] - V[k - 1]).std(1, unbiased=False) for k in range(1, self.L)], 1)
        return torch.maximum(sd, 0.1 * floor[:, None]) / s0[:, None]

    def lsa_first_frame(self, zz, base, dm, ls_out, u_out, n_g, idx, tau, H, B, r=None, v_out=None, ge=None, bs=None):
        """v623 (lsa_denorm first): one denormalisation, at the first MSPR stage. The level path L = base + W dm (the
        closed-form level plus f_qpred's change on the mean-preserving path: its future-group means are m = gm(base) +
        dm); the scale path S_f = exp(W log s_out); stage 0: y_0 = L + d_0 - W gm(d_0), d_0 = S_f z_0; stage s > 0: the
        gated detail around stage 0, d_s = S_f (z_0 + g (z_s - z_0)), g = 1 / (1 + gamma u_out^2). Centred (owner lsa),
        every stage's future-group means are exactly m: the level has one owner (owner shared: no centring).
        r (lsa_band_norm): the update of stage s scaled by its band ratio, d_s = d_{s-1} + g S_f r_s (z_s - z_{s-1})
        (r = None: r_s = 1, the same d_s as above). v625: the gate with v (lsa_gate)."""
        W = self.lsa_path(idx, n_g, H, tau)
        Lv = base + dm @ W.T
        m = group_mean(base, idx, n_g) + dm
        Sf = torch.exp(ls_out @ W.T)
        gate = self.lsa_gate(u_out, v_out, idx, B, ge)
        Pb = self.lsa_periodic(H, tau) if self.lsa_centre == "periodic" else None
        z0 = zz[0] if self.lsa_z0b <= 0 else self.lsa_z0b * torch.tanh(zz[0] / self.lsa_z0b)  # the coarsest forecast in a standard range
        full, d = [], Sf * z0
        for k, z in enumerate(zz):
            if k > 0:
                d = d + gate * (Sf if bs is None else bs[k - 1]) * (z - zz[k - 1]) * (1.0 if r is None else r[:, k - 1, None])
            if self.lsa_owner != "lsa":
                dc = d
            elif Pb is not None:  # v627 F5: only the aperiodic part of the group means is removed
                dc = d - group_mean(d - (d @ Pb[1]) @ Pb[0].T, idx, n_g) @ W.T
            else:
                dc = d - group_mean(d, idx, n_g) @ W.T
            full.append(Lv + dc)
        fut = dict(lsa=True, first=True, m_out=m, ls_out=ls_out, u_out=u_out, idx=idx, n_g=n_g, Mf=Lv, Sf=Sf)
        if r is not None:
            fut["band_ratio"] = r
        return full, fut

    def lsa_sync_frame(self, q, zz, base, dm, ls_out, u_out, n_g, idx, tau, H, B, v_out=None, ge=None):
        """v622 LSA-out. Every stage s: d_s = S(tau) g(tau) z_s (the decoder's detail in data units), its group means
        dbar_s; the group levels m_j = base_j + rho_q f_qpred's correction + rho_z dbar_s,j; the output
        y_s = W m + d_s - W dbar_s (W: the mean-preserving path), so the group means of y_s are exactly m_j (Q_out and
        the output are one) and the path is continuous. rho = the least-squares gains of the two corrections from their
        running moments on the training batches (prequential: updated in loss after this forward), per variable and
        horizon-free lead bin: an uninformative correction (a random walk) gets rho -> 0, an informative one rho -> 1."""
        key = (H, str(tau.device), tau.dtype)
        if key not in self._lsa_W:
            self._lsa_W[key] = mean_preserving_path(idx, n_g, H, tau.device, tau.dtype)
        W = self._lsa_W[key]  # H x n_g
        base_g = group_mean(base, idx, n_g)  # the closed-form level per group
        Sf = torch.exp(ls_out @ W.T)  # the scale path (mean-preserving in log)
        gate = self.lsa_gate(u_out, v_out, idx, B, ge)
        bins = lead_bin(tau, self.lsa_nb)
        rho = calib_gains(self.lsa_mom)[self.perm].repeat(B, 1, 1)[:, bins]  # N x n_g x 2
        lvl = base_g + rho[..., 0] * dm
        full, dbar = [], None
        for z in zz:
            d = Sf * gate * z
            dbar = group_mean(d, idx, n_g)
            full.append((lvl + rho[..., 1] * dbar - dbar) @ W.T + d)
        m_out = base_g + dm  # f_qpred's raw estimate: trained by the statistics loss
        fut = dict(lsa=True, sync=True, m_out=m_out, ls_out=ls_out, u_out=u_out, idx=idx, n_g=n_g, bins=bins,
                   base_g=base_g, dm=dm, dbar=dbar, m_real=lvl + rho[..., 1] * dbar, Sf=Sf,
                   Mf=(lvl + rho[..., 1] * dbar) @ W.T)
        return full, fut

    @torch.no_grad()
    def lsa_calibrate(self, fut, r_level, s0):
        """v622: the EMA of the moments of the two corrections against the closed-form level's residual, per variable
        and lead bin (training batches only, after their forward: prequential)."""
        C, nb = self.C, self.lsa_nb
        aq, az, r = fut["dm"] / s0[:, None], fut["dbar"] / s0[:, None], r_level / s0[:, None]
        prod = torch.stack([aq * aq, aq * az, az * az, aq * r, az * r], -1)  # N x n_g x 5
        N, n = aq.shape
        ch = self.perm.repeat(N // C)  # row -> channel
        cell = (ch[:, None] * nb + fut["bins"][None]).reshape(-1)
        acc = prod.new_zeros(C * nb, 5).index_add(0, cell, prod.reshape(-1, 5))
        cnt = prod.new_zeros(C * nb).index_add(0, cell, torch.ones_like(cell, dtype=prod.dtype))
        seen = cnt > 0
        mom = self.lsa_mom.view(C * nb, 5)
        mom[seen] = self.lsa_beta * mom[seen] + (1 - self.lsa_beta) * acc[seen] / cnt[seen, None]

    def lsa_kappa(self, u0, n0, c):
        """v621: the weight of the last value, kappa = 1 / (1 + c u_0 n_0): the deviation x_S - m_A is persistent
        (u_0 -> 0: kappa -> 1, the last value) or noise averaged over the n_0 steps of the regime (kappa -> 0)."""
        return 1.0 / (1.0 + c * u0 * n0)

    def lsa_base(self, q, tau, B):
        """the level at the leads tau (N x len(tau)). hold (v620): m_A. decay (v621): the minimum-MSE level of the
        two-level model -- within the regime the end value e = m_A + kappa (x_S - m_A) (u: the group's noise), across
        regimes the reversion to the window mean, m0 + e^(-lambda tau) (e - m0) (lambda: the persistence of the regimes,
        per variable). Limits: random walk (kappa 1, lambda 0) = the last value; noise (w = 0, kappa ~ 0) = RevIN."""
        if self.lsa_level == "hold":
            return q["mA"][:, None].expand(-1, len(tau))
        kap = self.lsa_kappa(q["u0"], q["n0"], self.rows(torch.exp(self.lsa_logc), B))
        e = q["mA"] + kap * (q["xS"] - q["mA"])
        lam = self.rows(torch.exp(-self.lsa_logT), B)
        return q["m0"][:, None] + torch.exp(-lam[:, None] * tau[None]) * (e - q["m0"])[:, None]

    def forward_plug(self, input, others):
        """n-ablation: x -> the plug-in frame -> the TSv7 forecast (norm none) -> every stage denormalised by the plug-in;
        loss = final error + stage_w x the MSPR stage errors (data units, as c1) + plug_aux_w x the plug-in's own loss."""
        x = others.setdefault("data_fc", input)
        y = others.get("label_fc")
        B, S, C = x.shape
        H = y.shape[1] if y is not None else (others.get("horizon") or self.configs.pred_len)
        xn, st = self.plug.normalize(x, H)
        core = {"data_fc": xn, "horizon": H, "_plug_core": True}
        if others.get("t0") is not None:
            core["t0"] = others["t0"]
        self.forward(xn, core)
        yn = core["pred_fc_stages"]
        preds = [self.plug.denormalize(p, st) for p in yn]
        others["pred_fc"], others["pred_fc_stages"] = preds[-1], preds
        if y is not None:
            rows = lambda v: v.permute(0, 2, 1).reshape(B * C, -1)  # noqa: E731
            yr, u = rows(y), rows(x)
            lf = self.err(rows(preds[-1]) - yr).mean()
            parts = {"final_mae": float((preds[-1] - y).abs().mean())}
            total = lf
            if self.stage_w > 0 and self.L > 1:
                V = self.mspr.views(torch.cat([u, yr], 1))
                ls = sum(self.err(rows(preds[k]) - V[k][:, S:]).mean() for k in range(self.L - 1)) / (self.L - 1)
                total = total + self.stage_w * ls
                parts["stage_mae"] = float(ls)
            la = self.plug.aux_loss(y, yn[-1], st)
            total = total + self.plug_w * la
            parts[f"{self.plug_name}_aux"] = float(la)
            others["model_loss"], others["model_loss_parts"] = total, parts
        return others["pred_fc"], others

    def forward(self, input, others=None):
        if others is None:
            others = {}
        if self.plug is not None and not others.get("_plug_core"):
            return self.forward_plug(input, others)
        x = others.setdefault("data_fc", input)
        B, S, C = x.shape
        y = others.get("label_fc")
        H = y.shape[1] if y is not None else (others.get("horizon") or self.configs.pred_len)
        N = B * C
        u = x[:, :, self.perm].permute(0, 2, 1).reshape(N, S)
        tin = tout = None
        if self.template_active():
            t0 = others.get("t0")
            assert t0 is not None, "TSv6 ext with a template needs t0 (the window start row) in the batch"
            tin, tout, _ = self.seasonal(u, t0.to(x.device), H, B)
        a = self.analyse_input(u, B, tin)
        ph_in = ph_out = None
        if (self.net.phase is not None and others.get("t0") is not None
                and int(self.net.basis_periods.max()) > 0):  # M1: the phase of the patch / segment centres (rows)
            t_in, t_out = self.net.times(x.device, x.dtype, math.ceil(H / self.seg_out))
            base = others["t0"].to(x.device).to(x.dtype)[:, None] + (S - 1)
            ph_in, ph_out = self.phase_feats(base + t_in[None]), self.phase_feats(base + t_out[None])
        pre = ff = None
        if self.lsa and not self.lsa_cs and not self.lsa_dec:  # v625 sync: f_qpred first (it reads Q_in only); its frame can join the decoder queries
            pre = self.lsa_predict(a, H, B)
            ff = self.lsa_frame_feats(a, pre, H, B) if self.lsa_fq else None
        gl_ = self.lsa_skip_global and "xg" in a  # rev 3: skip / copy paths in the global frame of the stages
        zs, own, zl, Dn = self.net(a["xp"], a.get("tok_feats"), a.get("stage_feats"), B, H, a.get("row_stats"), ph_in,
                                   ph_out, self.skip_input(a["xg"] if gl_ else a["xn"]), a.get("seg_feats"), ff,
                                   a["xpg"] if gl_ else None)
        stages = list(range(self.L)) if self.mspr_on else [self.L - 1]
        fut = None
        if self.lsa:
            if self.lsa_dec:  # rev 8: the statistics come from the stage heads (no closed-form mixture, no MSPR on the input)
                full, fut = self.lsa_dec_frame(a, zs, zl, H, B)
            else:
                if self.lsa_cs:  # v731: the future statistics from the stage-0 forecast in the plain frame
                    pre = self.lsa_predict_coarse(a, zs[0] if zl is None else zs[0] + zl, H, B)
                if self.lsa_uvx and self.lsa_uv == "coarse" and not self.lsa_cal:  # v732 b.8
                    y0c = (pre["base"] + a["lsa"]["sA"][:, None] * (zs[0] if zl is None else zs[0] + zl)).detach()
                    u_c, v_c = self.lsa_uv_coarse(a, y0c, pre["m_out"].detach(), pre["idx"], pre["n_g"], pre["tau"])
                    pre = dict(pre, u_out=u_c, v_out=v_c)
                full, fut = self.lsa_frame(a, zs, zl, H, B, pre)
            if tout is not None:  # v623: the periodic (zero-mean) template at the leads
                full = [f + tout for f in full]
                fut["tout"] = tout
        elif self.normed:
            st, ref, sig = a["st"], a["ref"], a["st"]["sigma"]
            n_seg, tau_k = self.out_segments(H, x.device, x.dtype)
            D = Dn if Dn is not None else self.pred(torch.cat([a["feats"], own.reshape(N, -1)], 1), tau_k)  # N x n_seg x n_out
            D0 = D[..., 0]
            if self.lin_split and zl is not None:  # F-C: the linear path's segment means are a level change
                zm = seg_mean(zl, self.seg_out)
                zl = zl - zm.repeat_interleave(self.seg_out, 1)[:, :H]
                D0 = D0 + zm
            mu_hat = ref[:, None] + sig[:, None] * self.level_change(D0, tau_k)
            ls_hat = torch.log(sig)[:, None] + D[..., 1].clamp(-10, 10)
            m_f, s_f = frame(ref, sig, mu_hat, torch.exp(ls_hat), a["a_m"], a["a_s"])
            if self.level_direct:
                m_f = mu_hat  # N1: the predicted level reaches the forecast whatever alpha_m
            Mf, Sf = self.expand(m_f, s_f, n_seg * self.seg_out)
            Mf, Sf = Mf[:, :H], Sf[:, :H]
            if self.krig:  # K1: the held level -> the kriging anchor curve; K2: the lead scale
                A, rho = self.krig_frame(a["u"], sig, H, B)
                Mf = Mf + A - ref[:, None]
                mu_hat = mu_hat + seg_mean(A, self.seg_out) - ref[:, None]
                if rho is not None:
                    Sf = Sf * rho
            if self.mix_on:
                Mf = Mf + self.level_mix(ref, st["mu"], H, B)
            base = Mf if tout is None else Mf + tout
            gl = self.lead_shrink(H, B, x.device, x.dtype)
            if gl is not None:  # F-B: centred again after the shrink (g varies inside a segment)
                zs = [seg_centre(gl * z, self.seg_out) if self.net.zero_mean else gl * z for z in zs]
            full = [base + Sf * (z if zl is None else z + zl) for z in zs]
            fut = dict(mu_hat=mu_hat, ls_hat=ls_hat, D=D, Mf=Mf, n_seg=n_seg, Sf=Sf)
            if tout is not None:
                fut["tout"] = tout
        else:
            full = zs if zl is None else [z + zl for z in zs]
            if a.get("anc") is not None:  # A-0: back from the coordinate of the last value
                full = [f + a["anc"][:, None] for f in full]
        preds = [self.stage_out(u, f, s) for f, s in zip(full, stages)] if (self.mspr_on and not self.lsa_dec) else full  # rev 8: the stage forecasts are the stages' own
        inv = torch.argsort(self.perm)
        to_out = lambda v: v.view(B, C, H).permute(0, 2, 1)[:, :, inv]  # noqa: E731
        others["pred_fc"] = to_out(preds[-1])
        others["pred_fc_stages"] = [to_out(p) for p in preds]
        if y is not None:
            yr = y[:, :, self.perm].permute(0, 2, 1).reshape(N, H)
            others["model_loss"], others["model_loss_parts"] = self.loss(preds, yr, u, a, fut)
            if self.diag and not torch.jit.is_tracing():
                with torch.no_grad():
                    self.diag_add(yr, preds[-1], u, fut)
        return others["pred_fc"], others

    # ------------------------------------------------------------------------------------------------- loss
    def band_targets(self, u, yr):
        """the band increments of the labels: Y_s - Y_{s-1} over the future (Y_{-1} = x_S)."""
        S = u.shape[1]
        Y = [v[:, S:] for v in self.mspr.views(torch.cat([u, yr], 1))]
        prev = [u[:, -1:]] + Y[:-1]
        return [Y[s] - prev[s] for s in range(self.L)]

    def seg_targets(self, yr, n_seg, floor):
        """the closed-form statistics of the future segments: mean, std (+ skew, log tail)."""
        N, H = yr.shape
        T = n_seg * self.seg_out
        yp = torch.cat([yr, yr[:, -1:].expand(N, T - H)], 1) if T > H else yr
        mu, sd = segment_stats(yp, n_seg, floor)
        sh = None
        if self.ext:
            w = yp.reshape(N * n_seg, self.seg_out)
            sh = shape_stats(w, 1e-3 * sd.reshape(-1)).reshape(N, n_seg, 2)
        return mu, sd, sh

    def err(self, e):
        """the forecast error term: |e| (fc_loss mae), e^2 (mse) or e^2 + |e| (mse_mae)."""
        return e.abs() if self.p_err == 1 else e * e if self.p_err == 2 else e * e + e.abs()

    def err_s(self, e, s):
        """the error term of e in units of the scale s: |e| / s, e^2 / s^2 or both (= err(e / s))."""
        return self.err(e / s)

    def loss(self, preds, yr, u, a, fut):
        # v610 C2 (loss_scale frame, normalised settings): the errors in the units of the future frame's scale
        # (detached, mean weight 1 per batch): every window counts by its relative error, the calm ones too
        wgt = 1.0
        if self.loss_scale == "frame" and fut is not None:
            wgt = 1.0 / fut["Sf"].detach().clamp(min=1e-6)
            wgt = wgt / wgt.mean()
        lf = (self.err(preds[-1] - yr) * wgt).mean()
        parts = {"final_mae": float((preds[-1] - yr).abs().mean())}
        if self.p_err >= 2:
            parts["final_mse"] = float(((preds[-1] - yr) ** 2).mean())
        total = lf
        if self.L == 1:  # rev 11: one stage = the final target only (no stage loss)
            pass
        elif self.stage_w > 0 and fut is not None and "band_ratio" in fut:  # v623 (4): standardised per band
            S = u.shape[1]
            V = self.mspr.views(torch.cat([u, yr], 1))
            tgt = [V[k][:, S:] for k in range(self.L - 1)] + [yr]
            s0 = a["lsa"]["s0"].detach()
            sd = (fut["band_ratio"] * s0[:, None]).detach()  # the input band stds (data units)
            terms = [self.err_s(preds[0] - tgt[0], s0[:, None]).mean()]
            for k in range(1, self.L):
                e = (preds[k] - preds[k - 1]) - (tgt[k] - tgt[k - 1])
                terms.append(self.err_s(e, sd[:, k - 1][:, None]).mean())
            ls = sum(terms) / self.L
            total = total + self.stage_w * ls
            parts["stage_mae"] = float(ls)
        elif self.stage_w > 0 and self.stage_target == "cumulative":  # the MSPR versions of the labels
            S = u.shape[1]
            V = self.mspr.views(torch.cat([u, yr], 1))
            ls = sum((self.err(preds[s] - V[s][:, S:]) * wgt).mean() for s in range(self.L - 1)) / (self.L - 1)
            total = total + self.stage_w * ls
            parts["stage_mae"] = float(ls)
        elif self.stage_w > 0:
            dY = self.band_targets(u, yr)
            prev = [u[:, -1:]] + preds[:-1]
            ls = sum(self.err_s(preds[s] - prev[s] - dY[s], self.band_scale[s]).mean() for s in range(self.L)) / self.L
            total = total + self.stage_w * ls
            parts["stage_mae"] = float(ls)
        if self.stat_w > 0 and fut is not None and fut.get("dec"):  # rev 8: each stage's statistics against its own target view (the labels' MSPR views: training only)
            S = u.shape[1]
            m0, s0 = a["lsa"]["m0"][:, None], a["lsa"]["s0"][:, None]
            yd = yr - fut["tout"] if "tout" in fut else yr
            V = self.mspr.views(torch.cat([u, yd], 1))
            sl = fut["idx"][None].expand_as(yr)
            Bs, Lb = self.lsa_cal_B, self.lsa_cal_L
            terms = []
            for k, D in enumerate(fut["bins"]):
                if D is None:
                    continue
                tgt = yd if k == self.L - 1 else V[k][:, S:]  # the one statistics group (lsa_pred one | pool) is the final target's
                if self.lsa_dec_mm and k > 0:  # rev 10: the (min, max) of the stage's increment over the previous stage's target, per bin (s0 units)
                    inc = (tgt - (yd if k - 1 == self.L - 1 else V[k - 1][:, S:])) / s0
                    ix = fut["idx"][None].expand_as(inc)
                    lo = inc.new_full((len(inc), fut["n_g"]), 1e9).scatter_reduce(1, ix, inc, "amin", include_self=False)
                    hi = inc.new_full((len(inc), fut["n_g"]), -1e9).scatter_reduce(1, ix, inc, "amax", include_self=False)
                    c_ = Bs * torch.tanh(D[..., 0] / Bs)
                    r_ = 0.5 * torch.exp(Lb * torch.tanh(D[..., 1] / Lb))
                    terms.append(((c_ - r_ - lo).abs() + (c_ + r_ - hi).abs()).mean())
                    continue
                _, m_y, s_y, _ = slot_moments(tgt - m0, sl, fut["n_g"], a["floor"])
                if self.lsa_cal_base == "local":  # c31: the targets of the offsets from the last input group (lsa_denorm_bins)
                    mA_, sA_ = a["lsa"]["mA"][:, None], a["lsa"]["sA"][:, None]
                    mu_y = ((m_y - (mA_ - m0)) / s0).clamp(-0.98 * Bs, 0.98 * Bs)
                    la_y = torch.log(s_y) - torch.log(sA_)
                else:
                    mu_y = (m_y / s0).clamp(-0.98 * Bs, 0.98 * Bs)
                    la_y = torch.log(s_y) - torch.log(s0)
                if self.lsa_shape == "global" and fut.get("lsz") is not None and fut["lsz"][k] is not None:
                    la_y = la_y - fut["lsz"][k]  # the log gain that maps the stage output's bin std onto the target's
                la_y = la_y.clamp(-0.98 * Lb, 0.98 * Lb)
                mu_p = Bs * torch.tanh(D[..., 0] / Bs)
                term = (mu_p - mu_y).abs().mean() + (Lb * torch.tanh(D[..., 1] / Lb) - la_y).abs().mean()
                if D.shape[-1] == 3:  # u: the realised level error of the (unshrunk) predicted level
                    up_ = 3.0 * torch.tanh(F.softplus(D[..., 2]) / 3.0)
                    term = term + (up_ - (mu_p - mu_y).abs().detach().clamp(max=3.0)).abs().mean()
                terms.append(term)
            lst = sum(terms) / len(terms)
            total = total + self.stat_w * lst
            parts["stat"] = float(lst)
        elif self.stat_w > 0 and fut is not None and fut.get("lsa") and not fut.get("fixed"):  # D8: the future groups' statistics (Q_out)
            m0, s0 = a["lsa"]["m0"], a["lsa"]["s0"]
            yd = (yr - fut["tout"]).detach() if "tout" in fut else yr  # v623: deseasonalised targets (no gradient)
            n_y, m_y, s_y, u_y = slot_moments(yd - m0[:, None], fut["idx"][None].expand_as(yr), fut["n_g"], a["floor"])
            y0 = None
            if self.lsa_target == "x0" or self.lsa_cs or self.lsa_uv == "coarse":  # v622: the level target = the group means of the coarsest MSPR view
                y0 = self.mspr.view(torch.cat([a["u"].detach(), yd], 1), 0)[:, u.shape[1]:]
            if self.lsa_target == "x0":
                m_y = group_mean(y0 - m0[:, None], fut["idx"], fut["n_g"])
            if fut.get("sync") and self.training:
                self.lsa_calibrate(fut, m0[:, None] + m_y - fut["base_g"].detach(), s0)
            terms = [self.level_w * ((fut["m_out"] - m0[:, None] - m_y).abs() / s0[:, None]).mean(),
                     (fut["ls_out"] - torch.log(s_y)).abs().mean()]
            if self.lsa_gate_on and self.lsa_uv != "mix":  # v732: u_b is trained only where it has a parameter (not closed form)
                terms.append((fut["u_out"] - u_y).abs().mean())
            if "v_out" in fut and self.lsa_uv != "mix":  # v625: + the non-stationarity of the future groups (the three v624 terms keep their weight)
                v_y = trend_share((y0 if (self.lsa_cs or self.lsa_uv == "coarse") else yd).detach(), fut["idx"][None].expand_as(yr), fut["n_g"], a["floor"])
                terms.append((fut["v_out"] - v_y).abs().mean())
            if "c1_out" in fut:  # rev 3: c1 / c2 against the shift test (shift_T, 5 % level) between the true bins / inside the true bin
                sl_ = fut["idx"][None].expand_as(yr)
                lq = a["lsa"]
                mp = torch.cat([lq["mk"][:, :1] - m0[:, None], m_y[:, :-1]], 1)  # the previous bin (bin 0: the last input group)
                sp_ = torch.cat([lq["sk"][:, :1], s_y[:, :-1]], 1)
                np_ = torch.cat([lq["n0"][:, None].to(n_y.dtype), n_y[:, :-1]], 1)
                up_ = torch.cat([lq["uk"][:, :1], u_y[:, :-1]], 1)
                if self.lsa_shift == "bic":  # rev 4: soft labels = the BIC posterior of "two regimes" (c1: adjacent bins, c2: change-point scan inside the bin)
                    lab1 = torch.sigmoid(shift_evidence(mp, sp_, np_, up_, m_y, s_y, n_y, u_y))
                    ev2, ok2 = split_evidence(yd.detach(), sl_, fut["n_g"], a["floor"])
                    lab2 = torch.where(ok2, torch.sigmoid(ev2), torch.zeros_like(ev2)).to(m_y.dtype)
                else:
                    lab1 = (torch.exp(-0.5 * shift_T(mp, sp_, np_, up_, m_y, s_y, n_y, u_y)) < 0.05).to(m_y.dtype)
                    T2, ok2 = half_shift_T(yd.detach(), sl_, fut["n_g"], a["floor"])
                    lab2 = ((torch.exp(-0.5 * T2) < 0.05) & ok2).to(m_y.dtype)
                bce = lambda p_, l_: F.binary_cross_entropy(p_.clamp(1e-4, 1 - 1e-4), l_.detach())  # noqa: E731
                terms.append(bce(fut["c1_out"], lab1) + bce(fut["c2_out"], lab2))
                parts["c1_mean"], parts["c2_mean"] = float(fut["c1_out"].mean()), float(fut["c2_out"].mean())
                parts["c1_lab"], parts["c2_lab"] = float(lab1.mean()), float(lab2.mean())
            if "ub_out" in fut:  # v731 cal2 finest-stage calibration: u_b = the level error scale, s_p = the shape correlation
                ubl = ((fut["m_out"].detach() - m0[:, None] - m_y).abs() / s0[:, None]).clamp(max=3.0)
                yh = preds[-1].detach()
                ch = yh - group_mean(yh, fut["idx"], fut["n_g"])[:, fut["idx"]]
                cy = yd.detach() - group_mean(yd.detach(), fut["idx"], fut["n_g"])[:, fut["idx"]]
                cv = group_mean(ch * cy, fut["idx"], fut["n_g"])
                spl = (cv / (group_mean(ch * ch, fut["idx"], fut["n_g"]) * group_mean(cy * cy, fut["idx"], fut["n_g"]) + 1e-12).sqrt()).clamp(0, 1)
                terms.append((fut["ub_out"] - ubl).abs().mean() + (fut["sp_out"] - spl).abs().mean())
            if "lsig" in fut:  # v627 F3: beta-NLL of the level residual (detached: trains sigma only), in s0 units
                rr = ((fut["m_out"] - m0[:, None] - m_y) / s0[:, None]).detach()
                ln = fut["lsig"] - torch.log(s0)[:, None]
                nll = ln + 0.5 * rr.pow(2) * torch.exp(-2 * ln)
                wb = torch.exp(2 * self.lsa_unc_beta * ln).detach()
                terms.append(self.lsa_unc_w * (wb * nll).mean())
                parts["unc_nll"] = float(nll.mean())
            lst = sum(terms) / (len(terms) if ("c1_out" in fut or self.lsa_dec) else 3)
            if "c1_val" in fut:
                parts["c1_mean"], parts["c2_mean"] = float(fut["c1_val"].mean()), float(fut["c2_val"].mean())
            total = total + self.stat_w * lst
            parts["stat"] = float(lst)
        elif self.stat_w > 0 and fut is not None and not fut.get("lsa"):
            sig = a["st"]["sigma"]
            yd = yr - fut["tout"] if "tout" in fut else yr  # the deseasonalised labels
            mu_y, sd_y, sh_y = self.seg_targets(yd, fut["n_seg"], a["floor"])
            terms = [self.level_w * ((fut["mu_hat"] - mu_y).abs() / sig[:, None]).mean(),
                     (fut["ls_hat"] - torch.log(sd_y)).abs().mean()]
            if self.ext:
                hold = a["feats"][:, SKEW_IDX:SKEW_IDX + 2]
                terms.append(((hold[:, None] + fut["D"][..., 2:4]) - sh_y).abs().mean())
            lst = sum(terms) / len(terms)
            total = total + self.stat_w * lst
            parts["stat"] = float(lst)
        return total, parts

    # --------------------------------------------------------------------------------------- closed-form start
    @torch.no_grad()
    def init_from_data(self, loader, max_windows=20000, max_rows=24000):
        # the batches are streamed into the training series (CPU, absolute rows t0 ..), the windows are not kept:
        # all of them are B x (S + H) x C (traffic H 720: ~32 GB); the <= max_rows // C windows used below are
        # sliced back from the series (the windows are slices of it, so the start is unchanged)
        buf, cov_b, t0s, n = None, None, [], 0
        for b in loader:
            assert "t0" in b, "TSv6 init needs t0 (the window start) in the training batches"
            w = torch.cat([b["data"], b["label"]], 1).float().cpu()
            t = b["t0"].long().cpu()
            S, H, C = b["data"].shape[1], b["label"].shape[1], w.shape[2]
            end = int(t.max()) + S + H
            if buf is None or end > len(buf):  # grow the series buffer to the last row seen
                grow = end - (0 if buf is None else len(buf))
                buf = torch.cat([buf, torch.zeros(grow, C)]) if buf is not None else torch.zeros(end, C)
                cov_b = torch.cat([cov_b, torch.zeros(grow)]) if cov_b is not None else torch.zeros(end)
            idx = (t[:, None] + torch.arange(S + H)[None]).reshape(-1)
            buf[idx] = w.reshape(-1, C)
            cov_b[idx] = 1.0
            t0s.append(t)
            n += len(t)
            if n >= max_windows:
                break
        dev = self.chan_std.device
        t0 = torch.cat(t0s).to(dev)
        B = len(t0)
        lo = int(t0.min())
        T = int(t0.max()) - lo + S + H
        ser, mask = buf[lo:lo + T].to(dev), cov_b[lo:lo + T].to(dev)
        del buf, cov_b
        win = lambda r: ser[(r - lo)[:, None] + torch.arange(S + H, device=dev)[None]]  # noqa: E731  windows at t0 = r
        cov = mask.bool()
        self.chan_std.copy_(ser[cov].std(0).clamp(min=1e-6))
        self.chan_mean.copy_(ser[cov].mean(0))
        self.perm.copy_(seriation(ser))
        net = self.net
        msg = [f"[TSv7] setting {self.record_info['setting']} (mspr {self.mspr_on}, norm {self.norm}); training "
               f"values V = {T} x {C} = {T * C / 1e6:.3f}M"]
        ser_d = ser
        if self.tmpl_on:
            t_abs = t0.min() + torch.arange(T, device=dev)
            per = detect_periods(ser, mask, self.n_per, float(getattr(self.configs, "template_acf_min", 0.2)),
                                 self.p_max)
            per = self.refine_periods(ser, mask, t_abs, per, msg)
            self.periods.zero_()
            self.prof.zero_()
            if per:
                profs = fit_profiles(ser, mask, t_abs, per, self.chan_std)
                for p, (P, pr) in enumerate(zip(per, profs)):
                    self.periods[p] = P
                    self.prof[p, :, :P] = pr
                    ser_d = ser_d - self.chan_std[None] * pr.T[(t_abs % P).long()]
                amp = [round(float(pr.std(1).mean()), 3) for pr in profs]
                msg.append(f"[TSv7] seasonal template: periods {per} steps, profile std (in channel std) {amp}")
            else:
                msg.append("[TSv7] seasonal template: no period found (ACF of the increments < "
                           f"{getattr(self.configs, 'template_acf_min', 0.2)}): none")
            self.record_info["periods"] = str(per)
            if self.amp_win:
                self.log_ta.data.copy_(torch.log(self.amp_T0 * torch.clamp(self.periods.float(), min=1.0)))
        elif net.basis_from < net.n_bins or net.phase is not None:  # 6-A / M1 without a template: detect them
            per = detect_periods(ser, mask, len(net.basis_periods),
                                 float(getattr(self.configs, "template_acf_min", 0.2)), self.p_max)
            per = self.refine_periods(ser, mask, t0.min() + torch.arange(T, device=dev), per, msg)
            self.record_info["periods"] = str(per)
            msg.append(f"[TSv7] periods for the phase encoding (M1) / the far-lead basis (6-A): {per}")
        else:
            per = []
        net.set_periods(per)
        if self.ext:
            kg = kalman_gain(ser_d[cov] if bool(cov.all()) else ser_d)
            self.kappa_logit.data.copy_(torch.logit(kg.clamp(0.02, 0.98)))
            msg.append(f"[TSv7] level gain kappa (closed-form Kalman start) min / mean / max {float(kg.min()):.3f} / "
                       f"{float(kg.mean()):.3f} / {float(kg.max()):.3f}")
        if self.mix_on:
            msg.append(self.fit_level_mix(ser_d, t0 - t0.min(), S, H))
        if self.krig:
            msg.append(self.fit_krig(ser_d, mask, t0 - t0.min(), S, H))
        keep = torch.arange(B, device=dev)
        if B * C > max_rows:
            keep = torch.randperm(B, generator=torch.Generator().manual_seed(0))[:max_rows // C].sort().values.to(dev)
        wk = win(t0[keep])
        x, y = wk[:, :S], wk[:, S:]
        B = len(x)
        u = x[:, :, self.perm].permute(0, 2, 1).reshape(B * C, S)
        yr = y[:, :, self.perm].permute(0, 2, 1).reshape(B * C, H)
        if self.mspr_on and self.mspr_cuts == "energy":  # rev 4: equal-energy stage bands from the training inputs
            msg.append(f"[TSv7] MSPR energy cuts: periods {self.mspr.fit_energy_cuts(u)} steps")
        if self.mspr_on:
            dY = self.band_targets(u, yr)
            self.band_scale.copy_(torch.stack([d.abs().mean() for d in dY]).clamp(min=1e-6))
            msg.append(f"[TSv7] MSPR ({self.mspr.transform}): cut periods "
                       f"{[round(2 * math.pi / float(c), 1) for c in self.mspr.cuts[:-1]]} steps; band scales "
                       f"{[round(float(v), 4) for v in self.band_scale]}")
        J = math.ceil(H / net.seg)
        msg.append(f"[TSv7] tokens: input {net.rows} rows x {net.n_in} patches ({net.P} steps, stride {net.stride}; "
                   f"{'soft variable groups' if net.emb.soft else f'{net.P_c} variable(s) per row'}) = {net.rows * net.n_in}"
                   f"{f' + {net.rows} statistics tokens' if net.n_stat_tok else ''}"
                   f"{'; phase encoding of the detected periods' if int(net.basis_periods.max()) > 0 and net.phase is not None else ''}"
                   f"{'; convex patch copy' if net.copy else ''}; future "
                   f"{net.rows} x {J} segments of "
                   f"{net.seg} = {net.rows * J}; lead bins {net.n_bins}")
        last = float((u[:, -1:] - yr).abs().mean())
        mean = float((u.mean(1, keepdim=True) - yr).abs().mean())
        start = "held frame" if self.normed else ("last value" if self.anchor == "last" else "zero forecast")
        if self.lsa:
            if self.template_active():  # v623: the LSA statistics / level of the deseasonalised windows
                tin, tout, _ = self.seasonal(u, t0[keep], H, B)
                u, yr = u - tin, yr - tout
            _, M, q = self.lsa_segments(u, self.floor * self.rows(self.chan_std, B))
            mA = q["m0"] + q["w"][:, 0] * q["m"][:, 0]
            msg.append(f"[TSv7] LSA segments (M_max {self.lsa_M}, grid {self.lsa_G}, bic {self.lsa_bic:g}): M mean "
                       f"{float(M.float().mean()):.2f}, M = 1 in {float((M == 1).float().mean()) * 100:.0f}% of rows; "
                       f"last segment {float(q['n'][:, 0].mean()):.1f} steps, w_0 {float(q['w'][:, 0].mean()):.2f}, "
                       f"u_0 {float(q['u'][:, 0].mean()):.2f}; future groups M_pred {math.ceil(self.lsa_M * H / S)} "
                       f"at H {H}; train MAE regime anchor m_A {float((mA[:, None] - yr).abs().mean()):.4f}")
            if self.lsa_nonstat:  # v625: the non-stationarity of the input bins and of the future groups (the hold of v_0)
                fl = self.floor * self.rows(self.chan_std, B)
                n_g, idx, _ = future_groups(H, S, self.lsa_M, u.device, u.dtype)
                v_y = trend_share(yr, idx[None].expand_as(yr), n_g, fl)
                v0 = q["v"][:, 0].clamp(0.01, 0.99)
                msg.append(f"[TSv7] v625 non-stationarity v (adjusted trend R^2 per {self.lsa_G}-step bin): input window "
                           f"{float(q['v_all'].mean()):.3f}, last segment v_0 {float(q['v'][:, 0].mean()):.3f}, future "
                           f"groups {float(v_y.mean()):.3f}; train MAE of v: hold v_0 {float((v0[:, None] - v_y).abs().mean()):.3f}"
                           f" | the train mean {float((v_y - v_y.mean()).abs().mean()):.3f}")
            start = "regime anchor m_A"
            if self.lsa_level == "decay":
                msg.append(self.fit_lsa_level(u, yr, q, mA, B, H))
                start = "decay level"
            if self.lsa_linit == "ridge" or self.lsa_sinit == "fit":  # v627 R1 / R2 (after the decay level: its residual)
                msg.append(self.fit_lsa_ridge(u, yr, B, H))
        msg.append(f"[TSv7] train MAE: last value {last:.4f} | window mean {mean:.4f} (the start = the {start})")
        print("\n".join(msg))

    @torch.no_grad()
    def fit_lsa_ridge(self, u, yr, B, H, n_blk=4, lams=(1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), r2_floor=1e-4):
        """v627 R1 / R2 closed-form starts on the deseasonalised training windows u, yr (rows in time order).
        r_j = the group mean of (y - the closed-form level) / s0.
        R1: ridge of r on a x e x phi (pooled over the variables). Blocked cross-validation over n_blk contiguous time
        blocks: lambda (x the mean diagonal) minimises the mean held-out MSE; the term is kept only if it beats r = 0 on at
        least lsa_ridge_wins (default all n_blk) held-out blocks, then refit on all rows (the latest quarter alone, or 3 of
        4 blocks, kept terms that hurt Exchange-96 val; with all 4 the kept cases are those where val improves too).
        R2: log max(r_res^2, r2_floor) + 1.27 on e x phi (ridge 1e-3), r_res = r minus R1; then the exact Gaussian scale
        per future group, c_j = log mean_n(r_res^2 e^(-lv)), folded back into e x phi by a second least-squares pass (the
        log-regression alone is biased by heavy tails / near-zero residuals)."""
        q = self.analyse_lsa(u, B)["lsa"]
        n_g, idx, tau = future_groups(H, self.S, self.lsa_M, u.device, u.dtype)
        base = self.lsa_base(q, tau, B)
        r = ((group_mean(yr, idx, n_g) - base) / q["s0"][:, None]).double()  # N x n_g
        a, e = self.lsa_signed(q).double(), self.lsa_even(q).double()
        phi = lead_splines(tau, LSA_NB, tau_max=4096.0).double()
        N, dev = len(r), r.device
        msg = []

        def gram(f, rows, tgt):
            K = f.shape[1] * LSA_NB
            G = torch.zeros(K, K, dtype=torch.float64, device=dev)
            bv = torch.zeros(K, dtype=torch.float64, device=dev)
            for j in range(n_g):
                Xj = (f[rows, :, None] * phi[j][None, None, :]).flatten(1)
                G += Xj.T @ Xj
                bv += Xj.T @ tgt[rows, j]
            return G, bv

        def solve(G, bv, lam):
            return torch.linalg.solve(G + lam * G.diagonal().mean() * torch.eye(len(G), dtype=G.dtype, device=dev), bv)

        pred = lambda f, w, rows: (f[rows] @ w.view(f.shape[1], LSA_NB)) @ phi.T  # noqa: E731
        corr = torch.zeros_like(r)
        if self.lsa_linit == "ridge":
            f = (a[:, :, None] * e[:, None, :]).flatten(1)  # N x (M + 1) LSA_NE: odd
            blocks = torch.arange(N, device=dev).chunk(n_blk)
            GB = [gram(f, rb, r) for rb in blocks]
            Gt, bt = sum(g_[0] for g_ in GB), sum(g_[1] for g_ in GB)
            e0 = torch.tensor([float(r[rb].pow(2).mean()) for rb in blocks])
            best = None
            for lam in lams:
                eb = torch.tensor([float((r[rb] - pred(f, solve(Gt - GB[i][0], bt - GB[i][1], lam), rb)).pow(2).mean())
                                   for i, rb in enumerate(blocks)])
                if best is None or float((eb / e0).mean()) < float((best[1] / e0).mean()):
                    best = (lam, eb)
            wins = int((best[1] < e0).sum())
            keep = wins >= min(self.lsa_rwins, n_blk)
            if keep:
                w = solve(Gt, bt, best[0])
                self.lsa_lvC.data.copy_(w.view(self.lsa_M + 1, LSA_NE, LSA_NB).to(self.lsa_lvC.dtype))
                corr = pred(f, w, torch.arange(N, device=dev))
            else:
                self.lsa_lvC.data.zero_()
            msg.append(f"[TSv7] v627 R1 ridge level start (a x e x phi, {f.shape[1] * LSA_NB} weights; {n_blk}-block time CV): "
                       f"held-out level MSE / none {[round(v, 3) for v in (best[1] / e0).tolist()]} at lambda {best[0]:g}, "
                       f"better in {wins} / {n_blk} blocks: {'kept' if keep else 'not kept (zero)'}; train level MSE (s0 "
                       f"units) {float(r.pow(2).mean()):.4f} -> {float((r - corr).pow(2).mean()):.4f}")
        if self.lsa_sinit == "fit":
            rr2 = (r - corr).pow(2)
            all_r = torch.arange(N, device=dev)
            G, bv = gram(e, all_r, torch.log(rr2.clamp(min=r2_floor)) + 1.27)
            w = solve(G, bv, 1e-3)
            lv = pred(e, w, all_r)
            c = torch.log((rr2 * torch.exp(-lv)).mean(0))  # n_g: the exact Gaussian scale per group
            G2, bv2 = gram(e, all_r, lv + c[None])
            w = solve(G2, bv2, 1e-6)
            lv2 = pred(e, w, all_r)
            self.lsa_sgC.data.copy_(w.view(LSA_NE, LSA_NB).to(self.lsa_sgC.dtype))
            nll = lambda v: float((0.5 * v + 0.5 * rr2 * torch.exp(-v)).mean())  # noqa: E731
            msg.append(f"[TSv7] v627 R2 sigma start (log-variance on e x phi + Gaussian scale): train NLL (s0 units) "
                       f"sigma = s0 {nll(torch.zeros_like(lv)):.3f} -> log-fit {nll(lv):.3f} -> calibrated {nll(lv2):.3f}; "
                       f"median sigma / s0 first / last group {float(torch.exp(0.5 * lv2[:, 0]).median()):.2f} / "
                       f"{float(torch.exp(0.5 * lv2[:, -1]).median()):.2f}; 1-sigma coverage "
                       f"{float((rr2.sqrt() < torch.exp(0.5 * lv2)).double().mean()):.2f}")
        return "\n".join(msg)

    @torch.no_grad()
    def fit_lsa_level(self, u, yr, q, mA, B, H):
        """v621 closed-form start: per variable (T, c) from the grids LSA_T_GRID x LSA_C_GRID by the MSE of the level
        on the training windows. Fitted on a random half of the windows and kept only where it beats the hold (T, c =
        LSA_T_HOLD, LSA_C_HOLD: the v620 m_A) on the other half; elsewhere the hold."""
        C = self.C
        n0, u0, m0 = q["n"][:, 0], q["u"][:, 0], q["m0"]
        lead = torch.arange(1, H + 1, device=u.device, dtype=u.dtype)
        err = []
        for c in LSA_C_GRID:
            e = mA + self.lsa_kappa(u0, n0, c) * (u[:, -1] - mA)
            for T in LSA_T_GRID:
                lev = m0[:, None] + torch.exp(-lead / T)[None] * (e - m0)[:, None]
                err.append((lev - yr).pow(2).mean(1))
        err = torch.stack(err, 1).view(B, C, len(LSA_C_GRID), len(LSA_T_GRID))  # rows b C + rank
        half = torch.rand(B, generator=torch.Generator().manual_seed(1)).to(u.device) < 0.5
        ea, eb = err[half].mean(0).flatten(1), err[~half].mean(0).flatten(1)  # rank x grid
        best = ea.argmin(1)
        keep = eb.gather(1, best[:, None])[:, 0] < eb[:, 0]  # grid 0 = the hold
        best = torch.where(keep, best, torch.zeros_like(best))
        ci, ti = best // len(LSA_T_GRID), best % len(LSA_T_GRID)
        Tg = torch.tensor(LSA_T_GRID, device=u.device, dtype=u.dtype)
        cg = torch.tensor(LSA_C_GRID, device=u.device, dtype=u.dtype)
        self.lsa_logT.data[self.perm] = torch.log(Tg[ti])  # rank r -> channel perm[r]
        self.lsa_logc.data[self.perm] = torch.log(cg[ci])
        e_all = err.mean(0).flatten(1)
        mse_hold, mse_fit = float(e_all[:, 0].mean()), float(e_all.gather(1, best[:, None]).mean())
        Tk, ck = Tg[ti][keep], cg[ci][keep]
        return (f"[TSv7] v621 decay level (closed form, kept on the held-out half): {int(keep.sum())} / {C} variables; "
                f"T median {float(Tk.median()) if len(Tk) else float('nan'):.0f}, kappa weight c median "
                f"{float(ck.median()) if len(ck) else float('nan'):.3g}; train level MSE hold m_A {mse_hold:.4f} -> "
                f"{mse_fit:.4f}")

    @torch.no_grad()
    def fit_krig(self, ser_d, mask, rel0, S, H, budget=2.5e7):
        """K1 / K2 closed-form start: the semivariograms of the deseasonalised training series, normalised (gamma(1)
        = 1) and pooled per group; theta = 0; K2: c = E fl^2 / sigma^2 per channel and k from a grid by the Gaussian
        NLL of the kriging residuals on the training windows; eta = 0."""
        C, gs, K = self.C, self.krig_gs, self.krig_K
        g = semivariogram(ser_d, mask, self.krig_hmax)
        g = extend_variogram(g / g[:, 1:2].clamp(min=1e-12), self.krig_hmax + 1)[self.perm]  # rank order
        self.krig_g.copy_(torch.stack([g[k * gs:(k + 1) * gs].mean(0) for k in range(K)]))
        self.krig_theta.data.zero_()
        n = int(min(len(rel0), max(32, budget // ((S + H) * C))))
        sel = torch.linspace(0, len(rel0) - 1, n, device=rel0.device).long()
        wd = ser_d[rel0[sel][:, None] + torch.arange(S + H, device=rel0.device)[None]][:, :, self.perm]
        u, y = wd[:, :S].transpose(1, 2), wd[:, S:].transpose(1, 2)  # n x C x S / H (rank order)
        w, var = kriging(self.krig_variogram(S + H).double(), S, H, self.krig_nug)
        w, var = w.float(), var.float()
        A = torch.cat([u[:, k * gs:(k + 1) * gs] @ w[k] for k in range(K)], 1)
        rw = []
        if self.krig_robust:  # R1: per group, the fitted variogram vs the random walk on the later 30 % windows
            h0 = int(0.7 * len(u))
            for k in range(K):
                sl = slice(k * gs, (k + 1) * gs)
                e_k = float((A[h0:, sl] - y[h0:, sl]).abs().mean())
                e_l = float((u[h0:, sl, -1:] - y[h0:, sl]).abs().mean())
                if e_l < e_k:
                    self.krig_g[k] = torch.arange(self.krig_g.shape[1], device=self.krig_g.device,
                                                  dtype=self.krig_g.dtype)
                    rw.append(k)
            if rw:
                w, var = kriging(self.krig_variogram(S + H).double(), S, H, self.krig_nug)
                w, var = w.float(), var.float()
                A = torch.cat([u[:, k * gs:(k + 1) * gs] @ w[k] for k in range(K)], 1)
        self._krig_w = None
        e = [float((v - y).abs().mean()) for v in (u.mean(2, keepdim=True), u[..., -1:], A)]
        out = (f"[TSv7] kriging frame (K1, {K} variogram group(s)): training MAE (deseasonalised) window mean "
               f"{e[0]:.4f} | last value {e[1]:.4f} | kriging {e[2]:.4f}; weight on the last value at lead 1 / {H}: "
               f"{float(w[:, -1, 0].mean()):.2f} / {float(w[:, -1, -1].mean()):.2f}"
               + (f"; R1 random-walk variogram in {len(rw)} / {K} group(s)" if self.krig_robust else ""))
        if self.krig_scale:
            sig2 = torch.maximum(u.std(2, unbiased=False), self.floor * self.chan_std[self.perm][None]).pow(2)
            fl2 = u.diff(dim=2).pow(2).mean(2)
            c = (fl2 / sig2).mean(0)
            self.krig_c.copy_(c[torch.argsort(self.perm)])  # channel order
            v = var.clamp(min=1e-4)[torch.arange(C, device=u.device) // gs]
            e2 = (A - y).pow(2)
            best = None
            for k in (0.0, 8.0, 32.0, 128.0, 512.0, 1e4):
                s2 = (v[None] * (((S - 1) * fl2 + k * c * sig2) / (S - 1 + k) / 2)[..., None]).clamp(min=1e-8)
                nll = float(torch.nan_to_num((torch.log(s2) + e2 / s2).mean(), nan=1e9))
                if best is None or nll < best[0]:
                    best = (nll, k, s2)
            self.krig_logk.data.fill_(math.log(max(best[1], 1e-2)))
            self.krig_eta.data.zero_()
            out += (f"; lead scale (K2): shrinkage k {best[1]:g} (Gaussian NLL), RMS of the normalised residual "
                    f"{float((e2 / sig2[..., None]).mean().sqrt()):.2f} (window std) -> "
                    f"{float((e2 / best[2]).mean().sqrt()):.2f} (kriging scale)")
        return out

    @torch.no_grad()
    def fit_level_mix(self, ser_d, rel0, S, H, budget=2.5e7):
        """7-B closed-form start: per channel, beta (least squares, clipped to [0, 1]) and T_m (grid) of the level path
        ref + beta (1 - e^(-tau / T_m)) (mu - ref) on the deseasonalised training windows (MSE vs the labels)."""
        C = self.C
        n = int(min(len(rel0), max(32, budget // ((S + H) * C))))
        sel = torch.linspace(0, len(rel0) - 1, n, device=rel0.device).long()
        w = ser_d[rel0[sel][:, None] + torch.arange(S + H, device=rel0.device)[None]]  # n x (S + H) x C
        wl = level_weights(torch.sigmoid(self.kappa_logit), S)  # C x S
        ref = (w[:, :S] * wl.T[None]).sum(1)  # n x C
        d = w[:, :S].mean(1) - ref
        e = w[:, S:] - ref[:, None]  # n x H x C
        tau = torch.arange(1, H + 1, device=w.device, dtype=w.dtype)
        h = n // 2  # fitted on the earlier half of the windows, kept only if it also helps on the later half
        best = None
        for T in (24.0, 48.0, 96.0, 192.0, 384.0, 768.0):
            f = (1 - torch.exp(-tau / T))[None, :, None] * d[:, None]  # n x H x C
            beta = ((e[:h] * f[:h]).sum((0, 1)) / f[:h].pow(2).sum((0, 1)).clamp(min=1e-12)).clamp(0, 1)
            err = (e[:h] - beta * f[:h]).pow(2).mean((0, 1))
            err_v = (e[h:] - beta * f[h:]).pow(2).mean((0, 1))
            if best is None:
                best = [err, beta, torch.full_like(beta, T), err_v]
            else:
                k = err < best[0]
                best = [torch.where(k, a, b) for a, b in zip((err, beta, torch.full_like(beta, T), err_v), best)]
        e0_v = e[h:].pow(2).mean((0, 1))
        keep = best[3] < 0.99 * e0_v  # at least 1% better on the later half, else no mix (beta 0)
        beta = torch.where(keep, best[1], torch.zeros_like(best[1]))
        self.mix_beta.data.copy_(beta)
        self.log_tm.data.copy_(torch.log(best[2]))
        e_v = torch.where(keep, best[3], e0_v)
        return (f"[TSv7] level mix (7-B, fit on {h} / check on {n - h} training windows): beta "
                f"{[round(float(v), 2) for v in beta]}, T_m {[int(v) for v in best[2]]}; level MSE (later half) "
                f"{float(e0_v.mean()):.4f} -> {float(e_v.mean()):.4f}")

    # ---------------------------------------------------------------------------------------- diagnostics
    def diag_reset(self):
        self._dg = {}

    @torch.no_grad()
    def diag_add(self, yr, pred, u, fut):
        d = self._dg
        terms = [("forecast", pred - yr), ("last", u[:, -1:] - yr)]
        if fut is not None and "Mf" in fut:
            terms.append(("frame", fut["Mf"] + fut.get("tout", 0.0) - yr))
        for key, v in terms:
            d[key] = d.get(key, 0.0) + float(v.abs().sum())
        d["n"] = d.get("n", 0) + yr.numel()

    def diag_report(self, tag):
        """-> the MAE (data units) of the pass since diag_reset: last value (of the deseasonalised input when a
        template is used), frame (z = 0; normalised settings), forecast. The training log prints them."""
        d = self._dg
        if not d or "n" not in d:
            return {}
        return {k: d[k] / d["n"] for k in ("last", "frame", "forecast") if k in d}

    @torch.no_grad()
    def diag_params(self):
        """one line: the cross-row biases (does mixing open?), the frame weights, the level gain, the template."""
        net = self.net
        xb = [float(v.mean()) for v in net.enc_x] + [float(net.dec_x.mean())]
        msg = f"params | cross-row bias (encoder, decoder) {[round(v, 2) for v in xb]}"
        if self.normed:
            msg += f" | alpha_m {float(self.alpha_m.mean()):.3f} alpha_s {float(self.alpha_s.mean()):.3f}"
            if self.lsa:
                if self.lsa_gate_on:
                    msg += f" | gamma {float(self.lsa_gamma.clamp(min=0).mean()):.3f}"
                if hasattr(self, "lsa_ueta"):  # v627 F3: the sigma shrinkage of the learned level change
                    msg += f" eta {float(self.lsa_ueta.clamp(min=0).mean()):.3f}"
                if hasattr(self, "lsa_lvC"):  # v627 R1: the closed-form odd level term
                    msg += f" |C_lvl| {float(self.lsa_lvC.abs().mean()):.4f}"
                if hasattr(self, "qpred_aff"):  # v627 F1: the size of the affine level weights
                    msg += f" |w_aff| {float(self.qpred_aff.abs().mean()):.4f}"
                if hasattr(self, "lsa_vlam"):  # v625 revision: the gate weight of v per variable
                    msg += f" lambda_v {[round(float(v), 3) for v in self.lsa_vlam.clamp(-1, 1)]}"
                if getattr(self, "lsa_sync", False):  # v622: the calibrated gains, mean over variables per lead bin
                    rho = calib_gains(self.lsa_mom).mean(0)
                    msg += (f" | rho_q {[round(float(v), 2) for v in rho[:, 0]]} rho_z "
                            f"{[round(float(v), 2) for v in rho[:, 1]]}")
                if self.lsa_level == "decay":
                    msg += (f" | T median {float(torch.exp(self.lsa_logT).median()):.0f} c median "
                            f"{float(torch.exp(self.lsa_logc).median()):.3g}")
            elif self.d_bound > 0:
                msg += f" | T_delta {float(self.delta_T()):.1f}"
            if getattr(self, "shrink_on", False):
                tg = self.lead_T()
                msg += f" | T_g min / mean {float(tg.min()):.0f} / {float(tg.mean()):.0f}"
        if self.krig:
            msg += f" | krig |theta| {float(self.krig_theta.abs().mean()):.3f}"
            if self.krig_scale:
                msg += f" k {float(torch.exp(self.krig_logk)):.1f} eta {float(self.krig_eta.mean()):.3f}"
        if net.copy:
            msg += f" | copy gate {[round(float(v), 3) for v in net.copy_gate]}"
        if self.mix_on:
            msg += (f" | level mix beta {float(self.mix_beta.clamp(0, 1).mean()):.2f} T_m "
                    f"{float(torch.exp(self.log_tm).mean()):.0f}")
        if self.ext:
            msg += f" | kappa {float(torch.sigmoid(self.kappa_logit).mean()):.3f}"
        if self.template_active():
            msg += f" | template {self.periods.tolist()} gamma {[round(float(v), 3) for v in self.gamma.mean(0)]}"
            if self.amp_win:
                msg += f" T_a {[round(float(v)) for v in torch.exp(self.log_ta)]}"
        return msg

    # ----------------------------------------------------------------------------------------------- optimizer
    def optim_groups(self, lr, weight_decay=0.0, closed_form_mult=1.0):
        """the closed-form weights (alpha, kappa, gamma, the copy gate / prior) at lr x closed_form_mult; the
        matrices (weight_decay); biases / norms / embeddings (no decay)."""
        cf = {id(p) for p in (getattr(self, "alpha_m", None), getattr(self, "alpha_s", None), self.kappa_logit,
                              getattr(self, "gamma", None), getattr(self, "log_td", None),
                              getattr(self, "log_ta", None), getattr(self, "mix_beta", None),
                              getattr(self, "log_tm", None), getattr(self, "log_tg", None),
                              getattr(self.net, "copy_gate", None), getattr(self.net, "copy_kappa", None),
                              getattr(self, "krig_theta", None), getattr(self, "krig_logk", None),
                              getattr(self, "krig_eta", None), getattr(self, "lsa_gamma", None),
                              getattr(self, "lsa_logT", None), getattr(self, "lsa_logc", None),
                              getattr(self, "lsa_vlam", None), getattr(self, "lsa_ueta", None),
                              getattr(self, "lsa_lvC", None), getattr(self, "lsa_sgC", None),
                              getattr(self, "lsa_mixT", None), getattr(self, "lsa_sigm", None),
                              getattr(self, "lsa_ceta", None), getattr(self, "lsa_kb", None), getattr(self, "lsa_logTb", None))
              if p is not None}  # C-1: the copy gate / prior are O(1) numbers (a zero-started scalar at lr 1e-4 opens too slowly)
        g = {k: [] for k in ("closed_form", "network", "network_nodecay")}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in cf:
                g["closed_form"].append(p)
            else:
                g["network_nodecay" if p.dim() < 2 or n.endswith(("spatial", "emb", "_x", "T_init", "group_logit")) else
                  "network"].append(p)
        cfg = {"closed_form": (lr * closed_form_mult, 0.0), "network": (lr, weight_decay), "network_nodecay": (lr, 0.0)}
        return [{"params": v, "lr": cfg[k][0], "weight_decay": cfg[k][1], "name": k} for k, v in g.items() if v]

    def param_split(self):
        net = self.net
        cnt = lambda ms: sum(p.numel() for m in ms if m is not None for p in (m.parameters() if isinstance(m, nn.Module) else [m]))  # noqa: E731
        emb = [net.emb] + ([net.stat_ln, net.stat_tok, net.stat_type] if net.n_stat_tok else []) + \
            ([net.phase] if net.phase is not None else []) + ([net.seg_tok, net.seg_type] if net.n_seg_in else [])
        parts = {"embedding": cnt(emb), "encoder": cnt([net.enc, net.enc_x, net.rel]),
                 "decoder": cnt(([net.stage_ln, net.stage_ffn] if net.stage_in else []) + [net.stage_emb, net.q_t, net.q_v, net.cross, net.dec_x,
                                 net.post_ln, net.post_ffn] + ([net.q_stat] if net.q_stat is not None else [])
                                + ([net.self_attn] + ([] if net.self_row else [net.self_x]) if net.dec_self else [])),
                 f"heads ({net.n_bins} lead bins)": cnt([net.T_init, net.bin_ln, net.bin_ffn, net.bin_out_ln,
                                                         net.band_W if net.band else net.bin_W, net.mod]
                                                        + ([net.copy_ln_q, net.copy_ln_k, net.copy_q, net.copy_k,
                                                            net.copy_rel, net.copy_gate, net.copy_kappa] if net.copy else [])),
                 "linear path": cnt([net.lin] + ([net.lin_down] if net.lin_down is not None else [])),
                 "predictor": (cnt([p for p in (getattr(self, "qpred", None), getattr(self, "lsa_uvnet", None), getattr(self, "qpred_aff", None),
                                                                getattr(self, "qpred_aff_b", None),
                                                                getattr(self, "lsa_lvC", None),
                                                                getattr(self, "lsa_sgC", None)) if p is not None])
                               if self.lsa else cnt([net.fut_own, net.fut_ln, net.fut_W])
                               if net.stat_stage else cnt([self.pred])) if self.normed else 0,
                 "plug-in normaliser": cnt([self.plug]) if self.plug is not None else 0,
                 "kriging frame": cnt([p for p in (getattr(self, "krig_theta", None), getattr(self, "krig_logk", None),
                                                   getattr(self, "krig_eta", None)) if p is not None])}
        return parts

    def print_trainable_parameters(self):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Trainable params: {total:,} (" + ", ".join(f"{k} {v:,}" for k, v in self.param_split().items()) + ")")
