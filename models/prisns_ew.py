"""
TSv6EW: TSv6 (v627 b3, TSv7.py, unchanged) on the EW datasets (data/pri_loader.py), the TSv6 counterpart of TSv5EW.py.
configs/models/ew/v6/v627/{b3, b3_iq2pri}.yaml, run/v6/run_v627_ew.sh.

IQ forecasting (task iq_forecast: pri, pri_transition_2048): the model, its forward, loss and training are TSv6's.
Only the closed-form start (init_from_data) is adapted, because an EW dataset is a set of INDEPENDENT records, not one
long series cut into windows (the batches carry no window start t0):
  - every record gets its own slot in a pseudo-series (TSv5EW._RecordSlots), separated from the next by an uncovered
    gap of S + max(H, template_max_period) rows (>= the longest lag the start measures: the period detection), so the
    masked statistics (channel std, the periods of the far-lead basis) only pair samples of the same record;
  - the LSA closed-form fits (v621 decay level T, c; v627 R1 ridge level term, R2 sigma start) run on these record
    windows as on the benchmark windows (the R1 cross-validation blocks = contiguous blocks of records);
  - at most init_records records (default 4000) are used.
The EW configs switch off what needs an absolute time axis shared by the records (as TSv5EW): template false (so no
window_profile either), phase_all false, period_refine false (epoch folding over records with unrelated phases).

IQ -> PRI (ew_task iq2pri; data task iq2pri): the PRI curve (pri_curve_len points on the IQ time axis,
record-normalised) is not a continuation of the IQ. The v627 input side is kept as is (the LSA segments, the
regime-shrunk RevIN frame of the input, the Q_in tokens as row statistics, the S2 segment tokens, the encoder / decoder
of v610-v611) and the map head of TSv5EW (reports/optimal_methods.md, section 9) replaces the forecasting output:
  - output tokens on the INPUT time axis: token j = output points [16 j, 16 j + 16) = input samples
    [16 j r, 16 (j + 1) r), r = S / H (MapNetwork.times); one lead bin (lead_bin_first > H);
  - one output channel: z = sum_c w_c z_c over the per-variable head outputs (w start 1 / C);
  - the output frame (closed form from the training targets, trained): level mu_y = the training median, scale
    sigma_y = the mean absolute deviation from it; F_s = mu_y + sigma_y z_s (the decoder owns the level of every
    16-point segment: detail_zero_mean false);
  - b: stage s = MSPR'_s(F_s), MSPR' with its cuts relative to the output length H; the labels MSPR'_s(y);
  - loss = MAE(F, y) + stage_loss_weight x mean_{s < L-1} MAE(Y_s, MSPR'_s(y));
  - off (they are statistics of a continuation of the input): the LSA output side (f_qpred, the level base, the
    affine level head, sigma / beta-NLL, the gate, the frame query, R1 / R2), the template, the copy head, the
    linear path. Their parameters are removed, so the parameter count is the map model's.
"""
import math

import torch
import torch.nn as nn

from models import prisns as TSv7
from models.components.records import _RecordSlots
from models.components.frame import MSPR, seriation
from models.components.net import Network

# the LSA output side (TSv7.Model.__init__, norm lsa): not used by the map head
_LSA_OUT = ("qpred_aff", "qpred_aff_b", "lsa_ueta", "lsa_lvC", "lsa_sgC", "lsa_gamma", "lsa_vlam", "lsa_logT",
            "lsa_logc", "lsa_mom")


class MapNetwork(Network):
    """v6's network with the output tokens on the input time axis (iq2pri): token j covers the output points
    [seg j, seg (j + 1)) = the input samples [seg j r, seg (j + 1) r), r = S / (J seg)."""

    def times(self, device, dtype, J):
        t_in, _ = super().times(device, dtype, J)
        r = self.S / float(J * self.seg)
        t_out = (self.seg * torch.arange(J, device=device, dtype=dtype) + self.seg / 2) * r - 0.5 - (self.S - 1)
        return t_in, t_out


class Model(TSv7.Model):
    def __init__(self, configs, cfg_data=None):
        super().__init__(configs, cfg_data)
        assert not self.tmpl_on and not self.phase_all, \
            "TSv6EW: template / phase_all need an absolute time shared by the records (set both false)"
        self.init_records = int(getattr(configs, "init_records", 4000))
        self.record_info["setting"] += "_ew"
        self.map = str(getattr(configs, "ew_task", "iq_forecast")) == "iq2pri"
        if not self.map:
            return
        net = self.net
        assert not self.krig and not getattr(self, "shrink_on", False) and not net.copy and not net.skip_len \
            and net.n_bins == 1, "iq2pri: krig, lead_shrink, copy_head, skip_len off and one lead bin"
        assert not net.stat_stage and not net.zero_mean, \
            "iq2pri: the decoder owns the output level (stats_stage false, detail_zero_mean false)"
        assert not (self.lsa and self.lsa_fq), "iq2pri: lsa_frame_query false (no future frame)"
        if net.stat_mode:  # c1 (lsa_cal_net dec): the statistics read-outs of the stage heads belong to the LSA output side (off)
            del net.st_W
            net.stat_mode, net.n_dec_stat = "", 0
        net.__class__ = MapNetwork  # the output tokens on the input time axis
        H = int(configs.pred_len)
        self.mspr_out = MSPR(H, int(getattr(configs, "mspr_stages", 5)),
                             str(getattr(configs, "mspr_transform", "dct")))  # cuts relative to H
        self.out_mix = nn.Parameter(torch.full((self.C,), 1.0 / self.C))  # per-variable outputs -> 1 channel
        self.out_mu = nn.Parameter(torch.zeros(()))  # init_from_data: the training median
        self.out_logsig = nn.Parameter(torch.zeros(()))  # init_from_data: log of the mean absolute deviation
        self.diag = False  # v6's diagnostics compare with the input's last value (not defined for a map)
        if self.lsa:  # the LSA output side is not used: drop its parameters
            self.qpred = nn.Module()
            for k in _LSA_OUT:
                if hasattr(self, k):
                    delattr(self, k)
        self.record_info.update(task="iq2pri", tokens_out=net.rows * math.ceil(H / net.seg))

    def optim_groups(self, lr, weight_decay=0.0, closed_form_mult=1.0):
        groups = super().optim_groups(lr, weight_decay, closed_form_mult)
        if not self.map:
            return groups
        own = [self.out_mu, self.out_logsig]
        cf = {id(p) for p in own}  # the output frame: O(1) closed-form numbers
        for g in groups:
            g["params"] = [p for p in g["params"] if id(p) not in cf]
        cfg = next((g for g in groups if g["name"] == "closed_form"), None)
        if cfg is None:
            cfg = {"params": [], "lr": lr * closed_form_mult, "weight_decay": 0.0, "name": "closed_form"}
            groups.insert(0, cfg)
        cfg["params"] += own
        return [g for g in groups if g["params"]]

    def param_split(self):
        parts = super().param_split()
        if self.map:
            parts["output frame + mix"] = self.out_mix.numel() + 2
        return parts

    @torch.no_grad()
    def diag_params(self):
        if not self.map:
            return super().diag_params()
        net = self.net
        xb = [float(v.mean()) for v in net.enc_x] + [float(net.dec_x.mean())]
        msg = f"params | cross-row bias (encoder, decoder) {[round(v, 2) for v in xb]}"
        if self.normed:
            msg += f" | alpha_m {float(self.alpha_m.mean()):.3f} alpha_s {float(self.alpha_s.mean()):.3f}"
        return (msg + f" | output frame mu {float(self.out_mu):.4f} sigma {float(torch.exp(self.out_logsig)):.4f}"
                f" mix {[round(float(v), 3) for v in self.out_mix]}")

    # ------------------------------------------------------------------------------------------------ iq2pri
    def forward(self, input, others=None):
        if not self.map:
            return super().forward(input, others)
        if others is None:
            others = {}
        x = others.setdefault("data_fc", input)
        B, S, C = x.shape
        y = others.get("label_fc")
        H = y.shape[1] if y is not None else int(self.configs.pred_len)
        u = x[:, :, self.perm].permute(0, 2, 1).reshape(B * C, S)
        a = self.analyse_input(u, B)
        zs, _, _, _ = self.net(a["xp"], a.get("tok_feats"), a.get("stage_feats"), B, H, a.get("row_stats"), None,
                               None, None, a.get("seg_feats"), None)
        w = self.out_mix[self.perm]  # rank order, as the rows
        sig_y = torch.exp(self.out_logsig)
        full = [self.out_mu + sig_y * (z.view(B, C, H) * w.view(1, C, 1)).sum(1) for z in zs]  # B x H per stage
        preds = [self.mspr_out.view(f, s) for s, f in enumerate(full)] if self.mspr_on else full
        others["pred_fc"] = preds[-1][:, :, None]
        others["pred_fc_stages"] = [p[:, :, None] for p in preds]
        if y is not None:
            others["model_loss"], others["model_loss_parts"] = self.map_loss(preds, y[:, :, 0])
        return others["pred_fc"], others

    def map_loss(self, preds, yr):
        lf = (preds[-1] - yr).abs().mean()
        parts = {"final_mae": float(lf)}
        total = lf
        if self.stage_w > 0:  # b: the MSPR' versions of the target
            V = self.mspr_out.views(yr)
            n = len(preds) - 1
            ls = sum((preds[s] - V[s]).abs().mean() for s in range(n)) / n
            total = total + self.stage_w * ls
            parts["stage_mae"] = float(ls)
        return total, parts

    # --------------------------------------------------------------------------------------- closed-form start
    @torch.no_grad()
    def init_map(self, loader):
        """iq2pri closed-form start: channel std and seriation from the input records; the output frame from the
        training targets (median, mean absolute deviation)."""
        n = self.init_records
        X, Y = [], []
        for b in _RecordSlots(loader, 1, n):
            X.append(b["data"].float())
            Y.append(b["label"][..., 0].float())
        dev = self.chan_std.device
        X, Y = torch.cat(X)[:n].to(dev), torch.cat(Y)[:n].to(dev)
        self.chan_std.copy_(X.reshape(-1, self.C).std(0).clamp(min=1e-6))
        self.chan_mean.copy_(X.reshape(-1, self.C).mean(0))
        self.perm.copy_(seriation(X.reshape(-1, self.C)))
        self.net.set_periods([])
        med = Y.median()
        mad = (Y - med).abs().mean().clamp(min=1e-6)
        self.out_mu.data.fill_(float(med))
        self.out_logsig.data.fill_(math.log(float(mad)))
        net = self.net
        msg = [f"[TSv7EW] iq2pri setting {self.record_info['setting']} (norm {self.norm}): {len(X)} training records, "
               f"input {X.shape[1]} x {self.C} -> PRI curve {Y.shape[1]}",
               f"[TSv7EW] output frame: median {float(med):.4f}, mean absolute deviation {float(mad):.4f} | train MAE of "
               f"a constant: median {float(mad):.4f}, mean {float((Y - Y.mean()).abs().mean()):.4f} (the start = the median)",
               f"[TSv7EW] tokens: input {net.rows} row(s) x {net.n_in} patches"
               f"{f' + {net.n_seg_in} segment tokens' if net.n_seg_in else ''}"
               f"{f' + {net.n_stat_tok} statistics token' if net.n_stat_tok else ''} per row; output {net.rows} x "
               f"{math.ceil(Y.shape[1] / net.seg)} tokens of {net.seg} points on the input time axis"]
        if self.lsa:
            B = len(X)
            u = X[:, :, self.perm].permute(0, 2, 1).reshape(B * self.C, -1)
            _, M, q = self.lsa_segments(u, self.floor * self.rows(self.chan_std, B))
            msg.append(f"[TSv7EW] LSA input segments: M mean {float(M.float().mean()):.2f}, M = 1 in "
                       f"{float((M == 1).float().mean()) * 100:.0f}% of rows, last segment {float(q['n'][:, 0].mean()):.1f}"
                       f" steps (the input frame only; the LSA output side is off)")
        if self.mspr_on:
            cuts = [round(2 * math.pi / float(c), 1) for c in self.mspr_out.cuts[:-1]]
            msg.append(f"[TSv7EW] output MSPR cut periods {cuts} points")
        print("\n".join(msg))

    @torch.no_grad()
    def init_from_data(self, loader, max_windows=20000, max_rows=24000):
        if self.map:
            return self.init_map(loader)
        b = next(iter(loader))
        S, H = b["data"].shape[1], b["label"].shape[1]
        gap = S + max(H, self.p_max)  # >= the longest lag measured (period detection): no pair spans 2 records
        n = min(self.init_records, max_windows)
        super().init_from_data(_RecordSlots(loader, S + H + gap, n), max_windows=n, max_rows=max_rows)
        print(f"[TSv7EW] closed-form start on <= {n} independent records (slot stride {S + H + gap}, gap {gap})")
