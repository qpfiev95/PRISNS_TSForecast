import math

import torch
import torch.nn as nn


class MSE(nn.Module):
    def __init__(self, w_mse=1):
        super(MSE, self).__init__()
        self.w_mse = w_mse

    def forward(self, pred, gt):
        return self.w_mse * torch.mean(torch.square(pred - gt))


def scheduled_weight(value, epoch, default=1.0):
    """
    Loss-weight schedule. value: a number (constant) or [w_start, w_end, epoch_start, epoch_end(, mode)]:
    w_start up to epoch_start, w_end from epoch_end on, in between linear | cos (half-cosine) | step (w_start until
    epoch_end). Warm-up = w_start < w_end, warm-down = w_start > w_end. epoch None (no training context) -> w_end.
    """
    if value is None:
        value = default
    if not isinstance(value, (list, tuple)):
        return float(value)
    w0, w1, e0, e1 = (float(v) for v in value[:4])
    mode = value[4] if len(value) > 4 else "linear"
    assert mode in ("linear", "cos", "step"), f"unknown schedule mode {mode}"
    if epoch is None or epoch >= e1:
        return w1
    if epoch <= e0:
        return w0
    t = (epoch - e0) / max(e1 - e0, 1e-8)
    if mode == "cos":
        t = 0.5 - 0.5 * math.cos(math.pi * t)
    elif mode == "step":
        t = 0.0
    return w0 + (w1 - w0) * t


class MTLLoss(nn.Module):
    """
    Forecasting loss of TSv4. Every weight is a number or an epoch schedule (scheduled_weight), read with
    others["epoch"]:
      final_pred_loss_weight   loss_type (mse | mae | huber) of pred_fc vs label_fc; the stage loss uses the same
      freq_loss_weight         FreDF (Wang et al., ICLR 2025): mean |rFFT(pred_fc) - rFFT(label_fc)| (ortho, over the
                               horizon); 0 = off
      stage_loss_weight        per-stage error of pred_fc_stage vs the MSPR stage labels labels_fc_stage, combined with
                               stage_weights_mode uniform (1 / L) | static (the band share in frequency of every stage,
                               (w_l - w_{l-1}) / pi, the same for any H), times the coarse-to-fine curriculum
                               stage_curriculum_epochs = E (0 = off): stage 0 always on, stage l ramps in over epochs
                               [E (l-1) / L, E l / L]; the weights are renormalized to sum to 1
      norm_stat_loss_weight    TSv4 norm_stat_loss: the anchor of the CSPN statistic path (Theorem D.1)
    loss_type model: the model's own loss others["model_loss"] (TSv5: band partition + statistics, uncertainty-
    weighted), its parts others["model_loss_parts"]; nothing else is added
    """

    def __init__(self, configs=None):
        super(MTLLoss, self).__init__()
        self.configs = configs
        self.stage_weights_mode = getattr(configs, "stage_weights_mode", "uniform") if configs else "uniform"
        assert self.stage_weights_mode in ("uniform", "static"), \
            f"stage_weights_mode={self.stage_weights_mode}: uniform | static"
        self.stage_weights = None
        if configs is not None and self.stage_weights_mode == "static":
            from models.components.mspr import stage_bands
            cuts = stage_bands(configs)
            self.stage_weights = torch.tensor([b - a for a, b in zip([0.0] + cuts[:-1], cuts)]) / math.pi

    @staticmethod
    def err_fn(configs):
        # loss_type: mse (default) | mae (optimizes the reported MAE directly) | huber (delta 1, robust)
        kind = getattr(configs, "loss_type", "mse")
        assert kind in ("mse", "mae", "huber"), f"unknown loss_type={kind}"
        if kind == "mae":
            return torch.abs
        if kind == "huber":
            return lambda e: torch.where(e.abs() < 1.0, 0.5 * e * e, e.abs() - 0.5)
        return lambda e: e * e

    def weight(self, name, epoch, default):
        return scheduled_weight(getattr(self.configs, name, None), epoch, default)

    def curriculum(self, epoch, L):
        # coarse-to-fine stage curriculum multipliers (L,), 1 everywhere when off
        E = getattr(self.configs, "stage_curriculum_epochs", 0) or 0
        c = torch.ones(L)
        if E > 0 and epoch is not None:
            for l in range(1, L):
                c[l] = min(1.0, max(0.0, (epoch - E * (l - 1) / L) / (E / L)))
        return c

    def forward(self, pred, gt, others):
        add = {}
        epoch = others.get("epoch")
        if getattr(self.configs, "loss_type", None) == "model":  # the model computes its own loss (TSv5.loss)
            if "model_loss" in others:
                return others["model_loss"], dict(others.get("model_loss_parts", {}))
            return (others["pred_fc"] - others["label_fc"]).pow(2).mean(), add
        err = self.err_fn(self.configs)
        final_loss = err(others["pred_fc"] - others["label_fc"]).mean()
        total_loss = self.weight("final_pred_loss_weight", epoch, 2.0) * final_loss
        fw = self.weight("freq_loss_weight", epoch, 0.0)
        if fw > 0:
            spec = lambda t: torch.fft.rfft(t, dim=1, norm="ortho")
            freq_loss = (spec(others["pred_fc"]) - spec(others["label_fc"])).abs().mean()
            total_loss = total_loss + fw * freq_loss
            add["freq_loss"] = freq_loss
        sw = self.weight("stage_loss_weight", epoch, 0.5)
        if sw > 0 and others.get("pred_fc_stage") is not None and others.get("labels_fc_stage") is not None:
            per_stage = err(others["labels_fc_stage"] - others["pred_fc_stage"]).mean(dim=(0, 2, 3))
            L = per_stage.shape[0]
            w = self.stage_weights if self.stage_weights is not None else torch.full((L,), 1.0 / L)
            w = w.to(per_stage.device) * self.curriculum(epoch, L).to(per_stage.device)
            stage_loss = (per_stage * w / w.sum().clamp(min=1e-8)).sum()
            total_loss = total_loss + sw * stage_loss
            add["stage_loss"] = stage_loss
        if "norm_stat_loss" in others:
            total_loss = total_loss + self.weight("norm_stat_loss_weight", epoch, 1.0) * others["norm_stat_loss"]
            add["norm_stat_loss"] = others["norm_stat_loss"]
        return total_loss, add


class CombinedLoss(nn.Module):
    def __init__(self, loss_names, weights, configs=None):
        """Weighted sum of the losses in loss_names (mtl | mse)."""
        super(CombinedLoss, self).__init__()
        self.loss_names = loss_names
        self.weights = weights
        self.configs = configs
        loss_map = {"mse": MSE, "mtl": lambda: MTLLoss(configs=configs)}
        for name in loss_names:
            if name not in loss_map:
                raise ValueError(f"Loss function '{name}' is not recognized (mtl | mse).")
        self.loss_funcs = [loss_map[name]() for name in loss_names]

    def forward(self, outputs, targets=None, graph=None, others=None):
        total_loss = torch.tensor([0.0]).to(targets.device)
        loss_dict = {}
        add = {}
        for name, loss_func, weight in zip(self.loss_names, self.loss_funcs, self.weights):
            if name == "mse":
                loss = loss_func(outputs, targets)
            else:
                loss, add = loss_func(pred=outputs, gt=targets, others=others)
            loss_dict[name] = round(loss.item(), 8)
            total_loss += weight * loss
        return total_loss, loss_dict, add
