"""Running forecasting metrics of the training loop (tools/train.py): MSE and MAE between the forecast output
others["pred_fc"] and the target others["label_fc"] (falling back to the model output and the labels), accumulated over
all elements of an epoch. The model selection uses the keys listed in the model config (val_metrics: [MAE])."""
import torch


class ForecastMetrics:
    def __init__(self, names=("MSE", "MAE")):
        self.names = [n.upper() for n in (names or ("MSE", "MAE"))]
        self.reset()

    def reset(self):
        self.se, self.ae, self.n = 0.0, 0.0, 0

    @torch.no_grad()
    def update(self, output, labels, others=None):
        others = others or {}
        pred, target = others.get("pred_fc"), others.get("label_fc")
        if pred is None or target is None:
            pred, target = output, labels
        err = (pred - target).float()
        self.se += float(err.pow(2).sum())
        self.ae += float(err.abs().sum())
        self.n += err.numel()

    def average(self):
        n = max(self.n, 1)
        values = {"MSE": self.se / n, "MAE": self.ae / n}
        return {k: values[k] for k in self.names if k in values}
