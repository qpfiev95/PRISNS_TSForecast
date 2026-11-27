"""EW datasets: independent records laid out as slots of one pseudo-series for the closed-form start of the model
(models/prisns_ew.py, init_from_data)."""
import torch


class _RecordSlots:
    """a training loader whose batches get t0 = record slot x stride (records laid out with uncovered gaps)."""

    def __init__(self, loader, stride, n_max):
        self.loader, self.stride, self.n_max = loader, stride, n_max

    def __iter__(self):
        n = 0
        for b in self.loader:
            k = len(b["data"])
            if n >= self.n_max:
                return
            b = dict(b)
            b["t0"] = (n + torch.arange(k)) * self.stride
            n += k
            yield b
