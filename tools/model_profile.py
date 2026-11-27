"""
One efficiency protocol for the proposed model (tools/isac_ew_6g/train_mtl.py) and the baselines (main_baseline_ts.py),
so their numbers are comparable (test/baselines.md section 4):

  params             trainable parameters
  FLOPs / sample     fvcore at batch 1 (fvcore counts one multiply-add as one flop; ops it cannot count, e.g. torch.fft,
                     are listed in flops_unsupported -- FFT-based models are undercounted, report the list with them)
  latency            eval mode, no_grad, `warmup` untimed calls, then the median of `iters` timed calls with
                     torch.cuda.synchronize() around each (CUDA kernels are asynchronous), at batch 1 and batch 64
  peak memory        torch.cuda.max_memory_allocated during the batch-64 calls (CUDA only)

Same scenario on both sides (PROFILE): the inputs are the FIRST 64 SAMPLES OF THE TEST SPLIT, in order
(first_samples; the split is shared, so both sides profile the same records -- data-dependent models such as TimesNet's
top-k periods see the same data), batch 1 = the first sample, batch 64 = all 64; the model is the one being tested
(best validation checkpoint), on the run's device, with the run's seq_len / pred_len / channels (recorded).
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn


PROFILE = dict(batch_sizes=(1, 64), iters=50, warmup=10)  # used by main_baseline_ts.py and train_mtl.py


def first_samples(dataset, n=64):
    """The first n samples of a dataset collated into one batch (same records for every model)."""
    from torch.utils.data import default_collate
    return default_collate([dataset[i] for i in range(min(n, len(dataset)))])


def resize_batch(obj, B, B0):
    """Cut / tile every tensor with first dimension B0 to B (recursively through tuples, lists, dicts)."""
    if torch.is_tensor(obj):
        if obj.dim() == 0 or obj.shape[0] != B0:
            return obj
        reps = -(-B // B0)
        return obj.repeat(reps, *([1] * (obj.dim() - 1)))[:B] if B > B0 else obj[:B]
    if isinstance(obj, dict):
        return {k: resize_batch(v, B, B0) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(resize_batch(v, B, B0) for v in obj)
    return obj


class _Call(nn.Module):
    def __init__(self, model, forward):
        super().__init__()
        self.model, self.fwd = model, forward

    def forward(self, *inputs):
        out = self.fwd(self.model, *inputs)
        return out[0] if isinstance(out, (tuple, list)) else out


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def profile_model(model, inputs, forward=None, batch_sizes=PROFILE["batch_sizes"], iters=PROFILE["iters"],
                  warmup=PROFILE["warmup"], device=None):
    """inputs: a tuple of positional arguments of `forward(model, *inputs)` taken from a real batch (any batch size);
    forward: default model(*inputs). Returns a dict (see module docstring)."""
    forward = forward or (lambda m, *a: m(*a))
    device = torch.device(device) if device is not None else next(model.parameters()).device
    B0 = next(t.shape[0] for t in _tensors(inputs) if t.dim() > 0)
    was_training = model.training
    model.eval()
    stats = {"params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
             "params_M": round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 4)}
    try:
        from fvcore.nn import FlopCountAnalysis
        fa = FlopCountAnalysis(_Call(model, forward), tuple(resize_batch(inputs, 1, B0)))
        fa.unsupported_ops_warnings(False)
        fa.uncalled_modules_warnings(False)
        stats["flops_per_sample_M"] = round(fa.total() / 1e6, 3)
        stats["flops_unsupported"] = sorted(fa.unsupported_ops().keys())
    except Exception as e:  # noqa: BLE001  (tracing failures must not lose the run)
        stats["flops_per_sample_M"], stats["flops_error"] = None, f"{type(e).__name__}: {e}"[:300]
    for B in batch_sizes:
        x = resize_batch(inputs, B, B0)
        for _ in range(warmup):
            forward(model, *x)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for _ in range(iters):
            _sync(device)
            t0 = time.perf_counter()
            forward(model, *x)
            _sync(device)
            times.append(time.perf_counter() - t0)
        stats[f"latency_ms_b{B}"] = round(float(np.median(times)) * 1e3, 3)
        if device.type == "cuda":
            stats[f"peak_mem_MB_b{B}"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
    stats["device"] = str(torch.cuda.get_device_name(device) if device.type == "cuda" else device)
    stats["protocol"] = f"no_grad eval, warmup {warmup}, median of {iters}, cuda-synchronized; FLOPs fvcore @ B=1"
    model.train(was_training)
    return stats


def _tensors(obj):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _tensors(v)


def save_json(path, record):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, default=str)
