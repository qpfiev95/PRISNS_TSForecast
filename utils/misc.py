"""Small helpers of the training loop: seeding, learning-rate update and plots."""
import random

import numpy as np
import torch


def prepare_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def update_learning_rate(optimizer, lr):
    """set the learning rate of every parameter group (resumed training)."""
    for g in optimizer.param_groups:
        g["lr"] = lr


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_learning_curves(train_values, val_values, save_path, ylabel="loss", title="Learning curves"):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(train_values)), train_values, label="train")
    ax.plot(range(len(val_values)), val_values, label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


def plot_seq(input_seq, pred_seq, gt_seq, save_path, sample=0, variable=-1):
    """input, forecast and target of one sample and one variable (tensors of shape (B, L, C))."""
    plt = _plt()
    x = input_seq[sample, :, variable].detach().float().cpu().numpy()
    p = pred_seq[sample, :, variable].detach().float().cpu().numpy()
    y = gt_seq[sample, :, variable].detach().float().cpu().numpy()
    t_in, t_out = np.arange(len(x)), len(x) + np.arange(len(y))
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(t_in, x, color="0.4", label="input")
    ax.plot(t_out, y, color="k", label="target")
    ax.plot(t_out, p, color="tab:red", label="forecast")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
