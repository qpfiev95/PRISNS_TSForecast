"""
Training / evaluation of TSv4 on the long-term forecasting benchmarks (data/ts_loader.py) and the EW datasets
(data/pri_loader.py: the same data / label batches), called by main_v3.py
--task mtl. Model selection on the validation loss (or cfg_model.val_metrics); at every new best validation epoch the
TEST split is evaluated (test_at_best_val: the published long-term forecasting protocol) and profiled.
"""
import os
import time

import torch

from utils.misc import update_learning_rate, plot_learning_curves, plot_seq


class ProdigyScheduleFree(torch.optim.Optimizer):
    """Learning-rate-free AdamW: Prodigy (Mishchenko & Defazio, ICML 2024) estimates the step size d from the
    distance travelled (d = max(d, sum beta3^i <g_i, x0 - x_i> / ||s||_1), d0 = 1e-6, grows only), ONE estimate
    per parameter group (a group of log-scale closed-form parameters and a network have different scales), inside
    schedule-free AdamW (Defazio et al., NeurIPS 2024: no lr schedule; the gradient is taken at the interpolation
    y of the base iterate z and the average x, x = the weights to evaluate). Group lr = a multiplier of d (1 = the
    estimate). prodigy False: fixed lr (schedule-free AdamW); schedule_free False: Prodigy Adam(W).
    Call train() before the training steps and eval() before validation / saving (the weights become x)."""

    def __init__(self, params, lr=1.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, warmup_steps=0,
                 prodigy=True, schedule_free=True, d0=1e-6):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        self.prodigy, self.sf, self.warmup = prodigy, schedule_free, int(warmup_steps)
        self.k, self.d0 = 0, d0
        for g in self.param_groups:
            g["d"], g["d_num"] = (d0 if prodigy else 1.0), 0.0
        self.train_mode = True
        self.no_schedule = True  # train_mtl: no step decay of the lr

    @torch.no_grad()
    def _swap(self, to_eval):
        if not self.sf or self.train_mode != to_eval:
            return
        for g in self.param_groups:
            b1 = g["betas"][0]
            for p in g["params"]:
                st = self.state.get(p)
                if st and "z" in st:  # eval: x = (y - (1 - b1) z) / b1;  train: y = (1 - b1) z + b1 x
                    p.lerp_(st["z"], (1 - 1 / b1) if to_eval else (1 - b1))
        self.train_mode = not to_eval

    def eval(self):
        self._swap(True)

    def train(self):
        self._swap(False)

    @torch.no_grad()
    def step(self, closure=None):
        assert self.train_mode, "ProdigyScheduleFree: call train() before the training steps"
        k = self.k
        sched = min(1.0, (k + 1) / self.warmup) if self.warmup > 0 else 1.0
        if self.prodigy:
            for g in self.param_groups:
                beta3 = g["betas"][1] ** 0.5
                d = g["d"]
                num, den = None, None
                dlr = d * g["lr"] * sched
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    st = self.state[p]
                    if "x0" not in st:
                        st["x0"], st["s"] = p.detach().clone(), torch.zeros_like(p)
                    base = st.get("z", p)
                    t = (d / self.d0) * dlr * torch.dot(p.grad.flatten(), (st["x0"] - base).flatten())
                    st["s"].mul_(beta3).add_(p.grad, alpha=(d / self.d0) * dlr)
                    a = st["s"].abs().sum()
                    num, den = (t, a) if num is None else (num + t, den + a)
                if num is not None:
                    g["d_num"] = beta3 * g["d_num"] + float(num)
                    dn = float(den)
                    if dn > 0:
                        g["d"] = max(d, g["d_num"] / dn)
        for g in self.param_groups:
            b1, b2 = g["betas"]
            bc2 = 1 - b2 ** (k + 1)
            lr = g["d"] * g["lr"] * sched
            wd = g["weight_decay"]
            if self.sf:
                lr_t = lr * bc2 ** 0.5
                g["lr_max"] = lr_max = max(lr_t, g.get("lr_max", 0.0))
                g["weight_sum"] = g.get("weight_sum", 0.0) + lr_max ** 2
                ckp1 = lr_max ** 2 / g["weight_sum"] if g["weight_sum"] > 0 else 0.0
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "v" not in st:
                    st["v"] = torch.zeros_like(p)
                    if self.sf:
                        st["z"] = p.detach().clone()
                    else:
                        st["m"] = torch.zeros_like(p)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                if self.sf:
                    gn = p.grad / (st["v"].sqrt() + g["eps"])
                    if wd:
                        gn = gn + wd * p
                    p.lerp_(st["z"], ckp1)
                    p.add_(gn, alpha=lr_t * (b1 * (1 - ckp1) - 1))
                    st["z"].sub_(gn, alpha=lr_t)
                else:
                    st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                    if wd:
                        p.mul_(1 - lr * wd)
                    p.addcdiv_(st["m"] / (1 - b1 ** (k + 1)), (st["v"] / bc2).sqrt().add_(g["eps"]), value=-lr)
        self.k += 1

    @property
    def d(self):
        """the step-size estimates of the groups (one per group)."""
        return [g["d"] for g in self.param_groups]


def build_optimizer(model, cfg_model, opt):
    """optimizer from the model config (else the CLI): optimizer adam (default, every other model: the old
    Adam(model.parameters(), lr = --update_lr)) | adamw | sf_adamw | prodigy | prodigy_sf; optimizer_lr (default
    --update_lr; prodigy*: 1 = the estimated step), weight_decay (the model's decayed group only),
    closed_form_lr_mult (models with optim_groups: the closed-form parameters' lr multiplier; prodigy*: a multiplier
    of that group's own estimate, 1 = none), opt_warmup_steps."""
    name = getattr(cfg_model, "optimizer", None) or getattr(opt, "optimizer", "adam") or "adam"
    lr = float(getattr(cfg_model, "optimizer_lr", None) or opt.update_lr)
    wd = float(getattr(cfg_model, "weight_decay", 0.0) or 0.0)
    mult = float(getattr(cfg_model, "closed_form_lr_mult", 1.0) or 1.0)
    groups = model.optim_groups(lr, wd, mult) if hasattr(model, "optim_groups") else None
    if name == "adam":
        return torch.optim.Adam(groups if groups is not None else model.parameters(), lr=lr)
    if groups is None:
        groups = [{"params": [p for p in model.parameters() if p.requires_grad], "weight_decay": wd}]
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    assert name in ("sf_adamw", "prodigy", "prodigy_sf"), f"optimizer {name}: adam | adamw | sf_adamw | prodigy | prodigy_sf"
    o = ProdigyScheduleFree(groups, lr=lr, weight_decay=wd, warmup_steps=int(getattr(cfg_model, "opt_warmup_steps", 0) or 0),
                            prodigy=name != "sf_adamw", schedule_free=name != "prodigy")
    print(f"[optimizer] {name}: lr {lr:g} (x d)" if o.prodigy else f"[optimizer] {name}: lr {lr:g}",
          [(g.get("name", "all"), g["lr"], g["weight_decay"]) for g in o.param_groups])
    return o


def opt_mode(optimizer, train):
    """schedule-free optimizers keep two weight sequences: training steps at y, evaluation / checkpoints at x."""
    f = getattr(optimizer, "train" if train else "eval", None)
    if callable(f):
        f()


def batch_inputs(batch, device, others):
    """A benchmark batch -> (data, labels, others): data_fc / label_fc, and the optional per-window inputs of the
    loader: t0 = row index of the window start (CSPN phase), ctx / ctx_mask = stat_context rows before the window."""
    data = batch["data"].to(device)
    labels = batch["label"].to(device)
    others["data_fc"], others["label_fc"] = data, labels
    for k in ("t0", "ctx", "ctx_mask"):
        others[k] = batch[k].to(device) if k in batch else None
    return data, labels, others


@torch.no_grad()
def evaluate_forecast(model, loader, device):
    """Benchmark evaluation (Time-Series-Library style): MSE / MAE of pred_fc vs label_fc over the whole split, in
    the dataset's (StandardScaler) space, every window counted (no drop_last)."""
    model.eval()
    se, ae, n = 0.0, 0.0, 0
    for batch in loader:
        x, _, others = batch_inputs(batch, device, {"inference": True, "lr_mode": "test", "epoch": None})
        _, others = model(x, others=others)
        err = others["pred_fc"] - others["label_fc"]
        se += err.pow(2).sum().item()
        ae += err.abs().sum().item()
        n += err.numel()
    return se / n, ae / n


def profile_forecast(model, test_dataset, device, store_dir, info=None):
    """Params / FLOPs / latency in the scenario shared with the baselines (tools/model_profile.PROFILE): the first 64
    test samples (same records as main_baseline_ts.py), batch 1 and 64, the model as tested (best validation so far),
    inputs built exactly as evaluate_forecast does. -> store_dir/model_stats.json (overwritten at every new best
    validation epoch: the final file is the best-validation model, as for the baselines)."""
    from tools.model_profile import first_samples, profile_model, save_json
    batch = first_samples(test_dataset)
    x, y, others = batch_inputs(batch, device, {"inference": True, "lr_mode": "test", "epoch": None})
    stats = profile_model(model, (x, others), forward=lambda m, d, o: m(d, others=dict(o))[1]["pred_fc"], device=device)
    stats.update(info or {}, profile_inputs=f"first {x.shape[0]} test samples", input_shape=list(x.shape[1:]),
                 output_shape=list(y.shape[1:]))
    save_json(f"{store_dir}/model_stats.json", stats)
    print(stats_line(stats))
    return stats


def stats_line(stats):
    """one readable line of a profile (the full dict, with the unsupported fvcore ops, is in model_stats.json)."""
    g = lambda k, u="": "n/a" if stats.get(k) is None else f"{stats[k]}{u}"  # noqa: E731
    return (f"Model stats: params {stats.get('params', 0):,} | FLOPs / sample {g('flops_per_sample_M', ' M')} | "
            f"latency b1 {g('latency_ms_b1', ' ms')}, b64 {g('latency_ms_b64', ' ms')} | peak memory b64 "
            f"{g('peak_mem_MB_b64', ' MB')} | {stats.get('device', '')}")


def test_at_best_val(model, test_loader, device, store_dir, cfg_model, cfg_data, epoch, opt=None, stats=None,
                     quiet=False):
    """Called at every new best validation epoch: the TEST-split MSE / MAE and the efficiency profile. Writes in
    store_dir (overwritten each time, so the final files describe the best-validation model):
      test_metrics.json   test MSE / MAE, epoch, lengths, data file
      model_stats.json    params, FLOPs / sample, latency b1 / b64, peak memory (tools/model_profile.py)
      metrics.json        both merged, the same layout as the baselines' runs_baseline/<run>/metrics.json
      results.txt         + one line per call (history)
    stats: a profile from an earlier call (params / FLOPs / latency do not change with the weights): reused, not
    measured or printed again. quiet: no TEST print (the caller prints it)."""
    from pathlib import Path
    from tools.model_profile import save_json
    test_mse, test_mae = evaluate_forecast(model, test_loader, device)
    if not quiet:
        print(f'TEST (best val so far, epoch {epoch}) || MSE: {test_mse:.4f} | MAE: {test_mae:.4f}')
    # EW (data_name pri): the data config's stem (pri, pri_transition, iq_2_pri, ...) names the dataset
    data_file = Path(str(getattr(cfg_data, "file_name", None) or getattr(opt, "cfg_data", None) or "")).stem
    rec = {"model": cfg_model.model_name, "data": cfg_data.data_name, "data_file": data_file,
           "task": getattr(cfg_data, "task", "benchmark"), "model_cfg": getattr(opt, "cfg_model", None),
           "data_cfg": getattr(opt, "cfg_data", None), "seq_len": cfg_model.seq_len, "pred_len": cfg_model.pred_len,
           "enc_in": cfg_model.input_channel, "best_val_epoch": epoch, "test_mse": float(test_mse),
           "test_mae": float(test_mae), "n_test": len(test_loader.dataset)}
    save_json(f'{store_dir}/test_metrics.json', rec)
    with open(f'{store_dir}/results.txt', 'a') as f:
        f.writelines(f'------------ TEST at best val (epoch {epoch}) ---------------: MSE {test_mse:.4f} | MAE {test_mae:.4f} \n')
    if stats is None:
        stats = profile_forecast(model, test_loader.dataset, device, store_dir,
                                 {"seq_len": cfg_model.seq_len, "pred_len": cfg_model.pred_len, "best_val_epoch": epoch})
    else:
        stats = {**stats, "best_val_epoch": epoch}
        save_json(f"{store_dir}/model_stats.json", stats)
    save_json(f'{store_dir}/metrics.json', {**rec, **stats})
    return rec, stats


def _fmt(d, skip=("MAE_se",)):
    """{name: value} -> 'name 0.1234 | ...' (the readable epoch lines)."""
    return " | ".join(f"{k} {float(v):.4f}" for k, v in (d or {}).items() if k not in skip)


def _add_parts(acc, others):
    """sum of the model's loss parts (others['model_loss_parts'], e.g. TSv5: final_mae, stage_mae, stat)."""
    for k, v in (others.get("model_loss_parts") or {}).items():
        acc[k] = acc.get(k, 0.0) + float(v)


def train(model, train_loader, val_loader, optimizer, criterion, store_dir="weights/checkpoints", opt=None,
          cfg_data=None, cfg_model=None, metrics=None, test_loader=None, holdout_loader=None):
    """Model selection: best val (cfg_model.val_metrics, else the loss). With cfg_model.selection two_period and a
    holdout_loader (model key train_holdout > 0), the selected value is the WORSE of the two relative MAEs
    max(MAE_holdout / MAE_holdout(start), MAE_val / MAE_val(start)) (TSv5 round 16: a gain must hold in both periods;
    the start = 1). cfg_model.early_stop_patience > 0: stop after that many epochs without a new selected best.
    cfg_model.selection_margin_se = k > 0 (TSv5 round 18): a new best must beat the current best by more than k x the
    standard error of the val MAE over the windows (val noise), so tiny val gains do not replace the start.
    Log: the model size and profile once at the start, then one block per epoch (train / val loss, metrics, loss
    parts, the model's diagnostics; on a new best the TEST MSE / MAE); model parameters and drift every
    cfg_model.diag_every (10) epochs."""
    if cfg_model.weight_dir != "None":
        print('Load the last checkpoint...')
        params = torch.load(cfg_model.weight_dir, weights_only=False)
        model.load_state_dict(params["weight"])
        init_epoch = params["epoch"] + 1
        update_learning_rate(optimizer=optimizer, lr=params["lr"])
        val_loss_list = params["val_losses"]
        train_loss_list = params["train_losses"]
        val_best = params["val_best"] or min(params["val_losses"])
    else:
        init_epoch = 0
        val_best = 0.0
        val_loss_list = []
        train_loss_list = []

    device = torch.device(opt.device)
    model = model.to(device)
    # closed-form warm start (TSv4 CSPN: data + t0 -> template / r_bar)
    if init_epoch == 0 and hasattr(model, "init_from_data"):
        model.init_from_data(train_loader)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    epoch_patience = 0
    with open(f'{store_dir}/results.txt', 'a') as f:
        f.writelines('-------------------- Model: {} ----------------------- \n'.format(cfg_model.model_name))
        f.writelines('-------------------- Data: {} ----------------------- \n'.format(cfg_data.data_name))
    # start gate (validate_start, default True): the start (epoch -1, before any training; e.g. a closed-form start)
    # is a candidate of the model selection, so a model that only overfits is reported at its start
    start_eval = init_epoch == 0 and bool(getattr(cfg_model, "validate_start", True))
    diag = hasattr(model, "diag_report")  # per-epoch diagnostics (logging only; TSv5)
    diag_every = int(getattr(cfg_model, "diag_every", 10) or 10)
    two_period = getattr(cfg_model, "selection", None) == "two_period" and holdout_loader is not None
    ref = {}
    prof = None  # the profile (measured once, at the first test)
    best = {}  # the selected epoch: val / test

    def periods(epoch_tag):
        """two-period selection value: max over [held-out train part, val] of MAE / MAE(start)."""
        mh = evaluate_forecast(model, holdout_loader, device)[1]
        mv = evaluate_forecast(model, val_loader, device)[1]
        if not ref:
            ref.update(h=mh, v=mv)
        sel = max(mh / max(ref["h"], 1e-12), mv / max(ref["v"], 1e-12))
        print(f"  selection | MAE held-out train {mh:.4f} | val {mv:.4f} | selected value (worse relative MAE) "
              f"{sel:.4f}")
        return sel

    def diag_text(tag):
        """the model's diagnostic MAEs (TSv5: last value, frame) of the pass just finished, as text."""
        if not diag:
            return ""
        d = model.diag_report(tag)
        model.diag_reset()
        return f" | MAE of last value {d['last']:.4f}" + (f", frame {d['frame']:.4f}" if "frame" in d else "") \
            if d else ""

    def test_line(epoch):
        nonlocal prof
        rec, prof = test_at_best_val(model, test_loader, device, store_dir, cfg_model, cfg_data, epoch, opt,
                                     stats=prof, quiet=True)
        return rec

    patience = int(getattr(cfg_model, "early_stop_patience", 0) or 0)
    since_best = 0
    margin_k = float(getattr(cfg_model, "selection_margin_se", 0) or 0)
    if start_eval:
        opt_mode(optimizer, False)
        if diag:
            model.diag_reset()
        if diag:
            model.diag_reset()
        _, val_best, start_metrics, start_parts = validate(model, val_loader, criterion, metrics, device, cfg_model,
                                                           -1, store_dir)
        if two_period:
            val_best = periods("start")
        line = f"Start (epoch -1, before training) | val {_fmt(start_metrics)}{diag_text('val (start)')}"
        if test_loader is not None:
            rec = test_line(-1)
            line += f"\n  test  | MSE {rec['test_mse']:.4f} | MAE {rec['test_mae']:.4f}"
            best.update(epoch=-1, val=val_best, mse=rec["test_mse"], mae=rec["test_mae"])
        print(line)
        if diag and hasattr(model, "diag_params"):
            print("  " + model.diag_params())
        os.makedirs(os.path.join(store_dir, 'checkpoints'), exist_ok=True)
        torch.save({'weight': model.state_dict(), 'epoch': -1, 'lr': optimizer.param_groups[-1]['lr'], 'val_accs': [],
                    'val_losses': [], 'train_losses': [], 'val_best': val_best}, f'{store_dir}/checkpoints/init.pt')
        with open(f'{store_dir}/results.txt', 'a') as f:
            f.writelines(f'------------ The start (epoch -1) ---------------: val {val_best} \n')
    opt_mode(optimizer, False)
    theta0 = [[p.detach().clone() for p in g["params"]] for g in optimizer.param_groups]  # drift of each group
    for epoch in range(init_epoch, init_epoch + opt.epochs):
        if diag:
            model.diag_reset()
        avg_train_loss = 0.0
        train_parts = {}
        start_time = time.time()
        lr_now = optimizer.param_groups[-1]['lr']
        log_every = int(getattr(cfg_model, "log_every", 200) or 0)  # a progress line every this many batches
        opt_mode(optimizer, True)
        # ------------------------------------------------- training -------------------------------------------------
        for batch_idx, batch in enumerate(train_loader):
            data, labels, others = batch_inputs(batch, device, {"inference": False})
            others["lr_mode"], others["epoch"] = "train", epoch
            model.train()
            optimizer.zero_grad()
            output, others = model(data, others=others)
            loss, loss_dict, add = criterion(output, labels, others=others)
            loss.backward()
            optimizer.step()
            avg_train_loss += loss.item()
            _add_parts(train_parts, others)
            if batch_idx == 0 and epoch == 0 and test_loader is None:  # with a test split: profile_forecast
                compute_model_stats(model, num_iterations=50, inputs=(data, others), device=device, store_dir=store_dir)
            metrics.update(output, labels, others)
            progress("train", epoch, batch_idx, len(train_loader), avg_train_loss, start_time, log_every)
        avg_train_loss /= (batch_idx + 1)
        train_parts = {k: v / (batch_idx + 1) for k, v in train_parts.items()}
        train_loss_list.append(avg_train_loss)
        t_train = time.time() - start_time
        # ------------------------------------------------- validation -----------------------------------------------
        avg_train_metrics = metrics.average()
        metrics.reset()
        opt_mode(optimizer, False)  # schedule-free: validate / save the averaged weights x
        train_diag = diag_text("train")
        avg_val_loss, avg_val, avg_val_metrics, val_parts = validate(model, val_loader, criterion, metrics, device,
                                                                     cfg_model, epoch, store_dir)
        val_diag = diag_text("val")
        if two_period:
            avg_val = periods(f"epoch {epoch}")
        epoch_patience += 1
        val_loss_list.append(avg_val_loss)
        se = avg_val_metrics.get("MAE_se") if isinstance(avg_val_metrics, dict) else None
        lines = [f"Epoch {epoch} | lr {lr_now:.2e} | {t_train:.1f} s",
                 f"  train | loss {avg_train_loss:.4f} | {_fmt(avg_train_metrics)}"
                 f"{' | ' + _fmt(train_parts) if train_parts else ''}{train_diag}",
                 f"  val   | loss {avg_val_loss:.4f} | {_fmt(avg_val_metrics)}{f' (SE {se:.4f})' if se else ''}"
                 f"{' | ' + _fmt(val_parts) if val_parts else ''}{val_diag}"]
        if hasattr(optimizer, "d"):
            lines.append("  optimizer step size estimates d = " + ", ".join(f"{v:.3e}" for v in optimizer.d))
        if diag and hasattr(model, "diag_params") and (epoch % diag_every == 0):
            with torch.no_grad():
                dr = []
                for g, p0 in zip(optimizer.param_groups, theta0):
                    dn = sum(float((p - q).pow(2).sum()) for p, q in zip(g["params"], p0)) ** 0.5
                    n0 = sum(float(q.pow(2).sum()) for q in p0) ** 0.5
                    dr.append(f"{g.get('name', 'all')} {dn / max(n0, 1e-12):.3f}")
            lines.append("  " + model.diag_params() + " | relative drift " + ", ".join(dr))
        # ------------------------------------------------- checkpoints ----------------------------------------------
        lr = optimizer.param_groups[-1]['lr']
        params = {'weight': model.state_dict(), 'epoch': epoch, 'lr': lr, 'val_accs': [],
                  'val_losses': val_loss_list, 'train_losses': train_loss_list, 'val_best': val_best}
        os.makedirs(os.path.join(store_dir, 'checkpoints'), exist_ok=True)
        torch.save(params, f'{store_dir}/checkpoints/last.pt')
        margin = margin_k * float(avg_val_metrics.get("MAE_se", 0.0)) if isinstance(avg_val_metrics, dict) else 0.0
        better = val_best - avg_val > margin
        improved = (epoch == 0 and not start_eval) or better
        if improved:
            note = f"best epoch {epoch} | val {avg_val:.4f}"
            note += f" (beats {val_best:.4f} by > {margin:.4f} = {margin_k} SE)" if margin_k > 0 and better else ""
            if test_loader is not None:
                rec = test_line(epoch)
                note += f" | TEST MSE {rec['test_mse']:.4f} | MAE {rec['test_mae']:.4f}"
                best.update(epoch=epoch, val=avg_val, mse=rec["test_mse"], mae=rec["test_mae"])
            lines.append(f"------------------ {note} ------------------")
        elif best:
            lines.append(f"  (best: epoch {best['epoch']}, val {best['val']:.4f}"
                         f"{'' if margin_k == 0 else f'; margin {margin:.4f}'})")
        if epoch == 0 and not start_eval:
            val_best = avg_val
            params["val_best"] = val_best
            torch.save(params, f'{store_dir}/checkpoints/init.pt')
        elif better:
            val_best = avg_val
            torch.save(params, f'{store_dir}/checkpoints/best_new.pt')
            with open(f'{store_dir}/results.txt', 'a') as f:
                f.writelines(f'------------ Save best weight ---------------: {val_best} \n')
                f.writelines(f'------------  Val Metrics ---------------: {avg_val_metrics} \n')
            epoch_patience = 0
        print("\n".join(lines))
        if not getattr(optimizer, "no_schedule", False):  # schedule-free / Prodigy: no step decay
            # the model yaml may carry its own step decay (lr_decay_every / lr_decay_rate; TSv6 v611), else main's
            epoch_patience = update_lr(optimizer, epoch, epochs_update_lr_schedule=opt.epochs_update_lr_schedule,
                                       epochs_update_lr=int(getattr(cfg_model, "lr_decay_every", None) or opt.epochs_update_lr),
                                       decay_rate=float(getattr(cfg_model, "lr_decay_rate", None) or opt.decay_rate),
                                       epoch_patience=epoch_patience,
                                       epoch_patience_update=opt.epochs_update_lr_patience)
        torch.cuda.empty_cache()
        with open(f'{store_dir}/results.txt', 'a') as f:
            f.writelines('Epoch: {} avg_train_Loss: {:.4f}, avg_val_loss: {:.4f} \n'.format(epoch, avg_train_loss, avg_val_loss))
        since_best = 0 if improved else since_best + 1
        if patience > 0 and since_best >= patience:
            print(f"Early stop: {patience} epochs without a new best (epoch {epoch})")
            break
    if best:
        print(f"================== selected: best epoch {best['epoch']} | val {best['val']:.4f}"
              + (f" | TEST MSE {best['mse']:.4f} | MAE {best['mae']:.4f}" if "mse" in best else "")
              + " ==================")
    plot_learning_curves(train_loss_list, val_loss_list, f"{store_dir}/loss_curves.png", "loss", "Loss Learning Curve")
    with open(f'{store_dir}/results.txt', 'a') as f:
        f.writelines(f"Val loss list: {val_loss_list} \n")
        f.writelines(f"Train loss list: {train_loss_list} \n")


def validate(model, val_loader, criterion, metrics, device, cfg_model, epoch, store_dir):
    """-> the average validation loss, the selection value (cfg_model.val_metrics, else the loss), the metrics, the
    average model loss parts."""
    avg_val_loss = 0.0
    parts = {}
    per = []  # per-window MAE (the val noise for the selection margin)
    log_every, t0 = int(getattr(cfg_model, "log_every", 200) or 0), time.time()
    for batch_idx, batch in enumerate(val_loader):
        data, labels, others = batch_inputs(batch, device, {"inference": True})
        with torch.no_grad():
            others["lr_mode"], others["epoch"] = "test", epoch
            model.eval()
            output, others = model(data, others=others)
            val_loss, val_loss_dict, add = criterion(output, labels, others=others)
            avg_val_loss += val_loss.item()
            _add_parts(parts, others)
            metrics.update(output, labels, others)
            if others.get("pred_fc") is not None and others.get("label_fc") is not None:
                per.append((others["pred_fc"] - others["label_fc"]).abs().flatten(1).mean(1).float().cpu())
            if batch_idx == 0 and epoch >= 0 and (epoch + 1) % 30 == 0:
                os.makedirs(os.path.join(store_dir, 'figs'), exist_ok=True)
                plot_seq(input_seq=others["data_fc"], pred_seq=others["pred_fc"], gt_seq=others["label_fc"],
                         save_path=f"{store_dir}/figs/pred_{epoch}.png")
        progress("val", epoch, batch_idx, len(val_loader), avg_val_loss, t0, log_every)
    avg_val_metrics = metrics.average()
    metrics.reset()
    if per and isinstance(avg_val_metrics, dict):
        e = torch.cat(per)
        avg_val_metrics["MAE_se"] = float(e.std() / max(len(e), 1) ** 0.5) if len(e) > 1 else 0.0
    avg_val_loss /= (batch_idx + 1)
    parts = {k: v / (batch_idx + 1) for k, v in parts.items()}
    if cfg_model.val_metrics is not None:
        avg_val = sum(avg_val_metrics[m] for m in cfg_model.val_metrics)
    else:
        avg_val = avg_val_loss
    return avg_val_loss, avg_val, avg_val_metrics, parts


def update_lr(optimizer, epoch, epochs_update_lr_schedule=None, epochs_update_lr=5, decay_rate=0.9, epoch_patience=0,
              epoch_patience_update=5):
    """Step decay: x decay_rate every epochs_update_lr epochs (or at the epochs in epochs_update_lr_schedule); with
    epoch_patience_update > 0, after that many epochs without a new best validation instead."""
    if epoch_patience_update == 0:
        if epochs_update_lr_schedule is not None:
            if (epoch + 1) in epochs_update_lr_schedule:
                decay_lr(optimizer, decay_rate)
        elif (epoch + 1) % epochs_update_lr == 0:
            decay_lr(optimizer, decay_rate)
    elif epoch_patience >= epoch_patience_update:
        decay_lr(optimizer, decay_rate)
        epoch_patience = epoch_patience - epoch_patience_update
    return epoch_patience


def decay_lr(optimizer, rate):
    """lr x rate in every parameter group; one log line (old -> new per group)."""
    out = []
    for g in optimizer.param_groups:
        old = g["lr"]
        g["lr"] = old * rate
        out.append(f"{g.get('name', 'all')} {old:.2e} -> {g['lr']:.2e}")
    print(f"  lr x{rate:g}: " + ", ".join(out))


def progress(tag, epoch, batch_idx, n_batches, loss_sum, t0, every):
    """one line every `every` batches (0 = off): the running mean loss of the epoch so far."""
    if every > 0 and (batch_idx + 1) % every == 0:
        print(f"  [{tag}] epoch {epoch} | batch {batch_idx + 1}/{n_batches} | loss {loss_sum / (batch_idx + 1):.4f} | "
              f"{time.time() - t0:.1f} s", flush=True)


def compute_model_stats(model, num_iterations=50, inputs=None, device=None, store_dir=None):
    """Params, FLOPs / sample, latency at batch 1 / 64, peak memory: tools/model_profile.py, the protocol shared with
    the baselines (main_baseline_ts.py) -- eval, no_grad, warm-up, cuda-synchronized median. inputs = (data, others) of
    a real batch (cut / tiled to batch 1 and 64). Writes model_stats.txt and model_stats.json in store_dir."""
    from tools.model_profile import profile_model, save_json
    device = torch.device(device) if device is not None else next(model.parameters()).device
    model = model.to(device)
    others = {k: v for k, v in inputs[1].items() if k not in ("epoch", "lr_mode")}
    others.update({"inference": True, "lr_mode": "test", "epoch": None})
    stats = profile_model(model, (inputs[0], others), forward=lambda m, d, o: m(d, others=dict(o))[1]["pred_fc"],
                          iters=num_iterations, device=device)
    print(stats_line(stats))
    if store_dir is not None:
        save_json(f"{store_dir}/model_stats.json", stats)
        with open(f'{store_dir}/model_stats.txt', 'a') as f:
            f.write("\n" + "\n".join(f"\t{k}: {v}" for k, v in stats.items()) + "\n")
    return stats
