import argparse
import csv
import math
import os
import sys
import time
import getpass
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from optimizers import Muon, HTMuon
from xsam import XSAM, enable_running_stats, disable_running_stats

SEED = 42
BATCH_SIZE = 256
EPOCHS = 200
NUM_CLASSES = 100
TARGET_ACC = 70.0
CHECKPOINT_FREQ = 10
BATCH_LOG_FREQ = 50
SPECTRAL_FREQ = 5

CIFAR_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR_STD = (0.2675, 0.2565, 0.2761)

ADAMW_LR = 1e-3
ADAMW_WD = 0.01
MUON_LR_HIDDEN = 0.02
MUON_LR_SCALAR = 1e-3
MUON_WD = 0.01
MUON_MOMENTUM = 0.95
XSAM_RHO = 0.15
XSAM_RHO_MAX = 0.30
XSAM_STEPS = 1
XSAM_ALPHA = 1.0
XSAM_ALPHA_MAX = 2.0
XSAM_ALPHA_DELTA = 0.1
XSAM_IS_DYNAMIC = True
HTMUON_P = 0.125

EPOCH_COLS = [
    "epoch", "train_loss", "val_loss", "train_acc", "val_acc",
    "lr", "grad_norm", "update_norm", "sharpness", "gap",
    "elapsed_seconds", "spectral_top_sv", "spectral_trace_norm",
]
BATCH_COLS = ["epoch", "batch", "loss", "grad_norm", "lr"]


def seed_everything(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fmt_eta(seconds: float) -> str:
    if seconds < 0 or math.isnan(seconds):
        return "--:--"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def fmt_time(seconds: float) -> str:
    return fmt_eta(seconds)


def print_run_banner(run_name: str, run_idx: int, total_runs: int,
                     n_epochs: int, device, resume_epoch: int = 1):
    labels = {
        "adamw": "AdamW (baseline)",
        "muon": "Muon",
        "muon_xsam": "Muon + XSAM",
        "htmuon_xsam": "HTMuon + XSAM  <- frontier",
    }
    title = labels.get(run_name, run_name)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    resume_note = f", resuming from epoch {resume_epoch}" if resume_epoch > 1 else ""
    print(f"\nRun {run_idx}/{total_runs}: {title}")
    print(f"{n_epochs} epochs{resume_note}, batch {BATCH_SIZE}, seed {SEED}, {gpu_name}")
    print()
    print(f"{'Ep':>4}  {'TrLoss':>8} {'TrAcc':>7}  "
          f"{'VaLoss':>8} {'VaAcc':>7}  "
          f"{'Gap':>7}  {'GradN':>7}  {'Sharp':>7}  "
          f"{'LR':>9}  {'EpT':>6}  {'ETA':>9}")


def print_epoch_line(epoch, n_epochs, tr_loss, tr_acc, va_loss, va_acc,
                     gap, avg_gn, avg_sharp, lr_now, ep_t, elapsed, is_best):
    remaining = n_epochs - epoch
    avg_sec_per_ep = elapsed / max(epoch, 1)
    eta_sec = remaining * avg_sec_per_ep
    best_marker = " ★" if is_best else "  "
    print(
        f"{epoch:4d}  "
        f"{tr_loss:8.4f} {tr_acc:6.2f}%  "
        f"{va_loss:8.4f} {va_acc:6.2f}%  "
        f"{gap:+7.4f}  "
        f"{avg_gn:7.4f}  "
        f"{avg_sharp:7.4f}  "
        f"{lr_now:9.6f}  "
        f"{ep_t:5.1f}s  "
        f"{fmt_eta(eta_sec):>9}"
        f"{best_marker}",
        flush=True,
    )


def print_run_summary(run_name, n_epochs, best_val_acc, time_to_target,
                      elapsed_total, epoch_log, batch_log):
    ttgt = f"{time_to_target:.1f}s" if time_to_target else "DNF"
    print(f"\nRun complete: {run_name}")
    print(f"Best val acc: {best_val_acc:.2f}%")
    print(f"Time to {TARGET_ACC:.0f}%: {ttgt}")
    print(f"Total time: {fmt_time(elapsed_total)}")
    print(f"Epoch log: {epoch_log}")
    print(f"Batch log: {batch_log}")


import json as _json

STATE_FILE = "logs/state.json"


def init_state(runs: list):
    os.makedirs("logs", exist_ok=True)
    state = {}
    if os.path.exists(STATE_FILE):
        try:
            state = _json.load(open(STATE_FILE))
        except Exception:
            state = {}
    for r in runs:
        state.setdefault(r, {"status": "pending", "best_val_acc": 0.0,
                             "completed_epochs": 0, "time_to_target": None})
    _json.dump(state, open(STATE_FILE, "w"), indent=2)
    return state


def update_state(run_name, **kwargs):
    try:
        state = _json.load(open(STATE_FILE))
    except Exception:
        state = {}
    state.setdefault(run_name, {})
    state[run_name].update(kwargs)
    _json.dump(state, open(STATE_FILE, "w"), indent=2)


def print_state_table():
    if not os.path.exists(STATE_FILE):
        return
    state = _json.load(open(STATE_FILE))
    print(f"\n{'Run':<20}  {'Status':<10}  {'Best ValAcc':>11}  {'Epochs':>6}")
    for run_name, info in state.items():
        status = info.get("status", "?")[:10]
        best_acc = f"{info.get('best_val_acc', 0):.2f}%"
        epochs = info.get("completed_epochs", 0)
        print(f"{run_name:<20}  {status:<10}  {best_acc:>11}  {epochs:>6}")


MASTER_LOG_COLS = ["run"] + EPOCH_COLS
MASTER_LOG = "logs/master.csv"


def ensure_master_log():
    if not os.path.exists(MASTER_LOG):
        with open(MASTER_LOG, "w", newline="") as fh:
            csv.DictWriter(fh, fieldnames=MASTER_LOG_COLS).writeheader()


def write_master_row(run_name, row: dict):
    with open(MASTER_LOG, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MASTER_LOG_COLS)
        w.writerow({"run": run_name, **row})
        fh.flush()
        os.fsync(fh.fileno())


def get_data_dir(override: str = None) -> str:
    if override:
        os.makedirs(override, exist_ok=True)
        return override

    username = getpass.getuser()
    candidates = [
        f"/Data4/{username}/cifar100",
        f"/Data3/{username}/cifar100",
        f"/Data1/{username}/cifar100",
        f"/Data2/{username}/cifar100",
    ]
    for path in candidates:
        parent = os.path.dirname(path)
        mount = "/" + path.split("/")[1]
        if not os.path.isdir(mount):
            continue
        try:
            os.makedirs(path, exist_ok=True)
            return path
        except (PermissionError, OSError):
            continue

    local = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    os.makedirs(local, exist_ok=True)
    return local


def build_loaders(data_dir: str):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    nw = min(8, os.cpu_count() or 4)
    train_ds = torchvision.datasets.CIFAR100(data_dir, train=True, download=True, transform=train_tf)
    val_ds = torchvision.datasets.CIFAR100(data_dir, train=False, download=True, transform=val_tf)
    kw = dict(num_workers=nw, pin_memory=True, persistent_workers=True)
    return (DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, **kw),
            DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **kw))


def build_model():
    return torchvision.models.resnet18(weights=None, num_classes=NUM_CLASSES)


def make_adamw(model):
    return torch.optim.AdamW(model.parameters(), lr=ADAMW_LR, weight_decay=ADAMW_WD)


def make_muon(model):
    hp = [p for p in model.parameters() if p.ndim >= 2]
    sp = [p for p in model.parameters() if p.ndim < 2]
    return Muon(hp + sp, lr=MUON_LR_HIDDEN, lr_scalar=MUON_LR_SCALAR,
                momentum=MUON_MOMENTUM, weight_decay=MUON_WD)


def make_muon_xsam(model):
    return XSAM(make_muon(model),
                rho=XSAM_RHO, rho_max=XSAM_RHO_MAX,
                steps=XSAM_STEPS, alpha=XSAM_ALPHA,
                alpha_max=XSAM_ALPHA_MAX, alpha_delta=XSAM_ALPHA_DELTA,
                is_dynamic=XSAM_IS_DYNAMIC)


def make_htmuon_xsam(model):
    hp = [p for p in model.parameters() if p.ndim >= 2]
    sp = [p for p in model.parameters() if p.ndim < 2]
    base = HTMuon(hp + sp, p=HTMUON_P, lr=MUON_LR_HIDDEN, lr_scalar=MUON_LR_SCALAR,
                  momentum=MUON_MOMENTUM, weight_decay=MUON_WD)
    return XSAM(base,
                rho=XSAM_RHO, rho_max=XSAM_RHO_MAX,
                steps=XSAM_STEPS, alpha=XSAM_ALPHA,
                alpha_max=XSAM_ALPHA_MAX, alpha_delta=XSAM_ALPHA_DELTA,
                is_dynamic=XSAM_IS_DYNAMIC)


RUNS_CFG = {
    "adamw": (make_adamw, False, False, "logs/adamw.csv"),
    "muon": (make_muon, False, False, "logs/muon.csv"),
    "muon_xsam": (make_muon_xsam, True, False, "logs/muon_xsam.csv"),
    "htmuon_xsam": (make_htmuon_xsam, True, False, "logs/htmuon_xsam.csv"),
}


def grad_norm(model) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm().item() ** 2
    return math.sqrt(total)


def update_norm_from_snapshot(model, snapshot) -> float:
    total = 0.0
    for p, s in zip(model.parameters(), snapshot):
        total += (p.data - s).norm().item() ** 2
    return math.sqrt(total)


def snapshot_params(model):
    return [p.data.clone() for p in model.parameters()]


def get_lr(optimizer) -> float:
    for pg in optimizer.param_groups:
        return pg["lr"]
    return float("nan")


def check_nan(loss_val: float, epoch: int, batch: int, run: str):
    if math.isnan(loss_val) or math.isinf(loss_val):
        raise RuntimeError(f"[{run}] NaN/Inf loss at epoch {epoch} batch {batch}!")


def compute_spectral(model) -> tuple:
    try:
        W = model.layer4[1].conv2.weight.data.float()
        svs = torch.linalg.svdvals(W.reshape(W.size(0), -1))
        return svs.max().item(), svs.sum().item()
    except Exception:
        return float("nan"), float("nan")


def flush_sync(fh):
    fh.flush()
    os.fsync(fh.fileno())


def open_epoch_log(path: str, append: bool):
    mode = "a" if append else "w"
    fh = open(path, mode, newline="")
    writer = csv.DictWriter(fh, fieldnames=EPOCH_COLS)
    if not append:
        writer.writeheader()
        flush_sync(fh)
    return fh, writer


def open_batch_log(path: str, append: bool):
    mode = "a" if append else "w"
    fh = open(path, mode, newline="")
    writer = csv.DictWriter(fh, fieldnames=BATCH_COLS)
    if not append:
        writer.writeheader()
        flush_sync(fh)
    return fh, writer


def save_checkpoint(ckpt_dir, run_name, epoch, model, optimizer,
                    scheduler, best_val_acc, use_xsam, tag=""):
    os.makedirs(ckpt_dir, exist_ok=True)
    opt_to_save = optimizer.base_optimizer if use_xsam else optimizer
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt_to_save.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "run_name": run_name,
    }
    suffix = tag if tag else f"epoch_{epoch:03d}"
    path = os.path.join(ckpt_dir, f"{run_name}_ckpt_{suffix}.pt")
    torch.save(payload, path)
    print(f"  [ckpt] Saved → {path}")
    return path


def load_checkpoint(path, model, optimizer, scheduler, use_xsam):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    opt_to_load = optimizer.base_optimizer if use_xsam else optimizer
    opt_to_load.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt["epoch"], ckpt.get("best_val_acc", 0.0)


def train_epoch_standard(model, loader, optimizer, criterion, device,
                         scaler, dry_run, epoch, run_name,
                         batch_writer, batch_fh):
    model.train()
    total_loss = correct = total = 0
    sum_gn = sum_un = n_batches = 0

    for bi, (x, y) in enumerate(loader):
        if dry_run and bi >= 2:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        optimizer.zero_grad()
        snap = snapshot_params(model) if bi % BATCH_LOG_FREQ == 0 else None

        if scaler is not None:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x);
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            gn_val = grad_norm(model)
            scaler.step(optimizer);
            scaler.update()
        else:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x);
                loss = criterion(logits, y)
            loss.backward()
            gn_val = grad_norm(model)
            optimizer.step()

        loss_val = loss.item()
        check_nan(loss_val, epoch, bi, run_name)

        if snap is not None:
            un_val = update_norm_from_snapshot(model, snap)
            sum_un += un_val

        sum_gn += gn_val
        n_batches += 1

        total_loss += loss_val * y.size(0)
        _, pred = logits.max(1)
        correct += pred.eq(y).sum().item();
        total += y.size(0)

        if bi % BATCH_LOG_FREQ == 0:
            lr_val = get_lr(optimizer)
            batch_writer.writerow({"epoch": epoch, "batch": bi,
                                   "loss": f"{loss_val:.6f}",
                                   "grad_norm": f"{gn_val:.6f}",
                                   "lr": f"{lr_val:.8f}"})
            flush_sync(batch_fh)

    avg_gn = sum_gn / max(n_batches, 1)
    avg_un = sum_un / max(n_batches // BATCH_LOG_FREQ, 1)
    return total_loss / total, 100.0 * correct / total, avg_gn, avg_un, float("nan")


def train_epoch_xsam(model, loader, optimizer, criterion, device,
                     dry_run, epoch, run_name, batch_writer, batch_fh):
    model.train()
    total_loss = correct = total = 0
    sum_gn = sum_un = sum_sharp = n_batches = 0

    for bi, (x, y) in enumerate(loader):
        if dry_run and bi >= 2:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        snap = snapshot_params(model) if bi % BATCH_LOG_FREQ == 0 else None

        enable_running_stats(model)
        optimizer.backup_param()

        loss_before = None
        logits_first = None
        for step in range(optimizer.steps):
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            if step == 0:
                loss_before = loss.item()
                logits_first = logits.detach()
                gn_val = grad_norm(model)
            optimizer.first_step(step=step)
            disable_running_stats(model)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits2 = model(x)
            loss2 = criterion(logits2, y)
        sharpness = loss2.item() - loss_before
        loss2.backward()

        optimizer.second_step(
            update_alpha=(bi == 0),
            model=model, inputs=x, targets=y, criterion=criterion,
        )

        check_nan(loss_before, epoch, bi, run_name)
        sum_gn += gn_val
        sum_sharp += sharpness
        n_batches += 1

        if snap is not None:
            sum_un += update_norm_from_snapshot(model, snap)

        total_loss += loss_before * y.size(0)
        _, pred = logits_first.max(1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

        if bi % BATCH_LOG_FREQ == 0:
            lr_val = get_lr(optimizer.base_optimizer)
            batch_writer.writerow({"epoch": epoch, "batch": bi,
                                   "loss": f"{loss_before:.6f}",
                                   "grad_norm": f"{gn_val:.6f}",
                                   "lr": f"{lr_val:.8f}"})
            flush_sync(batch_fh)

    avg_gn = sum_gn / max(n_batches, 1)
    avg_un = sum_un / max(n_batches // BATCH_LOG_FREQ, 1)
    avg_sharp = sum_sharp / max(n_batches, 1)
    return total_loss / total, 100.0 * correct / total, avg_gn, avg_un, avg_sharp


@torch.no_grad()
def evaluate(model, loader, criterion, device, dry_run):
    model.eval()
    total_loss = correct = total = 0
    for bi, (x, y) in enumerate(loader):
        if dry_run and bi >= 2:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x);
            loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        _, pred = logits.max(1)
        correct += pred.eq(y).sum().item();
        total += y.size(0)
    return total_loss / total, 100.0 * correct / total


def run_experiment(run_name, optimizer_fn, use_xsam, use_scaler,
                   train_loader, val_loader, device, dry_run,
                   resume_path=None, ckpt_dir="checkpoints",
                   run_idx=1, total_runs=4):
    seed_everything(SEED)
    model = build_model().to(device)
    optimizer = optimizer_fn(model)
    criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.amp.GradScaler() if use_scaler else None

    n_epochs = 2 if dry_run else EPOCHS
    base_opt = optimizer.base_optimizer if use_xsam else optimizer
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(base_opt, T_max=n_epochs)

    start_epoch = 1
    best_val_acc = 0.0
    time_to_target = None

    if resume_path and os.path.exists(resume_path):
        print(f"  Resuming from {resume_path}")
        start_epoch, best_val_acc = load_checkpoint(
            resume_path, model, optimizer, scheduler, use_xsam)
        start_epoch += 1
        print(f"  -> epoch {start_epoch}, best_val_acc={best_val_acc:.2f}%")

    log_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(log_dir, exist_ok=True)
    epoch_log = os.path.join(log_dir, f"{run_name}.csv")
    batch_log = os.path.join(log_dir, f"{run_name}_batch.csv")

    append = resume_path is not None and os.path.exists(epoch_log)
    epoch_fh, epoch_writer = open_epoch_log(epoch_log, append=append)
    batch_fh, batch_writer = open_batch_log(batch_log, append=append)

    t0 = time.time()

    print_run_banner(run_name, run_idx, total_runs, n_epochs, device,
                     resume_epoch=start_epoch)

    try:
        for epoch in range(start_epoch, n_epochs + 1):
            t_ep = time.time()

            if use_xsam:
                tr_loss, tr_acc, avg_gn, avg_un, avg_sharp = train_epoch_xsam(
                    model, train_loader, optimizer, criterion, device,
                    dry_run, epoch, run_name, batch_writer, batch_fh)
            else:
                tr_loss, tr_acc, avg_gn, avg_un, avg_sharp = train_epoch_standard(
                    model, train_loader, optimizer, criterion, device,
                    scaler, dry_run, epoch, run_name, batch_writer, batch_fh)

            va_loss, va_acc = evaluate(model, val_loader, criterion, device, dry_run)
            scheduler.step()

            elapsed = time.time() - t0
            ep_t = time.time() - t_ep
            gap = va_loss - tr_loss
            lr_now = get_lr(base_opt)

            if epoch % SPECTRAL_FREQ == 0:
                top_sv, trace_norm = compute_spectral(model)
            else:
                top_sv, trace_norm = float("nan"), float("nan")

            row = {
                "epoch": epoch, "train_loss": f"{tr_loss:.6f}",
                "val_loss": f"{va_loss:.6f}", "train_acc": f"{tr_acc:.3f}",
                "val_acc": f"{va_acc:.3f}", "lr": f"{lr_now:.8f}",
                "grad_norm": f"{avg_gn:.6f}", "update_norm": f"{avg_un:.6f}",
                "sharpness": f"{avg_sharp:.6f}", "gap": f"{gap:.6f}",
                "elapsed_seconds": f"{elapsed:.1f}",
                "spectral_top_sv": f"{top_sv:.6f}" if not math.isnan(top_sv) else "nan",
                "spectral_trace_norm": f"{trace_norm:.6f}" if not math.isnan(trace_norm) else "nan",
            }
            epoch_writer.writerow(row)
            flush_sync(epoch_fh)

            if time_to_target is None and va_acc >= TARGET_ACC:
                time_to_target = elapsed
                print(f"\n  *** {TARGET_ACC:.0f}% val acc reached - elapsed {fmt_time(elapsed)} ***\n")

            is_best = va_acc > best_val_acc
            if is_best:
                best_val_acc = va_acc
                save_checkpoint(ckpt_dir, run_name, epoch, model, optimizer,
                                scheduler, best_val_acc, use_xsam, tag="best")
            if epoch % CHECKPOINT_FREQ == 0:
                save_checkpoint(ckpt_dir, run_name, epoch, model, optimizer,
                                scheduler, best_val_acc, use_xsam)

            print_epoch_line(epoch, n_epochs, tr_loss, tr_acc, va_loss, va_acc,
                             gap, avg_gn, avg_sharp, lr_now, ep_t, elapsed, is_best)

            write_master_row(run_name, row)

            update_state(run_name, status="running",
                         completed_epochs=epoch,
                         best_val_acc=round(best_val_acc, 4),
                         time_to_target=time_to_target)

    finally:
        epoch_fh.close()
        batch_fh.close()

    update_state(run_name, status="done",
                 completed_epochs=n_epochs,
                 best_val_acc=round(best_val_acc, 4),
                 time_to_target=time_to_target)

    print_run_summary(run_name, n_epochs, best_val_acc, time_to_target,
                      time.time() - t0, epoch_log, batch_log)
    return time_to_target


def dry_run_check(run_name, optimizer_fn, use_xsam, use_scaler, device):
    print(f"  checking {run_name}...", end=" ", flush=True)
    seed_everything(SEED)
    model = build_model().to(device)
    optimizer = optimizer_fn(model)
    criterion = nn.CrossEntropyLoss().to(device)
    scaler = torch.amp.GradScaler() if use_scaler else None
    x = torch.randn(4, 3, 32, 32, device=device)
    y = torch.randint(0, NUM_CLASSES, (4,), device=device)

    optimizer.zero_grad()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(x);
        loss = criterion(logits, y)
    assert not torch.isnan(loss), f"{run_name}: NaN on forward pass!"

    if use_xsam:
        enable_running_stats(model)
        optimizer.backup_param()
        loss.backward()
        optimizer.first_step(step=0)
        disable_running_stats(model)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss2 = criterion(model(x), y)
        assert not torch.isnan(loss2), f"{run_name}: NaN after ascent!"
        loss2.backward()
        optimizer.second_step(update_alpha=False)
    else:
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer);
            scaler.update()
        else:
            loss.backward();
            optimizer.step()

    print("OK")
    del model, optimizer


def main():
    parser = argparse.ArgumentParser(description="Frontier Optimizer Bake-Off")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint .pt to resume from")
    parser.add_argument("--run", type=str, default=None,
                        help="Which single run to execute when resuming "
                             "(adamw|muon|muon_xsam|htmuon_xsam)")
    parser.add_argument("--ckpt-dir", type=str, default="checkpoints")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Explicit dataset root (overrides auto-detection). "
                             "Example: /Data4/cse_FA0509/cifar100")
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    data_dir = get_data_dir(args.data_dir)
    print(f"Data: {data_dir}")

    if args.dry_run:
        print("\n[DRY-RUN] Forward/backward/step checks")
        for name, (ofn, xsam, scaler, _) in RUNS_CFG.items():
            dry_run_check(name, ofn, xsam, scaler, device)
        print("[DRY-RUN PASSED] All optimizers healthy. Submit with: qsub job.pbs")
        return 0

    train_loader, val_loader = build_loaders(data_dir)

    runs_to_exec = [args.run] if args.run else list(RUNS_CFG.keys())
    total_runs = len(runs_to_exec)

    ensure_master_log()
    state = init_state(runs_to_exec)
    print("\nInitial state:")
    print_state_table()

    results = {}
    for run_idx, name in enumerate(runs_to_exec, start=1):
        ofn, use_xsam, use_scaler, _ = RUNS_CFG[name]

        r_path = args.resume if (args.run == name or
                                 (args.resume and name in args.resume)) else None

        remaining_runs = total_runs - run_idx + 1
        print(f"\n  [{run_idx} / {total_runs}] Starting '{name}'  "
              f"({remaining_runs} run(s) remaining after this)")

        update_state(name, status="running")
        results[name] = run_experiment(
            run_name=name,
            optimizer_fn=ofn,
            use_xsam=use_xsam,
            use_scaler=use_scaler,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            dry_run=False,
            resume_path=r_path,
            ckpt_dir=args.ckpt_dir,
            run_idx=run_idx,
            total_runs=total_runs,
        )

        print("\n  State after completed run:")
        print_state_table()

    print(f"\nBAKE-OFF COMPLETE: {total_runs} run(s)")
    print()
    for name, t in results.items():
        ttgt = f"{t:.1f}s" if t else "DNF"
        ba = state.get(name, {}).get("best_val_acc", 0)
        print(f"{name:<20}, best = {ba:.2f}%, time_to_{TARGET_ACC:.0f}% = {ttgt}")
    print(f"\nMaster log : {MASTER_LOG}")
    print(f"State file : {STATE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
