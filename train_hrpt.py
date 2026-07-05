import argparse
import collections
import csv
import json
import math
import os
import subprocess
import time

import torch
import torch.nn as nn

from model_hrpt import HRPT, MTP_WEIGHT, SEQ_LEN, VOCAB_SIZE
from data_hrpt import build_dataloader

MICRO_BATCH = 16
GRAD_ACCUM = 32
LR_MAX = 4e-4
LR_MIN = 4e-5
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
LOG_FREQ = 1
CKPT_FREQ = 100
KEEP_CKPTS = 5
VAL_FREQ = 200
VAL_BATCHES = 50
TOTAL_TOKENS = 2_000_000_000

MICRO_BATCH_P2 = 40
GRAD_ACCUM_P2 = 12

DIVERGENCE_THRESHOLD = 20.0


def lr_schedule(step: int, total_steps: int) -> float:
    if step < WARMUP_STEPS:
        return step / max(WARMUP_STEPS, 1)
    t = (step - WARMUP_STEPS) / max(total_steps - WARMUP_STEPS, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * t))
    ratio = LR_MIN / LR_MAX
    return ratio + (1.0 - ratio) * cosine


def _grad_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.detach().norm().item() ** 2
    return total ** 0.5


def save_ckpt(path: str, model, optimizer, scheduler, step: int, tokens_seen: int, best_val: float):
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    tmp = path + ".tmp"
    torch.save({
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val,
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, tmp)
    os.replace(tmp, path)


def load_ckpt(path: str, model, optimizer, scheduler):
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw.load_state_dict(ckpt["model"])
    if "optimizer" in ckpt and optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if "scheduler" in ckpt and scheduler is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["step"], ckpt["tokens_seen"], ckpt["best_val_loss"]


def prune_checkpoints(ckpt_dir: str, keep: int):
    ckpts = sorted(
        [f for f in os.listdir(ckpt_dir) if f.startswith("step_") and f.endswith(".pt")],
        key=lambda f: int(f[5:-3]),
    )
    for f in ckpts[:-keep]:
        os.remove(os.path.join(ckpt_dir, f))


def write_state(path: str, state: dict):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def open_csv(path: str, cols: list, append: bool):
    exists = os.path.exists(path) and append
    fh = open(path, "a" if exists else "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=cols)
    if not exists:
        writer.writeheader()
    return fh, writer


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


def save_config(path: str, args, hparams: dict):
    cfg = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": _git_hash(),
        **hparams,
        "results_dir": args.results_dir,
        "data_dir": args.data_dir,
        "resume": args.resume,
        "resume_ckpt": args.resume_ckpt,
        "total_tokens": args.total_tokens,
        "phase2": args.phase2,
        "compile": args.compile,
    }
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=os.path.expanduser("~/hrpt_results"))
    parser.add_argument("--data-dir", default=os.path.expanduser("~/hrpt_data"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-ckpt", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--total-tokens", type=int, default=TOTAL_TOKENS)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--phase2", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--no-checkpointing", action="store_true")
    args = parser.parse_args()

    if args.experiment_name:
        base = os.path.expanduser("~/hrpt_results_phase2")
        results_dir = os.path.join(base, args.experiment_name)
    else:
        results_dir = args.results_dir
    args.results_dir = results_dir

    ckpt_dir = os.path.join(results_dir, "checkpoints")
    log_dir = os.path.join(results_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    micro_batch = MICRO_BATCH_P2 if args.phase2 else MICRO_BATCH
    grad_accum = GRAD_ACCUM_P2 if args.phase2 else GRAD_ACCUM

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HRPT(use_checkpointing=not args.no_checkpointing).to(device)

    if args.compile:
        model = torch.compile(model)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    n_params = (model._orig_mod if hasattr(model, "_orig_mod") else model).num_params()
    print(f"Parameters: {n_params / 1e6:.1f}M")

    if args.dry_run:
        x = torch.randint(0, VOCAB_SIZE, (2, 64), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            l1, l2 = model(x)
        print(f"Dry-run OK, logits {tuple(l1.shape)}")
        return

    total_steps = args.total_tokens // (micro_batch * SEQ_LEN * grad_accum)
    print(f"Steps: {total_steps}  tokens: {args.total_tokens / 1e9:.1f}B  "
          f"micro_batch: {micro_batch}  grad_accum: {grad_accum}")

    decay_params = [p for n, p in (model._orig_mod if hasattr(model, "_orig_mod") else model).named_parameters() if p.dim() >= 2]
    nodecay_params = [p for n, p in (model._orig_mod if hasattr(model, "_orig_mod") else model).named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": WEIGHT_DECAY},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=LR_MAX,
        betas=(0.9, 0.95),
        fused=True,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_schedule(s, total_steps)
    )

    step = 0
    tokens_seen = 0
    best_val = float("inf")

    resume_source = args.resume_ckpt
    if resume_source is None:
        resume_source = os.path.join(ckpt_dir, "latest.pt")

    if args.resume and os.path.exists(resume_source):
        step, tokens_seen, best_val = load_ckpt(resume_source, model, optimizer, scheduler)
        print(f"Resumed from step {step}, {tokens_seen / 1e9:.2f}B tokens, source: {resume_source}")

    hparams = {
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "lr_max": LR_MAX,
        "lr_min": LR_MIN,
        "warmup_steps": WARMUP_STEPS,
        "weight_decay": WEIGHT_DECAY,
        "grad_clip": GRAD_CLIP,
        "seq_len": SEQ_LEN,
        "vocab_size": VOCAB_SIZE,
        "n_params_m": round(n_params / 1e6, 1),
        "total_steps": total_steps,
        "mtp_weight": MTP_WEIGHT,
    }
    save_config(os.path.join(results_dir, "config.json"), args, hparams)

    train_dl, val_dl = build_dataloader(args.data_dir, micro_batch, SEQ_LEN)

    train_log, train_writer = open_csv(
        os.path.join(log_dir, "train.csv"),
        ["step", "tokens_b", "loss", "loss_main", "loss_mtp", "lr", "grad_norm", "param_norm", "tok_per_sec", "mem_gb"],
        append=args.resume,
    )
    val_log, val_writer = open_csv(
        os.path.join(log_dir, "val.csv"),
        ["step", "tokens_b", "val_loss", "val_ppl"],
        append=args.resume,
    )
    state_path = os.path.join(log_dir, "state.json")
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    data_iter = iter(train_dl)

    acc_loss = acc_main = acc_mtp = 0.0
    t0 = time.time()
    rolling = collections.deque(maxlen=100)

    while step < total_steps:
        model.train()
        optimizer.zero_grad(set_to_none=True)

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_dl)
                batch = next(data_iter)

            x = batch[:, :-1].to(device)
            y = batch[:, 1:].to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits1, logits2 = model(x)
                B, T, V = logits1.shape
                loss_main = criterion(logits1.reshape(B * T, V), y.reshape(B * T))
                y2 = torch.full_like(y, -100)
                y2[:, :-2] = y[:, 2:]
                loss_mtp = criterion(logits2.reshape(B * T, V), y2.reshape(B * T))
                loss = (loss_main + MTP_WEIGHT * loss_mtp) / grad_accum

            loss.backward()
            acc_loss += loss.item() * grad_accum
            acc_main += loss_main.item()
            acc_mtp += loss_mtp.item()
            tokens_seen += B * T

        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        gn = _grad_norm(model)
        optimizer.step()
        scheduler.step()
        step += 1

        if step % LOG_FREQ == 0:
            t1 = time.time()
            tps = (micro_batch * T * grad_accum * LOG_FREQ) / (t1 - t0)
            mem = torch.cuda.max_memory_allocated() / 1e9
            lr = scheduler.get_last_lr()[0]
            raw = model._orig_mod if hasattr(model, "_orig_mod") else model
            pn = sum(p.detach().norm().item() ** 2 for p in raw.parameters()) ** 0.5

            avg_loss = acc_loss / LOG_FREQ / grad_accum
            avg_main = acc_main / LOG_FREQ / grad_accum
            avg_mtp = acc_mtp / LOG_FREQ / grad_accum
            rolling.append(avg_loss)
            roll_avg = sum(rolling) / len(rolling)

            if math.isnan(avg_loss) or avg_loss > DIVERGENCE_THRESHOLD:
                print(f"ABORT: loss={avg_loss:.4f} at step {step} - divergence or NaN detected.")
                break

            ratio_mtp = avg_mtp / max(avg_main, 1e-9)

            row = {
                "step": step,
                "tokens_b": round(tokens_seen / 1e9, 4),
                "loss": round(avg_loss, 5),
                "loss_main": round(avg_main, 5),
                "loss_mtp": round(avg_mtp, 5),
                "lr": f"{lr:.2e}",
                "grad_norm": round(gn, 4),
                "param_norm": round(pn, 4),
                "tok_per_sec": int(tps),
                "mem_gb": round(mem, 2),
            }
            train_writer.writerow(row)
            train_log.flush()
            print(
                f"step {step:6d}  loss {row['loss']:.4f}  roll {roll_avg:.4f}  "
                f"mtp/main {ratio_mtp:.3f}  lr {row['lr']}  "
                f"{row['tok_per_sec']:,} tok/s  mem {row['mem_gb']}GB"
            )
            acc_loss = acc_main = acc_mtp = 0.0
            t0 = t1

        if step % VAL_FREQ == 0:
            model.eval()
            val_sum = 0.0
            n_val = 0
            with torch.no_grad():
                for i, vb in enumerate(val_dl):
                    if i >= VAL_BATCHES:
                        break
                    vx = vb[:, :-1].to(device)
                    vy = vb[:, 1:].to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        vl1, _ = model(vx)
                        B2, T2, V2 = vl1.shape
                        val_sum += criterion(vl1.reshape(B2 * T2, V2), vy.reshape(B2 * T2)).item()
                    n_val += 1
            val_loss = val_sum / max(n_val, 1)
            val_ppl = math.exp(min(val_loss, 20))
            val_writer.writerow({
                "step": step,
                "tokens_b": round(tokens_seen / 1e9, 4),
                "val_loss": round(val_loss, 5),
                "val_ppl": round(val_ppl, 2),
            })
            val_log.flush()
            if val_loss < best_val:
                best_val = val_loss
                save_ckpt(os.path.join(ckpt_dir, "best.pt"), model, optimizer, scheduler, step, tokens_seen, best_val)
            print(f"  val {val_loss:.4f}  ppl {val_ppl:.1f}  best {best_val:.4f}")
            model.train()

        if step % CKPT_FREQ == 0:
            path = os.path.join(ckpt_dir, f"step_{step:07d}.pt")
            save_ckpt(path, model, optimizer, scheduler, step, tokens_seen, best_val)
            save_ckpt(os.path.join(ckpt_dir, "latest.pt"), model, optimizer, scheduler, step, tokens_seen, best_val)
            prune_checkpoints(ckpt_dir, KEEP_CKPTS)
            write_state(state_path, {
                "step": step,
                "total_steps": total_steps,
                "tokens_seen": tokens_seen,
                "tokens_seen_b": round(tokens_seen / 1e9, 4),
                "best_val_loss": round(best_val, 5),
                "last_checkpoint": path,
                "status": "running",
            })
            print(f"  checkpoint {path}")

    save_ckpt(os.path.join(ckpt_dir, "final.pt"), model, optimizer, scheduler, step, tokens_seen, best_val)
    write_state(state_path, {
        "step": step,
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "tokens_seen_b": round(tokens_seen / 1e9, 4),
        "best_val_loss": round(best_val, 5),
        "last_checkpoint": os.path.join(ckpt_dir, "final.pt"),
        "status": "done",
    })
    train_log.close()
    val_log.close()
    print(f"Done. {tokens_seen / 1e9:.2f}B tokens.")


if __name__ == "__main__":
    main()
