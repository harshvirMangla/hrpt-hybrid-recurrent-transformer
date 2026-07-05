import csv
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "Phase2HRPTFinetuneresults")
P1_DIR = os.path.join(os.path.dirname(__file__), "Phase1HRPTresults")
P2_DIR = os.path.join(os.path.dirname(__file__), "Phase2HRPTPretrainresults")
OUT_DIR = os.path.join(DATA_DIR, "plots")
os.makedirs(OUT_DIR, exist_ok=True)

BG = "#ffffff"
PANEL = "#f8f9fc"
GRID = "#e2e5ec"
TEXT = "#1a1a2e"
SPINE = "#c0c4d0"

BLUE = "#2563eb"
ORANGE = "#f97316"
GREEN = "#16a34a"
PURPLE = "#7c3aed"
RED = "#dc2626"
GRAY = "#94a3b8"

TRAIN_COLS = ["step", "tokens_b", "loss", "loss_main", "loss_mtp", "lr", "grad_norm", "param_norm", "tok_per_sec",
              "mem_gb"]
VAL_COLS = ["step", "tokens_b", "val_loss", "val_ppl"]


def load_train():
    rows = []
    with open(os.path.join(DATA_DIR, "train.csv"), newline="") as fh:
        reader = csv.reader(fh)
        next(reader)
        for line in reader:
            if len(line) < 10:
                continue
            try:
                rows.append([float(x) for x in line[:10]])
            except ValueError:
                continue
    arr = np.array(rows)
    return {col: arr[:, i] for i, col in enumerate(TRAIN_COLS)}


def load_val():
    rows = []
    with open(os.path.join(DATA_DIR, "val.csv"), newline="") as fh:
        reader = csv.reader(fh)
        first = next(reader)
        try:
            float(first[0])
            rows = [first]
        except ValueError:
            rows = []
        for line in reader:
            rows.append(line)
    data = {c: [] for c in VAL_COLS}
    for line in rows:
        for col, val in zip(VAL_COLS, line):
            data[col].append(float(val))
    # add manually measured step 572 val
    data["step"].append(572)
    data["tokens_b"].append(0.2999)
    data["val_loss"].append(4.83146)
    data["val_ppl"].append(125.39)
    return {k: np.array(v) for k, v in data.items()}


def load_phase_val(path, has_header=True):
    rows = []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        first = next(reader)
        if not has_header:
            try:
                float(first[0])
                rows = [first]
            except ValueError:
                pass
        for line in reader:
            rows.append(line)
    data = {c: [] for c in VAL_COLS}
    for line in rows:
        for col, val in zip(VAL_COLS, line):
            data[col].append(float(val))
    return {k: np.array(v) for k, v in data.items()}


def style(fig, axes):
    fig.set_facecolor(BG)
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for sp in ax.spines.values():
            sp.set_edgecolor(SPINE)
        ax.grid(True, color=GRID, linewidth=0.6, linestyle="--", alpha=0.8)
        lg = ax.get_legend()
        if lg:
            lg.get_frame().set_facecolor(BG)
            lg.get_frame().set_edgecolor(SPINE)
            for t in lg.get_texts():
                t.set_color(TEXT)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_train_loss():
    tr = load_train()
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(tr["step"], tr["loss_main"], color=BLUE, lw=1.5, label="Main CE loss", zorder=3)

    window = 20
    kernel = np.ones(window) / window
    smooth = np.convolve(tr["loss_main"], kernel, mode="valid")
    ax.plot(tr["step"][window - 1:], smooth, color=ORANGE, lw=2.2, label=f"{window}-step rolling avg", zorder=4)

    ax.axvline(400, color=GREEN, lw=1.2, ls="--", alpha=0.7, label="Best val (step 400)")
    ax.set_xlabel("Step", fontsize=11)
    ax.set_ylabel("Loss (main CE)", fontsize=11)
    ax.set_title("Fine-Tune Training Loss  |  HRPT 345M on Wikipedia", fontsize=13, fontweight="bold", pad=12,
                 color=TEXT)
    ax.legend(fontsize=9)
    style(fig, ax)
    fig.tight_layout()
    save(fig, "01_train_loss.png")


def plot_val_loss():
    val = load_val()
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(val["step"], val["val_loss"], color=BLUE, lw=2, marker="o", ms=7,
            markerfacecolor=BG, markeredgecolor=BLUE, markeredgewidth=2, zorder=4)

    best_idx = int(np.argmin(val["val_loss"]))
    ax.scatter(val["step"][best_idx], val["val_loss"][best_idx],
               color=GREEN, s=120, zorder=5,
               label=f"Best: step {int(val['step'][best_idx])}, loss {val['val_loss'][best_idx]:.4f}")

    for i, (s, v) in enumerate(zip(val["step"], val["val_loss"])):
        offset = -0.018 if i == 0 else 0.008
        ax.text(s, v + offset, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, color=TEXT)

    ax.set_xlabel("Step", fontsize=11)
    ax.set_ylabel("Validation Loss", fontsize=11)
    ax.set_title("Fine-Tune Validation Loss  |  3 Checkpoints", fontsize=13, fontweight="bold", pad=12, color=TEXT)
    ax.xaxis.set_major_locator(ticker.FixedLocator([200, 400, 572]))
    ax.legend(fontsize=9)
    style(fig, ax)
    fig.tight_layout()
    save(fig, "02_val_loss.png")


def plot_lr_gradnorm():
    tr = load_train()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    lr_vals = [float(x) for x in tr["lr"]]
    ax1.plot(tr["step"], lr_vals, color=PURPLE, lw=1.8)
    ax1.set_ylabel("Learning Rate", fontsize=10)
    ax1.set_title("Learning Rate Schedule", fontsize=11, fontweight="bold", color=TEXT)
    ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))

    ax2.plot(tr["step"], tr["grad_norm"], color=ORANGE, lw=1.2, alpha=0.6, label="Grad norm")
    window = 20
    smooth = np.convolve(tr["grad_norm"], np.ones(window) / window, mode="valid")
    ax2.plot(tr["step"][window - 1:], smooth, color=RED, lw=2, label=f"{window}-step avg")
    ax2.set_xlabel("Step", fontsize=10)
    ax2.set_ylabel("Gradient Norm", fontsize=10)
    ax2.set_title("Gradient Norm", fontsize=11, fontweight="bold", color=TEXT)
    ax2.legend(fontsize=8)

    fig.suptitle("Fine-Tune Optimisation Diagnostics  |  HRPT 345M", fontsize=13,
                 fontweight="bold", color=TEXT, y=1.01)
    style(fig, [ax1, ax2])
    fig.tight_layout()
    save(fig, "03_lr_gradnorm.png")


def plot_loss_decomp():
    tr = load_train()
    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(tr["step"], tr["loss_main"], color=BLUE, lw=1.8, label="Main CE loss")
    ax.plot(tr["step"], tr["loss_mtp"], color=ORANGE, lw=1.5, alpha=0.75, label="MTP auxiliary loss")

    ax.set_xlabel("Step", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Main vs MTP Loss  |  Fine-Tune", fontsize=13, fontweight="bold", pad=12, color=TEXT)
    ax.legend(fontsize=9)
    style(fig, ax)
    fig.tight_layout()
    save(fig, "04_loss_decomp.png")


def plot_full_arc():
    p1 = load_phase_val(os.path.join(P1_DIR, "phase1_val.csv"), has_header=True)
    p2 = load_phase_val(os.path.join(P2_DIR, "val.csv"), has_header=False)
    ft = load_val()

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.plot(p1["tokens_b"], p1["val_ppl"], color=GRAY, lw=2, label="Phase 1 pre-train", zorder=2)
    ax.plot(p2["tokens_b"], p2["val_ppl"], color=BLUE, lw=2.2, label="Phase 2 pre-train", zorder=3)
    ax.plot(ft["tokens_b"], ft["val_ppl"], color=GREEN, lw=2.2, marker="o", ms=7,
            markerfacecolor=BG, markeredgecolor=GREEN, markeredgewidth=2,
            label="Fine-tune (Wikipedia)", zorder=4)

    ax.set_yscale("log")

    for tokens, ppl, label, color, va in [
        (p1["tokens_b"][0], p1["val_ppl"][0], f"PPL {p1['val_ppl'][0]:.0f}", GRAY, "bottom"),
        (p1["tokens_b"][-1], p1["val_ppl"][-1], f"PPL {p1['val_ppl'][-1]:.0f}", GRAY, "top"),
        (p2["tokens_b"][-1], p2["val_ppl"][-1], f"PPL {p2['val_ppl'][-1]:.0f}", BLUE, "top"),
        (ft["tokens_b"][-1], ft["val_ppl"][-1], f"PPL {ft['val_ppl'][-1]:.0f}", GREEN, "bottom"),
    ]:
        offset = 1.08 if va == "bottom" else 0.93
        ax.text(tokens, ppl * offset, label, ha="center", va=va,
                fontsize=8.5, color=color, fontweight="bold")

    ax.set_xlabel("Tokens seen (B)", fontsize=11)
    ax.set_ylabel("Perplexity (log scale)", fontsize=11)
    ax.set_title("Full Training Arc  |  HRPT 345M: Pre-train → Fine-tune",
                 fontsize=13, fontweight="bold", pad=12, color=TEXT)
    ax.legend(fontsize=9)
    style(fig, ax)
    fig.tight_layout()
    save(fig, "05_full_arc.png")


def plot_dashboard():
    tr = load_train()
    val = load_val()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    (ax1, ax2), (ax3, ax4) = axes

    ax1.plot(tr["step"], tr["loss_main"], color=BLUE, lw=1.4, alpha=0.5)
    window = 20
    smooth = np.convolve(tr["loss_main"], np.ones(window) / window, mode="valid")
    ax1.plot(tr["step"][window - 1:], smooth, color=ORANGE, lw=2)
    ax1.axvline(400, color=GREEN, lw=1.2, ls="--", alpha=0.7)
    ax1.set_title("Train Loss (main CE)", fontsize=10, fontweight="bold", color=TEXT)
    ax1.set_xlabel("Step", fontsize=9)

    ax2.plot(val["step"], val["val_loss"], color=BLUE, lw=2, marker="o", ms=8,
             markerfacecolor=BG, markeredgecolor=BLUE, markeredgewidth=2)
    best_idx = int(np.argmin(val["val_loss"]))
    ax2.scatter(val["step"][best_idx], val["val_loss"][best_idx], color=GREEN, s=130, zorder=5)
    ax2.set_title("Validation Loss", fontsize=10, fontweight="bold", color=TEXT)
    ax2.set_xlabel("Step", fontsize=9)
    ax2.xaxis.set_major_locator(ticker.FixedLocator([200, 400, 572]))

    lr_vals = [float(x) for x in tr["lr"]]
    ax3.plot(tr["step"], lr_vals, color=PURPLE, lw=1.8)
    ax3.set_title("Learning Rate", fontsize=10, fontweight="bold", color=TEXT)
    ax3.set_xlabel("Step", fontsize=9)
    ax3.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))

    ax4.plot(tr["step"], tr["grad_norm"], color=ORANGE, lw=1.2, alpha=0.5)
    smooth_gn = np.convolve(tr["grad_norm"], np.ones(window) / window, mode="valid")
    ax4.plot(tr["step"][window - 1:], smooth_gn, color=RED, lw=2)
    ax4.set_title("Gradient Norm", fontsize=10, fontweight="bold", color=TEXT)
    ax4.set_xlabel("Step", fontsize=9)

    fig.suptitle("Fine-Tune Dashboard  |  HRPT 345M on Wikipedia  |  572 steps  |  300M tokens",
                 fontsize=13, fontweight="bold", color=TEXT, y=1.01)
    style(fig, axes.flat)
    fig.tight_layout()
    save(fig, "06_dashboard.png")


if __name__ == "__main__":
    steps = [
        ("Train loss", plot_train_loss),
        ("Val loss", plot_val_loss),
        ("LR + grad norm", plot_lr_gradnorm),
        ("Loss decomposition", plot_loss_decomp),
        ("Full arc", plot_full_arc),
        ("Dashboard", plot_dashboard),
    ]
    for i, (name, fn) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {name} ...")
        fn()
    print("\nAll figures saved to", OUT_DIR)
