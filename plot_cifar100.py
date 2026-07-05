import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "logs")
OUT_DIR  = os.path.join(DATA_DIR, "plots")

BG    = "#ffffff"
PANEL = "#f8f9fc"
GRID  = "#e2e5ec"
SPINE = "#c8cdd8"
TEXT  = "#1a1d27"
MUTED = "#7a8099"

RUNS = [
    ("adamw",      "AdamW",        "#2563c8"),
    ("muon",       "Muon",         "#1a9956"),
    ("muon_xsam",  "Muon + XSAM",  "#c84820"),
    ("htmuon_xsam","HTMuon + XSAM","#6b3ab5"),
]
COLS = [
    "run", "epoch", "train_loss", "val_loss", "train_acc", "val_acc",
    "lr", "grad_norm", "update_norm", "sharpness", "gap",
    "elapsed_seconds", "spectral_top_sv", "spectral_trace_norm",
]


def load_master():
    data = {key: [] for key in COLS}
    with open(os.path.join(DATA_DIR, "master_c100.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            for col in COLS:
                v = row.get(col, "nan")
                if col == "run":
                    data[col].append(v)
                else:
                    try:
                        data[col].append(float(v))
                    except (ValueError, TypeError):
                        data[col].append(float("nan"))
    runs_out = {}
    for key, _, _ in RUNS:
        mask = [r == key for r in data["run"]]
        runs_out[key] = {
            col: np.array([v for v, m in zip(data[col], mask) if m and col != "run"])
            for col in COLS if col != "run"
        }
    return runs_out


def apply_style(fig, axes):
    fig.set_facecolor(BG)
    for ax in (np.array(axes).flatten() if hasattr(axes, "__len__") else [axes]):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for sp in ax.spines.values():
            sp.set_edgecolor(SPINE)
        ax.grid(True, color=GRID, lw=0.5, ls="--", alpha=0.7, zorder=0)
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
    print(f"  saved: {path}")


def epoch_xticks(ax, n=200):
    ax.set_xlabel("Epoch", fontsize=11, labelpad=6)
    ax.set_xlim(1, n)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(40))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(10))


def smooth(arr, w=8):
    out = np.full_like(arr, np.nan, dtype=float)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = np.nanmean(arr[lo:i+1])
    return out


def fig_val_acc(data):
    fig, ax = plt.subplots(figsize=(11, 6))

    for key, label, color in RUNS:
        d = data[key]
        ax.plot(d["epoch"], d["val_acc"], color=color, lw=2.0, label=label, zorder=3)
        best = d["val_acc"].max()
        best_ep = d["epoch"][d["val_acc"].argmax()]
        ax.annotate(
            f"{best:.2f}%",
            xy=(best_ep, best),
            xytext=(0, 7), textcoords="offset points",
            ha="center", fontsize=8.5, fontweight="bold", color=color,
        )

    ax.axhline(70.0, color=MUTED, lw=0.9, ls="--", alpha=0.6, label="70% target")
    ax.set_ylabel("Validation accuracy (%)", fontsize=11)
    ax.set_ylim(10, 72)
    epoch_xticks(ax)
    ax.set_title("Validation Accuracy over 200 Epochs (CIFAR-100, ResNet-18)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9, loc="lower right")
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "01_val_acc.png")


def fig_val_loss(data):
    fig, ax = plt.subplots(figsize=(11, 6))

    for key, label, color in RUNS:
        d = data[key]
        ax.plot(d["epoch"], d["val_loss"], color=color, lw=2.0, label=label, zorder=3)

    ax.set_ylabel("Validation cross-entropy loss", fontsize=11)
    epoch_xticks(ax)
    ax.set_title("Validation Loss over 200 Epochs (CIFAR-100, ResNet-18)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9, loc="upper right")
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "02_val_loss.png")


def fig_gen_gap(data):
    fig, ax = plt.subplots(figsize=(11, 6))

    for key, label, color in RUNS:
        d = data[key]
        gap = smooth(d["gap"], w=10)
        ax.plot(d["epoch"], gap, color=color, lw=2.0, label=label, zorder=3)
        ax.plot(d["epoch"], d["gap"], color=color, lw=0.5, alpha=0.2, zorder=2)

    ax.set_ylabel("Generalization gap  (val loss - train loss)", fontsize=11)
    epoch_xticks(ax)
    ax.set_title("Generalization Gap over 200 Epochs",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9)
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "03_gen_gap.png")


def fig_diagnostics(data):
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    fig.suptitle("Optimizer Diagnostics over 200 Epochs (CIFAR-100)",
                 fontsize=13, fontweight="bold", color=TEXT, y=1.01)

    ax = axes[0]
    for key, label, color in RUNS:
        d = data[key]
        gn = smooth(d["grad_norm"], w=10)
        ax.plot(d["epoch"], gn,           color=color, lw=2.0, label=label, zorder=3)
        ax.plot(d["epoch"], d["grad_norm"], color=color, lw=0.5, alpha=0.2, zorder=2)
    ax.set_ylabel("Gradient norm", fontsize=11)
    ax.set_title("Gradient Norm (smoothed, w=10)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    ax = axes[1]
    for key, label, color in RUNS:
        d = data[key]
        sharpness = d["sharpness"]
        if np.all(np.isnan(sharpness)):
            continue
        sh = smooth(sharpness, w=10)
        ax.plot(d["epoch"], sh,         color=color, lw=2.0, label=label, zorder=3)
        ax.plot(d["epoch"], sharpness,  color=color, lw=0.5, alpha=0.2, zorder=2)
    ax.set_ylabel("Sharpness (SAM ascent loss delta)", fontsize=11)
    ax.set_title("XSAM Sharpness Estimate (XSAM variants only)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    ax = axes[2]
    for key, label, color in RUNS:
        d = data[key]
        un = smooth(d["update_norm"], w=10)
        ax.plot(d["epoch"], un,             color=color, lw=2.0, label=label, zorder=3)
        ax.plot(d["epoch"], d["update_norm"], color=color, lw=0.5, alpha=0.2, zorder=2)
    ax.set_ylabel("Update norm", fontsize=11)
    ax.set_title("Parameter Update Norm (smoothed, w=10)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    epoch_xticks(axes[2])
    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "04_diagnostics.png")


def fig_wall_time(data):
    labels = [label for _, label, _ in RUNS]
    colors = [color for _, _, color in RUNS]
    times  = [data[key]["elapsed_seconds"][-1] for key, _, _ in RUNS]
    times_min = [t / 60 for t in times]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.bar(labels, times_min, color=colors, width=0.55, zorder=3,
                  edgecolor=SPINE, linewidth=0.7)
    for bar, t_min, t_sec in zip(bars, times_min, times):
        h_label = f"{t_min:.0f} min" if t_min < 120 else f"{t_min/60:.1f} hr"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                h_label, ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=TEXT)

    ax.set_ylabel("Total wall-clock time (minutes)", fontsize=11)
    ax.set_title("Total Training Time per Optimizer  (200 epochs, CIFAR-100, H100)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0, max(times_min) * 1.15)
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{x:.0f}" if x < 120 else f"{x/60:.1f}h")
    )
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "05_wall_time.png")


def fig_dashboard(data):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(
        "CIFAR-100 Optimizer Comparison  |  ResNet-18  |  200 epochs  |  Batch 256  |  H100",
        fontsize=13, fontweight="bold", color=TEXT, y=1.005,
    )

    ax = axes[0, 0]
    for key, label, color in RUNS:
        d = data[key]
        ax.plot(d["epoch"], d["val_acc"], color=color, lw=1.8, label=label, zorder=3)
    ax.axhline(70.0, color=MUTED, lw=0.8, ls="--", alpha=0.6)
    ax.set_ylabel("Validation accuracy (%)", fontsize=9)
    ax.set_xlabel("Epoch", fontsize=9, labelpad=4)
    ax.set_xlim(1, 200)
    ax.set_ylim(10, 72)
    ax.set_title("Validation Accuracy", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[0, 1]
    for key, label, color in RUNS:
        d = data[key]
        ax.plot(d["epoch"], d["val_loss"], color=color, lw=1.8, label=label, zorder=3)
    ax.set_ylabel("Validation cross-entropy loss", fontsize=9)
    ax.set_xlabel("Epoch", fontsize=9, labelpad=4)
    ax.set_xlim(1, 200)
    ax.set_title("Validation Loss", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5)

    ax = axes[1, 0]
    for key, label, color in RUNS:
        d = data[key]
        ax.plot(d["epoch"], smooth(d["gap"], w=10), color=color, lw=1.8, label=label, zorder=3)
    ax.set_ylabel("Val loss - train loss", fontsize=9)
    ax.set_xlabel("Epoch", fontsize=9, labelpad=4)
    ax.set_xlim(1, 200)
    ax.set_title("Generalization Gap (smoothed)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5)

    ax = axes[1, 1]
    labels_bar = [label for _, label, _ in RUNS]
    colors_bar = [color for _, _, color in RUNS]
    times_min  = [data[key]["elapsed_seconds"][-1] / 60 for key, _, _ in RUNS]
    bars = ax.bar(labels_bar, times_min, color=colors_bar, width=0.55, zorder=3,
                  edgecolor=SPINE, linewidth=0.6)
    for bar, t in zip(bars, times_min):
        label_str = f"{t:.0f} min" if t < 120 else f"{t/60:.1f} hr"
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                label_str, ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_ylabel("Wall-clock time (minutes)", fontsize=9)
    ax.set_title("Total Training Time", fontsize=10, fontweight="bold")
    ax.yaxis.set_major_formatter(
        ticker.FuncFormatter(lambda x, _: f"{x:.0f}" if x < 120 else f"{x/60:.1f}h")
    )
    ax.set_ylim(0, max(times_min) * 1.18)

    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "00_dashboard.png")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading master_c100.csv...")
    data = load_master()
    n_epochs = {key: int(data[key]["epoch"][-1]) for key, _, _ in RUNS}
    for key, label, _ in RUNS:
        best = data[key]["val_acc"].max()
        print(f"  {label:<20} epochs={n_epochs[key]}  best_val_acc={best:.2f}%")

    jobs = [
        ("Dashboard",              fig_dashboard),
        ("Validation accuracy",    fig_val_acc),
        ("Validation loss",        fig_val_loss),
        ("Generalization gap",     fig_gen_gap),
        ("Diagnostics",            fig_diagnostics),
        ("Wall-clock time",        fig_wall_time),
    ]
    for i, (name, fn) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {name}...")
        fn(data)

    print(f"\nAll plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()