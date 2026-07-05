import argparse
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

RUNS = [
    ("adamw", "AdamW", "#e07b54"),
    ("muon", "Muon", "#5b8cdb"),
    ("muon_xsam", "Muon+XSAM", "#55b98a"),
    ("htmuon_xsam", "HTMuon+XSAM", "#b87ec9"),
]
TARGET_ACC = 70.0
S = dict(
    fig_bg="#0d1117",
    ax_bg="#161b22",
    text="#e6edf3",
    grid="#30363d",
    spine="#30363d",
    legend="#21262d",
)


def load_csv(path: str) -> dict:
    data: dict = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                try:
                    data.setdefault(k, []).append(float(v))
                except (ValueError, TypeError):
                    data.setdefault(k, []).append(float("nan"))
    return data


def try_load(logs_dir, key):
    path = os.path.join(logs_dir, f"{key}.csv")
    if not os.path.exists(path):
        print(f"  [WARN] {path} not found - skipping.")
        return None
    return load_csv(path)


def style(fig, axes):
    fig.set_facecolor(S["fig_bg"])
    for ax in axes:
        ax.set_facecolor(S["ax_bg"])
        ax.tick_params(colors=S["text"])
        ax.xaxis.label.set_color(S["text"])
        ax.yaxis.label.set_color(S["text"])
        ax.title.set_color(S["text"])
        for sp in ax.spines.values():
            sp.set_edgecolor(S["spine"])
        ax.grid(True, color=S["grid"], linewidth=0.55, linestyle="--", alpha=0.65)
        lg = ax.get_legend()
        if lg:
            lg.get_frame().set_facecolor(S["legend"])
            lg.get_frame().set_edgecolor(S["spine"])
            for txt in lg.get_texts():
                txt.set_color(S["text"])


def save(fig, out_dir, name):
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved: {path}")


def plot_loss(logs_dir, out_dir):
    fig, ax = plt.subplots(figsize=(11, 6))
    for key, label, color in RUNS:
        d = try_load(logs_dir, key)
        if d is None: continue
        ax.plot(d["epoch"], d["train_loss"], color=color, lw=1.8, ls="-",
                label=f"{label} train")
        ax.plot(d["epoch"], d["val_loss"], color=color, lw=1.8, ls="--",
                label=f"{label} val")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=12)
    ax.set_title("Train vs Validation Loss: Generalization Gap by Optimizer",
                 fontsize=13, fontweight="bold", pad=14)
    ax.text(0.98, 0.97, "Solid = train  ·  Dashed = val",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color=S["text"], alpha=0.8)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(ncol=2, fontsize=8)
    style(fig, [ax]);
    fig.tight_layout()
    save(fig, out_dir, "fig_loss.png")


def plot_accuracy(logs_dir, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    for key, label, color in RUNS:
        d = try_load(logs_dir, key)
        if d is None: continue
        ax.plot(d["epoch"], d["val_acc"], color=color, lw=2.2, label=label)
    ax.axhline(TARGET_ACC, color="#ffffff", lw=0.8, ls=":",
               alpha=0.5, label=f"{TARGET_ACC}% milestone")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Validation Accuracy (%)", fontsize=12)
    ax.set_title("Validation Accuracy Comparison", fontsize=13, fontweight="bold", pad=14)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(fontsize=9)
    style(fig, [ax])
    fig.tight_layout()
    save(fig, out_dir, "fig_acc.png")


def plot_speed(logs_dir, out_dir):
    labels, times, colors, dnf = [], [], [], []
    for key, label, color in RUNS:
        d = try_load(logs_dir, key)
        if d is None: continue
        t_hit = next((e for a, e in zip(d["val_acc"], d["elapsed_seconds"])
                      if a >= TARGET_ACC), None)
        labels.append(label)
        colors.append(color)
        dnf.append(t_hit is None)
        times.append(t_hit or 0.0)

    if not labels:
        print("[WARN] No data for speed plot.")
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    xs = list(range(len(labels)))
    bars = ax.bar(xs, times, width=0.55, color=colors, zorder=3,
                  edgecolor="#ffffff22", lw=0.5)
    ymax = ax.get_ylim()[1]
    for bar, is_dnf, t in zip(bars, dnf, times):
        cx = bar.get_x() + bar.get_width() / 2
        if is_dnf:
            ax.text(cx, ymax * 0.05, "DNF", ha="center", va="bottom",
                    color="#ffffff", fontsize=12, fontweight="bold")
            bar.set_hatch("///")
            bar.set_alpha(0.5)
        else:
            ax.text(cx, t + ymax * 0.01, f"{t:.0f}s",
                    ha="center", va="bottom", color=S["text"], fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Wall-clock seconds", fontsize=12)
    ax.set_title(f"Time to Reach {TARGET_ACC:.0f}% Validation Accuracy",
                 fontsize=13, fontweight="bold", pad=14)
    style(fig, [ax])
    if ax.get_legend():
        ax.get_legend().remove()
    fig.tight_layout()
    save(fig, out_dir, "fig_speed.png")


def plot_gap(logs_dir, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    any_plotted = False
    for key, label, color in RUNS:
        d = try_load(logs_dir, key)
        if d is None: continue
        if "gap" in d:
            gap = d["gap"]
        else:
            gap = [v - t for v, t in zip(d["val_loss"], d["train_loss"])]
        ax.plot(d["epoch"], gap, color=color, lw=2.2, label=label)
        any_plotted = True
    if not any_plotted:
        print("  [WARN] No data for gap plot.");
        plt.close(fig);
        return
    ax.axhline(0, color="#ffffff", lw=0.6, ls=":", alpha=0.4)
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Val Loss v/sTrain Loss (gap)", fontsize=12)
    ax.set_title("Generalization Gap vs Epoch: Optimizer Comparison",
                 fontsize=13, fontweight="bold", pad=14)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.legend(fontsize=9)
    style(fig, [ax])
    fig.tight_layout()
    save(fig, out_dir, "fig_gap.png")


def plot_diagnostics(logs_dir, out_dir):
    panels = [
        ("grad_norm", "Avg Gradient Norm"),
        ("sharpness", "Avg Sharpness (XSAM ascent Δloss)"),
        ("spectral_top_sv", "Top Singular Value (layer4.1.conv2)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (col, ylabel) in zip(axes, panels):
        any_plotted = False
        for key, label, color in RUNS:
            d = try_load(logs_dir, key)
            if d is None or col not in d: continue
            vals = d[col]
            epochs_col = d["epoch"]
            if col == "spectral_top_sv":
                pairs = [(e, v) for e, v in zip(epochs_col, vals)
                         if not math.isnan(v)]
                if not pairs: continue
                ep_f, v_f = zip(*pairs)
            else:
                ep_f, v_f = epochs_col, vals
            ax.plot(ep_f, v_f, color=color, lw=1.8, label=label)
            any_plotted = True
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=10, fontweight="bold")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        if any_plotted:
            ax.legend(fontsize=8)

    style(fig, list(axes))
    fig.suptitle("Training Diagnostics", fontsize=13, fontweight="bold",
                 color=S["text"], y=1.02)
    fig.tight_layout()
    save(fig, out_dir, "fig_diagnostics.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-dir",
                        default=os.path.join(os.path.dirname(__file__), "logs"))
    parser.add_argument("--out-dir",
                        default=os.path.join(os.path.dirname(__file__), "results"))
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    steps = [
        ("Loss curves", plot_loss),
        ("Accuracy curves", plot_accuracy),
        ("Speed comparison", plot_speed),
        ("Generalization gap", plot_gap),
        ("Diagnostics", plot_diagnostics),
    ]
    for i, (name, fn) in enumerate(steps, 1):
        print(f"[{i}/{len(steps)}] {name} ...")
        fn(args.logs_dir, args.out_dir)

    print("\nAll figures generated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
