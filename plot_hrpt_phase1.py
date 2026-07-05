import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import FancyArrowPatch

DATA_DIR = os.path.join(os.path.dirname(__file__), "Phase1HRPTresults")
OUT_DIR  = os.path.join(DATA_DIR, "plots")

TRAIN_COLS = [
    "step", "tokens_b", "loss", "loss_main", "loss_mtp",
    "lr", "grad_norm", "param_norm", "tok_per_sec", "mem_gb",
]

BG    = "#ffffff"
PANEL = "#f8f9fc"
GRID  = "#e2e5ec"
SPINE = "#c8cdd8"
TEXT  = "#1a1d27"
MUTED = "#7a8099"

C = {
    "val_loss"  : "#2563c8",
    "train_loss": "#1a9956",
    "mtp_loss"  : "#c84820",
    "ppl"       : "#6b3ab5",
    "lr"        : "#b86800",
    "grad_norm" : "#b52020",
    "param_norm": "#0077a3",
    "throughput": "#2563c8",
    "mem"       : "#5a6a88",
}

SMOOTH_W = 80


def load_train(fname="phase1_train.csv"):
    rows = []
    with open(os.path.join(DATA_DIR, fname), newline="") as fh:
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


def load_val(fname="phase1_val.csv"):
    data = {}
    with open(os.path.join(DATA_DIR, fname), newline="") as fh:
        for row in csv.DictReader(fh):
            for k, v in row.items():
                data.setdefault(k, []).append(float(v))
    return {k: np.array(v) for k, v in data.items()}


def smooth(arr, w=SMOOTH_W):
    out = np.full_like(arr, np.nan, dtype=float)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = np.nanmean(arr[lo:i+1])
    return out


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


def twin_style(ax2):
    ax2.set_facecolor(PANEL)
    for sp in ax2.spines.values():
        sp.set_edgecolor(SPINE)
    ax2.tick_params(colors=TEXT, labelsize=9)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved: {path}")


def token_xticks(ax):
    ax.set_xlabel("Tokens seen (billions)", fontsize=11, labelpad=6)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(0.25))


def fig_val_curve(val):
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax2 = ax1.twinx()
    twin_style(ax2)

    ax1.plot(val["tokens_b"], val["val_loss"],
             color=C["val_loss"], lw=2.5, marker="o", ms=6, zorder=3,
             label="Validation loss")
    ax2.plot(val["tokens_b"], val["val_ppl"],
             color=C["ppl"], lw=1.8, ls="--", marker="s", ms=4, alpha=0.85,
             zorder=2, label="Perplexity")

    for xv, yv, txt in [
        (val["tokens_b"][0],  val["val_loss"][0],  f"{val['val_loss'][0]:.2f}"),
        (val["tokens_b"][-1], val["val_loss"][-1], f"{val['val_loss'][-1]:.3f}"),
    ]:
        ax1.annotate(txt, xy=(xv, yv), xytext=(xv + 0.04, yv + 0.12),
                     color=C["val_loss"], fontsize=9, fontweight="bold")

    ax1.set_ylabel("Validation cross-entropy loss", fontsize=11, color=C["val_loss"])
    ax2.set_ylabel("Perplexity", fontsize=11, color=C["ppl"])
    ax1.tick_params(axis="y", colors=C["val_loss"])
    ax2.tick_params(axis="y", colors=C["ppl"])
    token_xticks(ax1)
    ax1.set_title("Phase 1 Validation Loss and Perplexity over 2B Tokens",
                  fontsize=13, fontweight="bold", pad=12)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right")
    apply_style(fig, [ax1])
    fig.tight_layout()
    save(fig, "01_val_curve.png")


def fig_train_val(tr, val):
    mask = tr["step"] >= 200
    tok  = tr["tokens_b"][mask]
    main = tr["loss_main"][mask]
    s_main = smooth(main)

    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.fill_between(tok, s_main, np.interp(tok, val["tokens_b"], val["val_loss"]),
                    alpha=0.12, color=C["val_loss"], label="Generalization gap")
    ax.plot(tok, main,   color=C["train_loss"], lw=0.5, alpha=0.25, zorder=1)
    ax.plot(tok, s_main, color=C["train_loss"], lw=2.2, label="Train loss (smoothed)", zorder=2)
    ax.plot(val["tokens_b"], val["val_loss"],
            color=C["val_loss"], lw=2.2, marker="o", ms=5,
            label="Validation loss", zorder=3)

    ax.set_ylabel("Cross-entropy loss", fontsize=11)
    token_xticks(ax)
    ax.set_ylim(bottom=4.5)
    ax.set_title("Train vs Validation Loss over Phase 1",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9)
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "02_train_val_gap.png")


def fig_loss_decomp(tr):
    mask = tr["step"] >= 200
    tok  = tr["tokens_b"][mask]
    main = tr["loss_main"][mask]
    mtp  = tr["loss_mtp"][mask]

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    ax = axes[0]
    ax.plot(tok, main, color=C["train_loss"], lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(main), color=C["train_loss"], lw=2.2, label="Main CE loss")
    ax.plot(tok, mtp,  color=C["mtp_loss"],   lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(mtp),  color=C["mtp_loss"],   lw=2.2, ls="--", label="MTP auxiliary loss")
    ax.set_ylabel("Cross-entropy loss", fontsize=11)
    ax.set_ylim(bottom=4.5)
    ax.set_title("Main CE Loss and MTP Auxiliary Loss (smoothed)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    ax = axes[1]
    ratio = mtp / np.maximum(main, 1e-9)
    ax.plot(tok, ratio,          color=MUTED,           lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(ratio),  color=C["param_norm"], lw=2.2, label="MTP / main ratio")
    ax.axhline(1.0, color=TEXT, lw=0.7, ls=":", alpha=0.4, label="Ratio = 1")
    ax.set_ylabel("MTP / main loss ratio", fontsize=11)
    ax.set_title("MTP Difficulty Relative to Main Prediction", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    token_xticks(axes[1])
    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "03_loss_decomp.png")


def fig_lr_gradnorm(tr):
    mask = tr["step"] >= 1
    tok  = tr["tokens_b"][mask]
    lr   = tr["lr"][mask]
    gn   = tr["grad_norm"][mask]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax = axes[0]
    warmup_end = tr["tokens_b"][tr["step"] <= 200][-1]
    ax.axvspan(0, warmup_end, color=C["lr"], alpha=0.07, label="Warmup region")
    ax.plot(tok, lr, color=C["lr"], lw=2.0)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0e"))
    ax.set_ylabel("Learning rate", fontsize=11)
    ax.set_title("Learning Rate Schedule (200-step warmup, cosine decay)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(tok, gn,           color=C["grad_norm"], lw=0.4, alpha=0.25)
    ax.plot(tok, smooth(gn),   color=C["grad_norm"], lw=2.2, label="Gradient norm (smoothed)")
    ax.axhline(1.0, color=TEXT, lw=0.9, ls="--", alpha=0.5, label="Clip threshold (1.0)")
    ax.set_ylabel("Gradient norm", fontsize=11)
    ax.set_ylim(bottom=0, top=2.5)
    ax.set_title("Gradient Norm (clipped at 1.0)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    token_xticks(axes[1])
    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "04_lr_gradnorm.png")


def fig_param_norm(tr):
    mask = tr["step"] >= 200
    tok  = tr["tokens_b"][mask]
    pn   = tr["param_norm"][mask]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(tok, pn, color=C["param_norm"], lw=2.0)
    ax.set_ylabel("L2 parameter norm", fontsize=11)
    token_xticks(ax)
    ax.set_title("Model Weight Norm over Training",
                 fontsize=13, fontweight="bold", pad=12)
    ax.annotate(f"Final: {pn[-1]:.1f}",
                xy=(tok[-1], pn[-1]), xytext=(tok[-1] - 0.35, pn[-1] - 15),
                color=C["param_norm"], fontsize=10, fontweight="bold")
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "05_param_norm.png")


def fig_efficiency(tr):
    mask = tr["step"] >= 200
    tok  = tr["tokens_b"][mask]
    tps  = tr["tok_per_sec"][mask]
    mem  = tr["mem_gb"][mask]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    mean_tps = np.nanmean(tps)
    ax = axes[0]
    ax.plot(tok, tps,          color=C["throughput"], lw=0.5, alpha=0.3)
    ax.plot(tok, smooth(tps),  color=C["throughput"], lw=2.0, label=f"Throughput (mean {mean_tps:,.0f} tok/s)")
    ax.axhline(mean_tps, color=TEXT, lw=0.7, ls="--", alpha=0.4)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}K"))
    ax.set_ylabel("Tokens per second", fontsize=11)
    ax.set_title("Training Throughput on H100 (96 GB)", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    mean_mem = np.nanmean(mem)
    ax = axes[1]
    ax.plot(tok, mem,          color=C["mem"], lw=0.5, alpha=0.3)
    ax.plot(tok, smooth(mem),  color=C["mem"], lw=2.0, label=f"Peak VRAM (mean {mean_mem:.1f} GB)")
    ax.axhline(mean_mem, color=TEXT, lw=0.7, ls="--", alpha=0.4)
    ax.set_ylabel("Memory allocated (GB)", fontsize=11)
    ax.set_title("Peak GPU Memory Allocation", fontsize=11, fontweight="bold", pad=8)
    ax.legend(fontsize=9)

    token_xticks(axes[1])
    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "06_efficiency.png")


def fig_dashboard(tr, val):
    mask = tr["step"] >= 200
    tok  = tr["tokens_b"][mask]
    main = tr["loss_main"][mask]
    mtp  = tr["loss_mtp"][mask]
    gn   = tr["grad_norm"][mask]
    lr   = tr["lr"][mask]
    tps  = tr["tok_per_sec"][mask]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "HRPT Phase 1 Pre-training Summary   |   345M parameters   |   2B tokens   |   H100 96 GB",
        fontsize=14, fontweight="bold", color=TEXT, y=1.005
    )

    ax = axes[0, 0]
    ax2 = ax.twinx(); twin_style(ax2)
    ax.plot(val["tokens_b"], val["val_loss"],
            color=C["val_loss"], lw=2.2, marker="o", ms=5, label="Val loss")
    ax2.plot(val["tokens_b"], val["val_ppl"],
             color=C["ppl"], lw=1.6, ls="--", marker="s", ms=3.5, label="Perplexity")
    ax.set_ylabel("Val loss", fontsize=9, color=C["val_loss"])
    ax2.set_ylabel("Perplexity", fontsize=9, color=C["ppl"])
    ax.tick_params(axis="y", colors=C["val_loss"])
    ax2.tick_params(axis="y", colors=C["ppl"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=7, loc="upper right")
    ax.set_title("Validation Loss and Perplexity", fontsize=10, fontweight="bold")

    ax = axes[0, 1]
    s_main = smooth(main)
    ax.fill_between(tok, s_main, np.interp(tok, val["tokens_b"], val["val_loss"]),
                    alpha=0.10, color=C["val_loss"])
    ax.plot(tok, main,   color=C["train_loss"], lw=0.4, alpha=0.2)
    ax.plot(tok, s_main, color=C["train_loss"], lw=2.0, label="Train (smoothed)")
    ax.plot(val["tokens_b"], val["val_loss"],
            color=C["val_loss"], lw=2.0, marker="o", ms=4, label="Validation")
    ax.set_ylim(bottom=4.5)
    ax.set_ylabel("Cross-entropy loss", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_title("Train vs Validation Loss", fontsize=10, fontweight="bold")

    ax = axes[0, 2]
    ratio = mtp / np.maximum(main, 1e-9)
    ax.plot(tok, ratio,         color=MUTED,           lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(ratio), color=C["param_norm"], lw=2.0, label="MTP / main")
    ax.axhline(1.0, color=TEXT, lw=0.7, ls=":", alpha=0.4)
    ax.set_ylabel("Ratio", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_title("MTP Auxiliary Loss Ratio", fontsize=10, fontweight="bold")

    ax = axes[1, 0]
    ax.plot(tok, lr, color=C["lr"], lw=2.0)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0e"))
    ax.set_ylabel("Learning rate", fontsize=9)
    ax.set_title("LR Schedule", fontsize=10, fontweight="bold")

    ax = axes[1, 1]
    ax.plot(tok, gn,          color=C["grad_norm"], lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(gn),  color=C["grad_norm"], lw=2.0, label="Grad norm")
    ax.axhline(1.0, color=TEXT, lw=0.7, ls="--", alpha=0.45, label="Clip = 1.0")
    ax.set_ylim(0, 2.5)
    ax.set_ylabel("Gradient norm", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_title("Gradient Norm", fontsize=10, fontweight="bold")

    mean_tps = np.nanmean(tps)
    ax = axes[1, 2]
    ax.plot(tok, tps,          color=C["throughput"], lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(tps),  color=C["throughput"], lw=2.0,
            label=f"Mean {mean_tps:,.0f} tok/s")
    ax.axhline(mean_tps, color=TEXT, lw=0.7, ls="--", alpha=0.4)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}K"))
    ax.set_ylabel("Tokens per second", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_title("H100 Throughput", fontsize=10, fontweight="bold")

    for row in axes:
        for ax in row:
            ax.set_xlabel("Tokens seen (B)", fontsize=9, labelpad=4)
    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "00_dashboard.png")


def fig_perplexity(val):
    tok = np.array(val["tokens_b"])
    ppl = np.array(val["val_ppl"])

    VOCAB      = 50_304
    FLOPS      = 6 * 345e6 * 2e9
    FLOPS_str  = f"~4.1 x 10¹18"

    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    fig.subplots_adjust(top=0.84, bottom=0.18, left=0.09, right=0.97)

    ax.axhline(VOCAB, color=GRID, lw=1.0, ls="--", zorder=1)
    ax.text(0.01, VOCAB * 1.25,
            f"Uniform random: PPL {VOCAB:,}",
            color=MUTED, fontsize=8, va="bottom", ha="left")

    for x_tok in [0.5, 1.0, 1.5]:
        ax.axvline(x_tok, color=SPINE, lw=0.7, ls=":", zorder=0)

    ax.semilogy(tok, ppl, color=C["val_loss"], lw=2.5, zorder=3,
                marker="o", ms=7, mfc=BG, mew=2.0, mec=C["val_loss"],
                solid_capstyle="round")

    key = [0, 2, 4, 8]
    for i in key:
        x, y = tok[i], ppl[i]
        ax.annotate(
            f"{y:,.0f}",
            xy=(x, y),
            xytext=(0, 12),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=9.5, fontweight="bold",
            color=C["val_loss"],
        )

    ax.text(0.97, 0.94,
            f"51x reduction\n{ppl[0]:,.0f}  to  {ppl[-1]:.0f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=12, fontweight="bold", color=C["val_loss"],
            bbox=dict(boxstyle="round,pad=0.4", fc=PANEL, ec=SPINE, lw=1.2, alpha=0.9))

    ax.set_xlim(0, 2.1)
    ax.set_ylim(100, 25_000)
    ax.set_xlabel("Tokens seen during training (billions)", fontsize=11, labelpad=6)
    ax.set_ylabel("Perplexity  (log scale)", fontsize=11, labelpad=6)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{int(x):,}" if x >= 1000 else str(int(x))
    ))
    ax.grid(True, which="both", color=GRID, lw=0.45, ls="--", alpha=0.8)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE)
    ax.tick_params(colors=TEXT, labelsize=10)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)

    ax.set_title("Perplexity vs Tokens Seen  (Phase 1 Pre-training)",
                 fontsize=15, fontweight="bold", color=TEXT, pad=10)
    fig.text(0.5, 0.89,
             "345M parameter HRPT language model  |  trained from scratch on FineWeb-Edu  |  next-token prediction",
             ha="center", fontsize=10, color=MUTED)

    fig.text(0.5, 0.04,
             f"2,048-token context window   |   AdamW + cosine LR decay   |"
             f"   1,907 gradient steps   |   H100 96 GB   |   ~4.1 × 10¹18 training FLOPs",
             ha="center", fontsize=9, color=MUTED)

    save(fig, "07_perplexity.png")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading data...")
    tr  = load_train()
    val = load_val()
    print(f"  Train rows: {len(tr['step'])}  steps {int(tr['step'][0])}..{int(tr['step'][-1])}")
    print(f"  Val rows:   {len(val['step'])}")
    print(f"  Throughput range: {tr['tok_per_sec'].min():.0f}..{tr['tok_per_sec'].max():.0f} tok/s")

    jobs = [
        ("Validation learning curve",        lambda: fig_val_curve(val)),
        ("Train vs val gap",                  lambda: fig_train_val(tr, val)),
        ("Loss decomposition (main vs MTP)",  lambda: fig_loss_decomp(tr)),
        ("LR schedule and gradient norm",     lambda: fig_lr_gradnorm(tr)),
        ("Parameter norm",                    lambda: fig_param_norm(tr)),
        ("Efficiency (throughput + memory)",  lambda: fig_efficiency(tr)),
        ("Dashboard",                         lambda: fig_dashboard(tr, val)),
        ("Perplexity from scratch",           lambda: fig_perplexity(val)),
    ]
    for i, (name, fn) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {name}...")
        fn()

    print(f"\nAll plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()