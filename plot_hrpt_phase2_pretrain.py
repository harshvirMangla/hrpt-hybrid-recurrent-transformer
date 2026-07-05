import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

P2_DIR  = os.path.join(os.path.dirname(__file__), "Phase2HRPTPretrainresults")
P1_DIR  = os.path.join(os.path.dirname(__file__), "Phase1HRPTresults")
OUT_DIR = os.path.join(P2_DIR, "plots")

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
    "val_loss"   : "#2563c8",
    "train_loss" : "#1a9956",
    "mtp_loss"   : "#c84820",
    "ppl"        : "#6b3ab5",
    "lr"         : "#b86800",
    "grad_norm"  : "#b52020",
    "param_norm" : "#0077a3",
    "throughput" : "#2563c8",
    "phase1"     : "#9b9bb0",
}

SMOOTH_W = 60


def load_train(path):
    rows = []
    with open(path, newline="") as fh:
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


VAL_COLS = ["step", "tokens_b", "val_loss", "val_ppl"]

def load_val(path):
    data = {c: [] for c in VAL_COLS}
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        first = next(reader)
        rows = [] if first[0].strip().lstrip("-").replace(".","").isdigit() is False else [first]
        try:
            float(first[0])
            rows = [first]
        except ValueError:
            rows = []
        for line in reader:
            rows.append(line)
    for line in rows:
        for col, val in zip(VAL_COLS, line):
            data[col].append(float(val))
    return {k: np.array(v) for k, v in data.items()}


def smooth(arr, w=SMOOTH_W):
    out = np.full_like(arr, np.nan, dtype=float)
    for i in range(len(arr)):
        lo = max(0, i - w + 1)
        out[i] = np.nanmean(arr[lo:i+1])
    return out


def apply_style(fig, axes):
    fig.set_facecolor(BG)
    flat = np.array(axes).flatten() if hasattr(axes, "__len__") else [axes]
    for ax in flat:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for sp in ax.spines.values():
            sp.set_edgecolor(SPINE)
        ax.grid(True, color=GRID, lw=0.5, ls="--", alpha=0.8, zorder=0)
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


def tok_xlabel(ax):
    ax.set_xlabel("Tokens seen (billions)", fontsize=11, labelpad=6)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved: {path}")


def fig_val(val, val1=None):
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax2 = ax1.twinx()
    twin_style(ax2)

    if val1 is not None:
        ax1.axvline(val1["tokens_b"][-1], color=SPINE, lw=0.8, ls=":", zorder=0)
        ax1.text(val1["tokens_b"][-1] + 0.02, ax1.get_ylim()[1] if ax1.get_ylim()[1] < 10 else 5.2,
                 "Phase 1 end", color=MUTED, fontsize=8, va="top")
        ax1.plot(val1["tokens_b"], val1["val_loss"],
                 color=C["phase1"], lw=1.6, marker="o", ms=4, ls="--", label="Phase 1 val loss")

    ax1.plot(val["tokens_b"], val["val_loss"],
             color=C["val_loss"], lw=2.5, marker="o", ms=6, zorder=3, label="Phase 2 val loss")
    ax2.plot(val["tokens_b"], val["val_ppl"],
             color=C["ppl"], lw=1.8, ls="--", marker="s", ms=4, alpha=0.8, label="Perplexity")

    ax1.annotate(f"{val['val_loss'][0]:.3f}",
                 xy=(val["tokens_b"][0], val["val_loss"][0]),
                 xytext=(0, 10), textcoords="offset points",
                 ha="center", color=C["val_loss"], fontsize=9, fontweight="bold")
    ax1.annotate(f"{val['val_loss'][-1]:.3f}",
                 xy=(val["tokens_b"][-1], val["val_loss"][-1]),
                 xytext=(0, 10), textcoords="offset points",
                 ha="center", color=C["val_loss"], fontsize=9, fontweight="bold")

    ax1.set_ylabel("Validation cross-entropy loss", fontsize=11, color=C["val_loss"])
    ax2.set_ylabel("Perplexity", fontsize=11, color=C["ppl"])
    ax1.tick_params(axis="y", colors=C["val_loss"])
    ax2.tick_params(axis="y", colors=C["ppl"])
    tok_xlabel(ax1)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="upper right")
    ax1.set_title("Phase 2 Validation Loss and Perplexity",
                  fontsize=13, fontweight="bold", pad=12)
    apply_style(fig, [ax1])
    fig.tight_layout()
    save(fig, "01_val_curve.png")


def fig_train_loss(tr):
    tok  = tr["tokens_b"]
    main = tr["loss_main"]
    mtp  = tr["loss_mtp"]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(tok, main,          color=C["train_loss"], lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(main),  color=C["train_loss"], lw=2.2, label="Main CE loss (smoothed)")
    ax.plot(tok, mtp,           color=C["mtp_loss"],   lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(mtp),   color=C["mtp_loss"],   lw=2.2, ls="--", label="MTP auxiliary loss (smoothed)")

    ax.set_ylabel("Cross-entropy loss", fontsize=11)
    ax.set_ylim(bottom=4.0)
    tok_xlabel(ax)
    ax.set_title("Phase 2 Train Loss  |  Main CE vs MTP Auxiliary",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9)
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "02_train_loss.png")


def fig_lr_grad(tr):
    tok = tr["tokens_b"]
    lr  = tr["lr"]
    gn  = tr["grad_norm"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    axes[0].plot(tok, lr, color=C["lr"], lw=2.0)
    axes[0].yaxis.set_major_formatter(ticker.FormatStrFormatter("%.0e"))
    axes[0].set_ylabel("Learning rate", fontsize=11)
    axes[0].set_title("Learning Rate Schedule (cosine decay tail)", fontsize=11, fontweight="bold", pad=8)

    axes[1].plot(tok, gn,          color=C["grad_norm"], lw=0.4, alpha=0.25)
    axes[1].plot(tok, smooth(gn),  color=C["grad_norm"], lw=2.2, label="Grad norm (smoothed)")
    axes[1].axhline(1.0, color=TEXT, lw=0.8, ls="--", alpha=0.45, label="Clip threshold (1.0)")
    axes[1].set_ylim(0, 2.5)
    axes[1].set_ylabel("Gradient norm", fontsize=11)
    axes[1].set_title("Gradient Norm", fontsize=11, fontweight="bold", pad=8)
    axes[1].legend(fontsize=9)

    tok_xlabel(axes[1])
    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "03_lr_gradnorm.png")


def fig_param_norm(tr):
    mask = tr["param_norm"] > 0
    tok  = tr["tokens_b"][mask]
    pn   = tr["param_norm"][mask]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(tok, pn, color=C["param_norm"], lw=2.0)
    ax.set_ylabel("L2 parameter norm", fontsize=11)
    tok_xlabel(ax)
    ax.set_title("Model Weight Norm over Phase 2", fontsize=13, fontweight="bold", pad=12)
    ax.annotate(f"Final: {pn[-1]:.1f}",
                xy=(tok[-1], pn[-1]), xytext=(-60, -15),
                textcoords="offset points",
                color=C["param_norm"], fontsize=10, fontweight="bold")
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "04_param_norm.png")


def fig_throughput(tr):
    tok  = tr["tokens_b"]
    tps  = tr["tok_per_sec"]
    mean = np.nanmean(tps)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(tok, tps,          color=C["throughput"], lw=0.5, alpha=0.25)
    ax.plot(tok, smooth(tps),  color=C["throughput"], lw=2.0,
            label=f"Mean {mean:,.0f} tok/s")
    ax.axhline(mean, color=TEXT, lw=0.7, ls="--", alpha=0.4)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}K"))
    ax.set_ylabel("Tokens per second", fontsize=11)
    tok_xlabel(ax)
    ax.set_title("Training Throughput on H100 96 GB  (Phase 2)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.legend(fontsize=9)
    apply_style(fig, [ax])
    fig.tight_layout()
    save(fig, "05_throughput.png")


def fig_combined_arc(tr1, val1, tr2, val2):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        "Full Pre-training Arc  |  Phase 1 + Phase 2  |  345M parameters  |  3.6B tokens  |  H100 96 GB",
        fontsize=13, fontweight="bold", color=TEXT, y=1.02
    )

    ax = axes[0]
    p1_end_tok = val1["tokens_b"][-1]

    ax.axvspan(0, p1_end_tok, color=C["phase1"], alpha=0.05, label="Phase 1")
    ax.axvspan(p1_end_tok, 4.0, color=C["val_loss"], alpha=0.04, label="Phase 2")
    ax.axvline(p1_end_tok, color=SPINE, lw=1.0, ls="--")
    ax.text(p1_end_tok + 0.03, 8.5, "Phase 2\nstarts", color=MUTED, fontsize=8, va="top")

    ax.plot(val1["tokens_b"], val1["val_loss"],
            color=C["phase1"], lw=2.2, marker="o", ms=5, label="Phase 1 val loss")
    ax.plot(val2["tokens_b"], val2["val_loss"],
            color=C["val_loss"], lw=2.5, marker="o", ms=5, label="Phase 2 val loss")

    # annotate start and end
    ax.annotate(f"PPL {val1['val_ppl'][0]:,.0f}",
                xy=(val1["tokens_b"][0], val1["val_loss"][0]),
                xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=8.5, color=C["phase1"], fontweight="bold")
    ax.annotate(f"PPL {val2['val_ppl'][-1]:.0f}",
                xy=(val2["tokens_b"][-1], val2["val_loss"][-1]),
                xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=8.5, color=C["val_loss"], fontweight="bold")

    ax.set_ylabel("Validation cross-entropy loss", fontsize=11)
    ax.set_xlabel("Tokens seen (billions)", fontsize=11, labelpad=6)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.set_title("Validation Loss  |  Full Arc", fontsize=11, fontweight="bold", pad=10)
    ax.legend(fontsize=9)

    ax = axes[1]
    all_tok = np.concatenate([val1["tokens_b"], val2["tokens_b"]])
    all_ppl = np.concatenate([val1["val_ppl"],  val2["val_ppl"]])

    ax.axvspan(0, p1_end_tok, color=C["phase1"], alpha=0.05)
    ax.axvspan(p1_end_tok, 4.0, color=C["val_loss"], alpha=0.04)
    ax.axvline(p1_end_tok, color=SPINE, lw=1.0, ls="--")

    ax.semilogy(val1["tokens_b"], val1["val_ppl"],
                color=C["phase1"], lw=2.2, marker="o", ms=5, label="Phase 1")
    ax.semilogy(val2["tokens_b"], val2["val_ppl"],
                color=C["val_loss"], lw=2.5, marker="o", ms=5, label="Phase 2")

    ax.annotate(f"{all_ppl[0]:,.0f}",
                xy=(all_tok[0], all_ppl[0]),
                xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=9, color=C["phase1"], fontweight="bold")
    ax.annotate(f"{all_ppl[-1]:.0f}",
                xy=(all_tok[-1], all_ppl[-1]),
                xytext=(0, 12), textcoords="offset points",
                ha="center", fontsize=9, color=C["val_loss"], fontweight="bold")

    total_reduction = all_ppl[0] / all_ppl[-1]
    ax.text(0.97, 0.94,
            f"{total_reduction:.0f}x reduction\n{all_ppl[0]:,.0f}  to  {all_ppl[-1]:.0f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=11, fontweight="bold", color=C["val_loss"],
            bbox=dict(boxstyle="round,pad=0.4", fc=PANEL, ec=SPINE, lw=1.2))

    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{int(x):,}" if x >= 1000 else str(int(x))
    ))
    ax.set_ylabel("Perplexity  (log scale)", fontsize=11)
    ax.set_xlabel("Tokens seen (billions)", fontsize=11, labelpad=6)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(0.5))
    ax.grid(True, which="both", color=GRID, lw=0.45, ls="--", alpha=0.8)
    ax.set_title("Perplexity  |  Full Arc", fontsize=11, fontweight="bold", pad=10)
    ax.legend(fontsize=9)

    apply_style(fig, axes)
    fig.tight_layout()
    save(fig, "06_combined_arc.png")


def fig_dashboard(tr, val, val1):
    tok  = tr["tokens_b"]
    main = tr["loss_main"]
    gn   = tr["grad_norm"]
    tps  = tr["tok_per_sec"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "HRPT Phase 2 Pre-training Summary  |  345M parameters  |  3.6B total tokens  |  H100 96 GB",
        fontsize=13, fontweight="bold", color=TEXT, y=1.005
    )

    ax = axes[0, 0]
    ax2 = ax.twinx(); twin_style(ax2)
    ax.plot(val1["tokens_b"], val1["val_loss"],
            color=C["phase1"], lw=1.4, marker="o", ms=3, ls="--", alpha=0.6, label="Phase 1")
    ax.plot(val["tokens_b"], val["val_loss"],
            color=C["val_loss"], lw=2.2, marker="o", ms=5, label="Phase 2 val loss")
    ax2.plot(val["tokens_b"], val["val_ppl"],
             color=C["ppl"], lw=1.6, ls="--", marker="s", ms=3.5, alpha=0.8, label="Perplexity")
    ax.set_ylabel("Val loss", fontsize=9, color=C["val_loss"])
    ax2.set_ylabel("Perplexity", fontsize=9, color=C["ppl"])
    ax.tick_params(axis="y", colors=C["val_loss"])
    ax2.tick_params(axis="y", colors=C["ppl"])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, fontsize=7, loc="upper right")
    ax.set_title("Validation Loss and Perplexity", fontsize=10, fontweight="bold")

    ax = axes[0, 1]
    ax.plot(tok, main,         color=C["train_loss"], lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(main), color=C["train_loss"], lw=2.0, label="Main CE (smoothed)")
    mtp = tr["loss_mtp"]
    ax.plot(tok, mtp,          color=C["mtp_loss"],   lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(mtp),  color=C["mtp_loss"],   lw=2.0, ls="--", label="MTP (smoothed)")
    ax.set_ylim(bottom=4.0)
    ax.set_ylabel("Loss", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_title("Train Loss Decomposition", fontsize=10, fontweight="bold")

    ax = axes[0, 2]
    ratio = mtp / np.maximum(main, 1e-9)
    ax.plot(tok, ratio,         color=MUTED,            lw=0.4, alpha=0.2)
    ax.plot(tok, smooth(ratio), color=C["param_norm"],  lw=2.0, label="MTP / main")
    ax.axhline(1.0, color=TEXT, lw=0.7, ls=":", alpha=0.4)
    ax.set_ylabel("Ratio", fontsize=9)
    ax.legend(fontsize=7)
    ax.set_title("MTP / Main Loss Ratio", fontsize=10, fontweight="bold")

    ax = axes[1, 0]
    ax.plot(tok, tr["lr"], color=C["lr"], lw=2.0)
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
    ax.plot(tok, smooth(tps),  color=C["throughput"], lw=2.0, label=f"Mean {mean_tps:,.0f} tok/s")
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


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading data...")
    tr2  = load_train(os.path.join(P2_DIR, "train.csv"))
    val2 = load_val(os.path.join(P2_DIR, "val.csv"))

    tr1  = load_train(os.path.join(P1_DIR, "phase1_train.csv"))
    val1 = load_val(os.path.join(P1_DIR, "phase1_val.csv"))

    print(f"  Phase 2 train: {len(tr2['step'])} steps  "
          f"{tr2['tokens_b'][0]:.2f}B .. {tr2['tokens_b'][-1]:.2f}B tokens")
    print(f"  Phase 2 val:   {len(val2['step'])} checkpoints  "
          f"loss {val2['val_loss'][0]:.3f} .. {val2['val_loss'][-1]:.3f}")

    jobs = [
        ("Validation curve",              lambda: fig_val(val2, val1)),
        ("Train loss decomposition",      lambda: fig_train_loss(tr2)),
        ("LR schedule and gradient norm", lambda: fig_lr_grad(tr2)),
        ("Parameter norm",                lambda: fig_param_norm(tr2)),
        ("Throughput",                    lambda: fig_throughput(tr2)),
        ("Combined Phase 1+2 arc",        lambda: fig_combined_arc(tr1, val1, tr2, val2)),
        ("Dashboard",                     lambda: fig_dashboard(tr2, val2, val1)),
    ]
    for i, (name, fn) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}] {name}...")
        fn()

    print(f"\nAll plots saved to {OUT_DIR}")


if __name__ == "__main__":
    main()