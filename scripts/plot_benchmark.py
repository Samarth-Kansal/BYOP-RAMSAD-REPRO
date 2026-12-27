"""Scientific figures from verified CSVs. No model execution."""

from prepare_benchmark import RESULT
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.lines import Line2D

ink = "#162d40"
blue = "#235ca7"
orange = "#b5441e"
muted = "#496173"
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": ink,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#b5c6d3",
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.axisbelow": True,
    }
)


def sweeps():
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.5), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.19, top=0.69, wspace=0.14)
    fig.text(0.024, 0.91, "How many neighbors should RAMSAD consult?", fontsize=17, weight="bold")
    fig.text(
        0.025,
        0.84,
        "Mean VUS-PR for one selected detector. Higher is better. Each marker averages all queries in that split.",
        color=muted,
    )
    for ax, scope, title in zip(
        axes,
        ["id", "fixed", "ood"],
        ["ID   ·   251 queries", "OOD   ·   fixed 251", "OOD   ·   pooled 870"],
    ):
        scores = pd.read_csv(RESULT / scope / "sweep.csv")
        ax.set_title(title, loc="left", fontsize=12, pad=10)
        ax.grid(axis="y", color="#e2e9ee")
        ax.axvline(6, ls="--", lw=1, color="#788d9b")
        for mode, label, c, m in [
            ("chronos", "Plain Chronos-2", blue, "o"),
            ("alignment", "Aligned Chronos-2", orange, "s"),
        ]:
            sub = scores[scores["mode"] == mode]
            ax.plot(sub.k, sub.mean_vus_pr, marker=m, ms=4, lw=1.9, color=c, label=label)
        ax.set_xticks(range(1, 11))
        ax.set_ylim(min(0.40, 0.05 * np.floor(scores.mean_vus_pr.min() * 20)), 0.80)
        ax.set_xlabel("Neighbor limit k")
        ax.tick_params(length=0, pad=6)
    axes[0].set_ylabel("Mean VUS-PR")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles + [Line2D([0], [0], ls="--", color="#788d9b")],
        labels + ["Default k = 6"],
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
    )
    fig.savefig(RESULT / "sweep.png", dpi=175)
    plt.close(fig)


def pilot():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.7, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    fig.subplots_adjust(left=0.08, right=0.97, bottom=0.22, top=0.72, wspace=0.34)
    fig.text(
        0.028,
        0.9,
        "Why a lower alignment loss can still give a worse detector",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.03,
        0.82,
        "Pilot with 20 historical series from NAB and Yahoo. Series 023 is held out.",
        color=muted,
    )
    losses = pd.read_csv(RESULT / "pilot/losses.csv")
    ax.set_title("1    Matching signals to descriptions", loc="left", fontsize=11)
    ax.plot(losses.epoch, losses.train_losses, color=blue, label="Training")
    ax.plot(losses.epoch, losses.val_losses, color=orange, label="Validation")
    ax.grid(axis="y", color="#e2e9ee")
    ax.set_ylabel("Contrastive loss   ↓")
    ax.set_xlabel("Training epoch")
    ax.legend(frameon=False)
    bx.set_title("2    Choosing a detector for 023", loc="left", fontsize=11)
    decision = (
        pd.read_csv(RESULT / "pilot/decisions.csv").set_index("mode").loc[["chronos", "alignment"]]
    )
    bars = bx.bar([0, 1], decision.vus, color=[blue, orange], width=0.55)
    bx.set_xticks([0, 1], ["Plain\nKMeansAD", "Aligned\nMOMENT (FT)"])
    bx.bar_label(bars, fmt="%.3f", padding=4, weight="bold")
    bx.set_ylabel("Query VUS-PR   ↑")
    bx.set_ylim(0, 0.72)
    bx.grid(axis="y", color="#e2e9ee")
    fig.text(
        0.03,
        0.035,
        "The training objective measures text matching. Only the held-out detector score answers the selection question.",
        color=muted,
    )
    fig.savefig(RESULT / "pilot.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    pilot()
    if (RESULT / "ood/sweep.csv").exists():
        sweeps()
