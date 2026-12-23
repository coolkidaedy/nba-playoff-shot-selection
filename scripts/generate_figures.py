import os
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "reports"
OUT = R / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(R.parent / ".venv" / "mpl-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, TEAL, GOLD, RED = "#162E48", "#007B78", "#BC580C", "#90284A"
REG = ["restricted_area", "other_paint", "midrange", "corner_three", "above_break_three"]
LABEL = ["Restricted area", "Other paint", "Midrange", "Corner three", "Above-break three"]
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#ACB9C4",
        "axes.titleweight": "bold",
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "pdf.fonttype": 42,
        "legend.frameon": False,
        "axes.axisbelow": True,
    }
)


def canvas(title, note, n=1, height=5):
    fig, axes = plt.subplots(1, n, figsize=(11, height), squeeze=False)
    fig.subplots_adjust(left=0.115, right=0.96, bottom=0.22, top=0.78, wspace=0.58)
    fig.text(0.04, 0.91, title, fontsize=17, weight="bold")
    fig.text(0.04, 0.037, note, fontsize=9.5, color="#405669")
    for ax in axes[0]:
        ax.grid(axis="y", color="#E1E8EC", lw=0.7)
    return fig, axes[0]


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def profiles():
    d = pd.read_csv(R / "unsupervised/assignments.csv")
    assert np.allclose(d[REG].sum(axis=1), 1)
    means = d.groupby("game_number")[REG].mean() * 100
    counts = d.groupby("game_number").size()
    fig, (ax,) = canvas(
        "Where opponents shot across playoff games",
        "2015–16 to 2022–23   •   Mean share per verified team-game, excluding backcourt shots. Only longer series reach Games 5–7.",
    )
    fig.subplots_adjust(left=0.22)
    ax.grid(False)
    ax.imshow(means.T, aspect="auto", cmap="Blues", vmin=0, vmax=40)
    for i, j in np.ndindex(means.T.shape):
        v = means.iloc[j, i]
        ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color="white" if v > 23 else NAVY)
    ax.set_yticks(range(5), LABEL)
    ax.set_xticks(range(7), [f"Game {g}\nn={counts[g]}" for g in means.index])
    save(fig, "01_regions")
    ratios = pd.read_csv(R / "unsupervised/pca_variance.csv").variance
    fig, (a, b) = canvas(
        "Two overlapping shot profiles emerge in playoff games",
        f"{len(d):,} development team-games   •   K-means used all five standardized shares. The first two components show {ratios[:2].sum():.1%} of variation.",
        n=2,
    )
    for k, color in [(1, TEAL), (2, GOLD)]:
        sub = d[d.kmeans_2.eq(k)]
        a.scatter(sub.PC1, sub.PC2, s=8, alpha=0.48, color=color, marker="o" if k == 1 else "^")
        b.barh(
            np.arange(5) + (k - 1.5) * 0.36,
            sub[REG].mean() * 100,
            height=0.33,
            color=color,
            label=f"Group {k} (n={len(sub)})",
        )
    a.set(xlabel=f"PC1 ({ratios[0]:.1%})", ylabel=f"PC2 ({ratios[1]:.1%})")
    b.set_yticks(range(5), LABEL, fontsize=9)
    b.invert_yaxis()
    b.set_xlabel("Mean share of attempts (%)")
    b.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=10)
    save(fig, "02_profiles")


def tensor():
    d = (
        pd.read_csv(R / "robustness/tensor_comparison.csv")
        .drop_duplicates("sample")
        .set_index("sample")
    )
    fig, (a, b) = canvas(
        "The early–late split persists after home-court adjustment",
        "114 development series   •   Weights describe a time contrast. The venue adjustment estimates one shared effect per region.",
        n=2,
    )
    for name, label, color, style in [
        ("original", "Original", NAVY, "o-"),
        ("adjusted", "Adjusted", GOLD, "s--"),
    ]:
        row = d.loc[name]
        a.plot(
            range(1, 5),
            row[[f"game_{i}" for i in range(1, 5)]],
            style,
            label=label,
            color=color,
            lw=2,
        )
    a.axhline(0, color="#8999AA")
    a.set(
        xticks=range(1, 5),
        xlabel="Game in series",
        ylabel="Leading time component weight",
        ylim=(-0.8, 0.85),
    )
    a.legend(loc="lower left", fontsize=9)
    ci = pd.read_csv(R / "robustness/tensor_intervals.csv").set_index("measure").loc[REG]
    b.axvline(0, color="#8999AA")
    b.errorbar(
        ci.estimate,
        range(5),
        xerr=[ci.estimate - ci.lower, ci.upper - ci.estimate],
        fmt="o",
        color=TEAL,
        capsize=4,
    )
    b.set_yticks(range(5), LABEL, fontsize=9)
    b.invert_yaxis()
    b.set_xlabel("Home minus away (percentage points)")
    b.set_title("Opponent shot shares · 95% intervals", fontsize=11)
    save(fig, "03_home_court")


def main():
    from scripts import robustness
    from threadpoolctl import threadpool_limits

    OUT.mkdir(parents=True, exist_ok=True)
    robustness.OUT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        robustness.tensor()
    profiles()
    tensor()


if __name__ == "__main__":
    main()
