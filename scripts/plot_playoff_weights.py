import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scripts.shot_selection import OUT


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, file, title in zip(
        axes, ["game", "seven"], ["All eligible series", "Same 16 seven-game series"]
    ):
        d = pd.read_csv(OUT / f"by_{file}.csv")
        for key, label, color, marker in [
            ("series", "Series alone", "#bc5725", "s"),
            ("additive", "Matchup alone", "#203b60", "^"),
            ("blend_additive", "Blend", "#007e78", "o"),
        ]:
            ax.plot(d.game, d[key], marker=marker, label=label, color=color, linewidth=2)
        ax.set_xticks(d.game, [f"{g}\n({n})" for g, n in zip(d.game, d.rows)])
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Game forecast (team forecasts)")
    axes[0].set_ylabel("Mean absolute error (pp)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=0.79, bottom=0.20, wspace=0.12)
    fig.savefig(OUT / "game_errors.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
