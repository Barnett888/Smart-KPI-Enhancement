"""Draw the RQ1 heat map from the unrounded scores used in Table 6.3."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from forecast_panel import ROOT

SETUPS = ["December 31", "Day 30", "Day 60", "Day 90"]
METRICS = ["signed_rpe", "mae", "mse", "r2"]
MODELS = [
    "Pooled increments", "CatBoost", "XGBoost", "LightGBM", "DeepAR", "TFT", "TiDE",
    "Chronos-3 Small, zero-shot", "Chronos-2, zero-shot", "TimesFM 2.5, zero-shot",
    "Chronos-3 Small, matched", "Chronos-3 Small, text",
    *[f"{name}, {pct}%" for name in ("Chronos-2", "TimesFM 2.5") for pct in (10, 50, 100)],
]


def main():
    data = pd.read_csv(ROOT / "docs/reference/year_end/issue_age_metrics.csv")
    scores = data.set_index(["setup", "model"])[METRICS]
    index = pd.MultiIndex.from_product([SETUPS, MODELS], names=scores.index.names)
    if not scores.index.sort_values().equals(index.sort_values()) or not np.isfinite(scores).all().all():
        raise ValueError("Expected one complete score row per model and issue setup")

    labels = [name.replace(" Small", "").replace(", zero-shot", "").replace(", matched", " · control")
              .replace(", text", " · text").replace(", ", " · ") for name in MODELS]
    levels = len(MODELS)
    cmap = ListedColormap(plt.colormaps["Blues"](np.linspace(.97, .14, levels)))
    norm = BoundaryNorm(np.arange(.5, levels + 1.5), levels)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 8.25))
    fig.subplots_adjust(left=.228, right=.986, top=.917, bottom=.085, wspace=.12, hspace=.28)
    for i, (ax, setup) in enumerate(zip(axes.flat, SETUPS)):
        ordering = scores.loc[setup].loc[MODELS].copy()
        ordering["signed_rpe"] = ordering.signed_rpe.abs()
        ordering["r2"] *= -1
        ranks = ordering.rank(method="min")
        mesh = ax.pcolormesh(ranks, cmap=cmap, norm=norm, edgecolors="white", linewidth=.45)
        ax.set_ylim(levels, 0)
        ax.set_title("Common date: Dec 31, 2024\nBatch ages 0, 31, 61 or 92 days" if i == 0 else f"Issued on monitoring day {setup.split()[1]}",
                     loc="left", fontsize=10.5, weight="bold", color="#162e44", pad=6)
        ax.set_xticks(np.arange(4) + .5, ["RPE", "MAE", "MSE", "$R^2$"])
        ax.xaxis.tick_top()
        ax.tick_params(length=0, pad=3, labelsize=9)
        ax.set_yticks(np.arange(levels) + .5, labels if i % 2 == 0 else [])
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.spines[:].set_visible(False)
        for boundary in (1, 4, 7, 10, 12):
            ax.axhline(boundary, color="white", lw=1.65)
        for row, col in zip(*np.where(ranks.to_numpy() <= 3)):
            ax.text(col + .5, row + .5, str(int(ranks.iat[row, col])),
                    ha="center", va="center", fontsize=8, weight="bold", color="white")
    cax = fig.add_axes([.365, .040, .46, .011])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[1, 3, 6, 9, 12, 15, 18])
    bar.ax.tick_params(labelsize=8, length=0, pad=2)
    bar.set_label("Rank within setup (1 = best)", fontsize=9, labelpad=1)
    bar.outline.set_visible(False)
    fig.savefig(ROOT / "docs/figures/issue_age_ranks.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
