"""Draw the RQ1 heat map from the unrounded scores used in Table 6.3."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

from forecast_panel import ROOT

SETUPS = ["December 31", "Day 30", "Day 60", "Day 90"]
METRICS = ["signed_rpe", "mape", "mae", "mse", "r2"]
MODELS = [
    "Pooled increments", "CatBoost", "XGBoost", "LightGBM", "DeepAR", "TFT", "TiDE",
    "Chronos-3 Small, zero-shot", "Chronos-3 Small, text", "Chronos-2, zero-shot", "TimesFM 2.5, zero-shot",
    *[f"{name}, {pct}%" for name in ("Chronos-2", "TimesFM 2.5") for pct in (10, 50, 100)],
]


def main():
    data = pd.read_csv(ROOT / "docs/reference/year_end/horizon_metrics.csv")
    scores = data.loc[data.model != "Chronos-3 Small, matched"].set_index(["setup", "model"])[METRICS]
    index = pd.MultiIndex.from_product([SETUPS, MODELS], names=scores.index.names)
    if not scores.index.sort_values().equals(index.sort_values()) or not np.isfinite(scores).all().all():
        raise ValueError("Expected one complete score row per model and issue setup")

    labels = [name.replace(" Small", "").replace(", zero-shot", "")
              .replace(", text", " + text").replace(", ", " · ") for name in MODELS]
    levels = len(MODELS)
    cmap = ListedColormap(plt.colormaps["Blues"](np.linspace(.97, .14, levels)))
    norm = BoundaryNorm(np.arange(.5, levels + 1.5), levels)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(12.4, 10.8), layout="constrained")
    ax.set_aspect("equal")
    for i, setup in enumerate(SETUPS):
        values = scores.loc[setup].loc[MODELS]
        ordering = values.assign(signed_rpe=values.signed_rpe.abs(), r2=-values.r2)
        ranks = ordering.rank(method="min")
        left = i * len(METRICS)
        ax.pcolormesh(np.arange(left, left + len(METRICS) + 1), np.arange(levels + 1), ranks,
                      cmap=cmap, norm=norm, edgecolors="white", linewidth=.6)
        title = "Dec 31, 2024" if i == 0 else setup
        ax.text(left + len(METRICS) / 2, -.95, title, ha="center", va="bottom", weight="bold",
                color="#193955", fontsize=11, clip_on=False)
        for row in range(levels):
            for col, metric in enumerate(METRICS):
                value = values.iat[row, col]
                if metric == "signed_rpe":
                    label = f"{value:+.2f}"
                elif metric == "mape":
                    label = f"{value:.2f}"
                elif metric in ("mae", "mse"):
                    label = f"{1000 * value:.3f}"
                else:
                    label = f"{value:.3f}"
                rank = ranks.iat[row, col]
                ax.text(left + col + .5, row + .5, label, ha="center", va="center",
                        fontsize=6.8, weight="bold" if rank <= 3 else "normal",
                        color="white" if rank <= 9 else "#10263b")
    for edge in range(len(METRICS), len(METRICS) * len(SETUPS), len(METRICS)):
        ax.axvline(edge, color="white", lw=2.6)
    for edge in (1, 4, 7, 11):
        ax.axhline(edge, color="white", lw=1.5)
    ax.set_ylim(levels, 0)
    ax.set_yticks(np.arange(levels) + .5, labels)
    ax.set_xticks(np.arange(len(METRICS) * len(SETUPS)) + .5, ["RPE %", "MAPE %", "MAE", "MSE", "$R^2$"] * len(SETUPS))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=4, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("MAE and MSE × 1,000     ·     Darker blue = better rank within column     ·     Bold = top three",
                  fontsize=9, labelpad=10)
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / f"docs/figures/issue_age_ranks.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
