"""Draw the ranked RQ1 heatmap from the unrounded full-horizon scores."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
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
    headings = [
        ("Mixed horizons (28, 59, 89 or 120 days)", "Issued December 31, 2024. Scoring starts January 1 and ends at batch day 120."),
        ("90-day horizon", "Observed through day 30. Scored on days 31–120."),
        ("60-day horizon", "Observed through day 60. Scored on days 61–120."),
        ("30-day horizon", "Observed through day 90. Scored on days 91–120."),
    ]
    output = ROOT / "docs/figures/issue_age_ranks"
    edges = np.cumsum([0, 75, 69, 58, 58, 55])
    centers = (edges[:-1] + edges[1:]) / 2
    previews = []
    with PdfPages(output.with_suffix(".pdf")) as pdf:
        for start in (0, 2):
            fig, axes = plt.subplots(2, 1, figsize=(6, 7.65), dpi=160)
            fig.subplots_adjust(left=.265, right=.995, top=.91, bottom=.01, hspace=.34)
            for i, ax in enumerate(axes, start=start):
                values = scores.loc[SETUPS[i]].loc[MODELS]
                ranks = values.assign(signed_rpe=values.signed_rpe.abs(), r2=-values.r2).rank(method="min")
                ax.pcolormesh(edges, np.arange(levels + 1), ranks, cmap=cmap, norm=norm, edgecolors="white", linewidth=.45)
                title, subtitle = headings[i]
                ax.text(0, 1.18, title, transform=ax.transAxes, fontsize=12, weight="bold")
                ax.text(-.35, 1.105, subtitle, transform=ax.transAxes, fontsize=9.5)
                for row, model in enumerate(MODELS):
                    for col, metric in enumerate(METRICS):
                        value = values.loc[model, metric]
                        if metric == "signed_rpe":
                            label = f"{value:+.2f}"
                        elif metric == "mape":
                            label = f"{value:.2f}"
                        else:
                            scale = 1000 if metric in ("mae", "mse") else 1
                            label = f"{scale * value:.3f}"
                        rank = ranks.loc[model, metric]
                        ax.text(centers[col], row + .5, f"{label} ({int(rank)})", ha="center", va="center",
                                fontsize=10.5, fontfamily="STIXGeneral", weight="bold" if rank <= 3 else "normal",
                                color="white" if rank <= 8 else "#10263b")
                for edge in (1, 4, 7, 11):
                    ax.axhline(edge, color="white", lw=1.4)
                ax.set_ylim(levels, 0)
                ax.set_yticks(np.arange(levels) + .5, labels)
                ax.set_xticks(centers, ["RPE %", "MAPE %", "MAE", "MSE", "$R^2$"])
                ax.xaxis.tick_top()
                ax.tick_params(length=0, pad=3, labelsize=10)
                ax.spines[:].set_visible(False)
            pdf.savefig(fig)
            fig.canvas.draw()
            previews.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
            plt.close(fig)
    preview = Image.new("RGB", (sum(page.width for page in previews), previews[0].height), "white")
    for i, page in enumerate(previews):
        preview.paste(page, (i * page.width, 0))
    preview.save(output.with_suffix(".png"))


if __name__ == "__main__":
    main()
