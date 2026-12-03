"""Render the two README figures from a completed fixed-origin benchmark."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LogNorm
import pandas as pd

from fixed_origin import DATA, ROOT
from multi_seed import OUTPUT

DEST = ROOT / "docs" / "figures"
TREE_LINES = [
    ("LightGBM", "#b45720", "--"),
    ("XGBoost", "#74429b", ":"),
    ("CatBoost", "#397db5", (0, (5, 2, 1, 2))),
]
BATCH_PAIRS = [
    (
        "Chromebook · Asia Pacific",
        "CHROMEBOOK",
        "COMMERCIAL",
        "AP",
        (2021, 10),
        (2025, 2),
    ),
    ("Desktop · EMEA", "GLOBAL DT", "COMMERCIAL", "EMEA", (2021, 11), (2025, 3)),
    (
        "Consumer notebook · North America",
        "CONSUMER NB",
        "CONSUMER",
        "NA",
        (2021, 10),
        (2025, 4),
    ),
    (
        "Business notebook · Brazil",
        "COMMERCIAL NB",
        "COMMERCIAL",
        "BRAZIL",
        (2021, 10),
        (2025, 5),
    ),
]


def save(fig, name):
    for extension in ("pdf", "png"):
        metadata = {"CreationDate": None} if extension == "pdf" else {}
        fig.savefig(DEST / f"{name}.{extension}", dpi=150, metadata=metadata)
    plt.close(fig)


def example():
    key = ["BU", "SEGMENT2", "GEO", "YEAR", "MONTH"]
    source = OUTPUT / "seed-42"
    observed = pd.read_csv(DATA, keep_default_na=False).groupby(key)
    past = pd.read_parquet(source / "paths.parquet").query("origin == 51").groupby(key)
    latest = pd.read_parquet(source / "latest.parquet").groupby(key)
    fig, axes = plt.subplots(
        4, 2, figsize=(9.6, 8.4), layout="constrained", sharex=True
    )
    for row, (label, product, segment, region, older, newer) in enumerate(BATCH_PAIRS):
        for col, (date, forecasts) in enumerate([(older, past), (newer, latest)]):
            batch = (product, segment, region, *date)
            records = observed.get_group(batch).sort_values("IFIR_DAY")
            path = forecasts.get_group(batch).sort_values("day")
            origin = int(path.origin.iloc[0])
            history = records.loc[records.IFIR_DAY <= origin]
            future = records.loc[records.IFIR_DAY >= origin]
            ax = axes[row, col]
            ax.axvspan(origin, 120, color="#edf3f3")
            ax.axvline(origin, color="#82969a", lw=0.8, ls=":")
            ax.plot(history.IFIR_DAY, 100 * history.IFIR_RATE, color="#1e3448", lw=2)
            ax.plot(future.IFIR_DAY, 100 * future.IFIR_RATE, color="#127266", lw=2)
            for model, color, style in TREE_LINES:
                ax.plot(
                    [origin, *path.day],
                    [100 * history.IFIR_RATE.iloc[-1], *(100 * path[model])],
                    color=color,
                    ls=style,
                    lw=1.6,
                )
            title = f"{label}  ·  {date[0]}-{date[1]:02d}"
            if row == 0:
                heading = ("Completed batches", "Open batches")[col]
                title = f"{heading}\n{title}"
            ax.set_title(title, loc="left", fontsize=10)
            ax.scatter(
                origin,
                100 * history.IFIR_RATE.iloc[-1],
                s=17,
                facecolor="white",
                edgecolor="#1e3448",
                zorder=4,
            )
            ax.text(
                0.02,
                0.94,
                f"Issued day {origin}",
                transform=ax.transAxes,
                va="top",
                fontsize=8,
            )
            ax.set(xlim=(0, 120), xticks=[0, 30, 60, 90, 120], ylim=(0, None))
            ax.grid(axis="y", alpha=0.18)
    for ax in axes[-1]:
        ax.set_xlabel("Monitoring day")
    fig.supylabel("Cumulative incidents per 100 devices")
    fig.legend(
        handles=[
            Line2D([], [], color=color, ls=style, label=name)
            for color, style, name in [
                ("#1e3448", "-", "Available at issue"),
                ("#127266", "-", "Later observations"),
                *((color, style, model) for model, color, style in TREE_LINES),
            ]
        ],
        loc="outside lower center",
        ncols=5,
        frameon=False,
    )
    save(fig, "forecast-example")


def comparison():
    metrics = pd.read_csv(OUTPUT / "metrics_summary.csv")
    order = [
        "Persistence",
        "CatBoost",
        "XGBoost",
        "LightGBM",
        "DeepAR",
        "TFT",
        "TiDE",
    ]
    values = (
        metrics.pivot(index="model", columns="origin", values="mae_mean").loc[order]
        * 100
    )
    spread = (
        metrics.pivot(index="model", columns="origin", values="mae_std").loc[order]
        * 100
    )
    fig, ax = plt.subplots(figsize=(8.6, 4.2), layout="constrained")
    colors = plt.get_cmap("Blues")
    scale = LogNorm(values.min().min(), values.max().max())
    ax.imshow(values, aspect="auto", norm=scale, cmap=colors)
    for i, row in enumerate(values.to_numpy()):
        for j, value in enumerate(row):
            ax.text(
                j,
                i,
                f"{value:.3f} ± {spread.iloc[i, j]:.3f}",
                fontsize=9,
                ha="center",
                va="center",
                color="white" if scale(value) > 0.60 else "#152c40",
            )
    ax.set_xticks(range(len(values.columns)), [f"Day {day}" for day in values.columns])
    ax.set_yticks(
        range(len(order)),
        order,
    )
    ax.set_xlabel("Last observed day at forecast issue")
    ax.set_title(
        "MAE across seeds (mean ± SD)  ·  incidents per 100 devices",
        loc="left",
        weight="bold",
    )
    save(fig, "model-errors")


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.labelcolor": "#22384a",
            "text.color": "#192e40",
            "pdf.fonttype": 42,
        }
    )
    example()
    comparison()
