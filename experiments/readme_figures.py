"""Render the two README figures from a completed fixed-origin benchmark."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import pandas as pd

from fixed_origin import DATA, ROOT
from multi_seed import OUTPUT

DEST = ROOT / "docs" / "figures"
COHORT = 'YEAR == 2021 and MONTH == 10 and BU == "CHROMEBOOK" and SEGMENT2 == "COMMERCIAL" and GEO == "AP"'


def save(fig, name):
    for extension in ("pdf", "png"):
        metadata = {"CreationDate": None} if extension == "pdf" else {}
        fig.savefig(DEST / f"{name}.{extension}", dpi=150, metadata=metadata)
    plt.close(fig)


def example():
    observed = (
        pd.read_csv(DATA, keep_default_na=False).query(COHORT).sort_values("IFIR_DAY")
    )
    path = (
        pd.read_parquet(OUTPUT / "seed-42" / "paths.parquet")
        .query(COHORT)
        .query("origin == 51")
        .sort_values("day")
    )
    history = observed[observed.IFIR_DAY <= 51]
    fig, ax = plt.subplots(figsize=(8.4, 3.25), layout="constrained")
    ax.axvspan(51, 120, color="#eef5f5")
    ax.plot(
        history.IFIR_DAY,
        history.IFIR_RATE * 100,
        color="#1e3448",
        label="Available at issue",
    )
    for column, color, style, label in [
        ("actual", "#127266", "-", "Later observations"),
        ("LightGBM", "#a64618", "--", "LightGBM forecast"),
    ]:
        ax.plot(
            [51, *path.day],
            [history.IFIR_RATE.iloc[-1] * 100, *(path[column] * 100)],
            color=color,
            linestyle=style,
            label=label,
        )
    ax.axvline(51, color="#677682", linewidth=1, linestyle=":")
    ax.set(
        xlim=(0, 120),
        xticks=[0, 21, 51, 82, 110, 120],
        xlabel="Monitoring day",
        ylabel="Incidents per 100 devices",
    )
    ax.set_title(
        "A day-51 forecast for one Chromebook batch", loc="left", weight="bold"
    )
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.18)
    save(fig, "forecast-example")


def comparison():
    metrics = pd.read_csv(OUTPUT / "metrics_summary.csv")
    order = [
        "Persistence",
        "ConstrainedPersistence",
        "CatBoost",
        "XGBoost",
        "LightGBM",
        "DeepAR",
        "TFT",
        "TiDE",
    ]
    values = (
        metrics.pivot(index="model", columns="origin", values="mae_mean").loc[order] * 100
    )
    spread = metrics.pivot(index="model", columns="origin", values="mae_std").loc[order] * 100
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
        [s.replace("ConstrainedPersistence", "Constrained persistence") for s in order],
    )
    ax.set_xlabel("Last observed day at forecast issue")
    ax.set_title(
        "MAE across seeds (mean ± SD)  ·  incidents per 100 devices", loc="left", weight="bold"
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
