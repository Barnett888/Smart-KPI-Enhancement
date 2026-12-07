"""Plot the day-51 increment experiment using completed cohorts with observed endpoints."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from readme_figures import TREE_LINES
from fixed_origin import ROOT, TREE_MODELS, NEURAL_MODELS, load_panel

OUT = ROOT / "docs/figures"
POOL = "PooledAgeProfile"
LINES = [
    ("actual", "Observed", "#243548", "-"),
    *((model, model, color, style) for model, color, style in TREE_LINES),
    (POOL, "Pooled increments", "#007669", (0, (7, 2))),
]
PRODUCTS = {
    "CHROMEBOOK": "Chromebook",
    "COMMERCIAL NB": "Business notebook",
    "CONSUMER NB": "Consumer notebook",
    "GLOBAL DT": "Desktop",
    "SMB NB": "Small-business notebook",
}


def panel(ax, rows):
    for col, _, color, style in LINES:
        ax.plot(
            [51, *rows.day],
            100 * np.r_[rows.origin_rate.iloc[0], rows[col]],
            linestyle=style,
            color=color,
            lw=1.45,
        )
    ax.set(xlim=(51, 120), xticks=[51, 85, 120])
    ax.grid(axis="y", alpha=0.15)


def finish(fig, name, legend=True):
    if legend:
        handles = [
            Line2D([], [], label=label, color=color, ls=style)
            for _, label, color, style in LINES
        ]
        fig.legend(handles=handles, loc="outside upper center", ncols=5, frameon=False)
        fig.supylabel("Incidents per 100 devices")
        fig.supxlabel("Monitoring day")
    for ext in (("pdf", "png") if name == "increment-gallery" else ("pdf",)):
        fig.savefig(
            OUT / f"{name}.{ext}",
            dpi=150,
            metadata={"CreationDate": None} if ext == "pdf" else {},
        )
    plt.close(fig)


def main():
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "pdf.fonttype": 42,
        }
    )
    _, meta = load_panel()
    directory = ROOT / "forecasts"
    old = pd.read_parquet(directory / "multi_seed/seed-42/paths.parquet").query(
        "origin == 51"
    )
    new = pd.read_parquet(directory / "increments/paths.parquet").query("origin == 51")
    keys = ["batch", "origin", "day"]
    old = old.set_index(keys).sort_index()
    new = new.set_index(keys).sort_index()
    pd.testing.assert_index_equal(old.index, new.index)
    pd.testing.assert_series_equal(old.actual, new.actual)
    frame = old.join(new[[POOL]]).reset_index()
    end = frame.query("day == 120 and actual == actual").copy().set_index("batch")
    end["error"] = (end[POOL] - end.actual).abs()
    frame = frame[frame.batch.isin(end.index)]
    groups = frame.groupby("batch")
    # Original case plus the middle-ranked pooled error among genuinely flat outcomes.
    original = end.query(
        'YEAR==2021 and MONTH==10 and BU=="CHROMEBOOK" and SEGMENT2=="COMMERCIAL" and GEO=="AP"'
    ).index.item()
    flat = end[end.actual.eq(end.origin_rate)].sort_values(["error", "batch"])
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 2.65), layout="constrained")
    for ax, batch in zip(axes, [original, flat.index[(len(flat) - 1) // 2]]):
        row = end.loc[batch]
        panel(ax, groups.get_group(batch))
        ax.set_title(f"{PRODUCTS[row.BU]} · {row.GEO} · {row.YEAR}-{row.MONTH:02d}")
    finish(fig, "increment-contrast")

    fig, axes = plt.subplots(
        5, 3, figsize=(8.2, 8.5), sharex=True, layout="constrained"
    )
    for row_index, (product, label) in enumerate(PRODUCTS.items()):
        ordered = end[end.BU.eq(product)].sort_values(["error", "batch"])
        for ax, q in zip(axes[row_index], (0.1, 0.5, 0.9)):
            batch = ordered.index[int(np.floor(q * (len(ordered) - 1) + 0.5))]
            row = ordered.loc[batch]
            panel(ax, groups.get_group(batch))
            signed = 100 * (row[POOL] - row.actual)
            heading = f"{int(q * 100)}th percentile\n" if row_index == 0 else ""
            ax.set_title(
                f"{heading}{label} · {row.GEO}\n{row.SEGMENT2.title()} · {row.YEAR}-{row.MONTH:02d}   Δ {signed:+.3f}",
                fontsize=7.8,
                loc="left",
            )
    finish(fig, "increment-gallery")

    models = [POOL, "Persistence", *TREE_MODELS, *NEURAL_MODELS]
    errors = (
        frame[models].sub(frame.actual, axis=0).abs().groupby(frame.batch).mean() * 100
    )
    volumes = meta.loc[errors.index, "VOLUME"]
    fig, axes = plt.subplots(
        1, 3, figsize=(8.2, 3.4), sharey=True, sharex=True, layout="constrained"
    )
    for ax, (label, keep) in zip(
        axes,
        [
            ("1–100 devices", volumes <= 100),
            ("101–1,000", volumes.between(101, 1000)),
            ("Over 1,000", volumes > 1000),
        ],
    ):
        quantiles = errors.loc[keep].quantile([0.5, 0.9])
        for j, m in enumerate(models):
            a, b = quantiles[m]
            ax.plot([a, b], [j, j], color="#99b7b2", lw=2)
            ax.plot(a, j, "o", ms=4, color="#007669")
            ax.plot(b, j, "|", ms=8, color="#a54820")
        ax.set_title(f"{label}\n{keep.sum():,} batches")
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xticks([0, 0.01, 0.1, 1, 10, 100], ["0", ".01", ".1", "1", "10", "100"])
        ax.grid(axis="x", alpha=0.16)
    axes[0].set_yticks(range(len(models)), ["Pooled increments", *models[1:]])
    axes[0].invert_yaxis()
    fig.supxlabel("Daily MAE per batch (incidents per 100 devices)")
    fig.legend(
        handles=[
            Line2D([], [], marker=m, linestyle="none", color=c, label=l)
            for m, c, l in [
                ("o", "#007669", "Median"),
                ("|", "#a54820", "90th percentile"),
            ]
        ],
        loc="outside upper center",
        ncols=2,
        frameon=False,
    )
    finish(fig, "increment-volume", False)


if __name__ == "__main__":
    main()
