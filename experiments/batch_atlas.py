"""Export all retrospective batch forecasts, seed-averaged errors, and a PDF index."""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fixed_origin import END, KEY, ORIGINS, ROOT, load_panel
from matplotlib.backends.backend_pdf import PdfPages

INDEX = ["batch", "origin", "day"]
TREES = ["XGBoost", "CatBoost", "LightGBM"]
NEURAL = ["TFT", "TiDE", "DeepAR"]
INCREMENTS = ["PooledAgeProfile", "AgeProfile", "PrefixPace", "Persistence"]
CHRONOS = ["Zero-shot", "10%", "50%", "100%"]
TIMESFM = [f"TimesFM 2.5, {s}" for s in CHRONOS]
C3 = ["Chronos-3 Small, Zero-shot", "Chronos-3 Small, matched", "Chronos-3 Small, text"]
FAMILIES = [
    ("Tree models", TREES),
    ("Deep learning", NEURAL),
    ("Chronos-2", CHRONOS),
    ("TimesFM 2.5", TIMESFM),
    ("Chronos-3 Small", C3),
    ("Increment baselines", INCREMENTS),
]
DISPLAY = dict(zip(TIMESFM, CHRONOS)) | dict(zip(C3, ["Zero-shot", "Matched control", "IFIR text"])) | {
    "PooledAgeProfile": "Pooled increments", "PrefixPace": "Prefix pace", "AgeProfile": "Age profile"
}
COLORS = ["#00739c", "#ba501f", "#814b90", "#4d7928"]
STYLES = ["--", "-.", ":", (0, (6, 2, 1, 2))]
OUT = ROOT / "docs/batch-results"


def collect():
    base = (
        pd.read_parquet(ROOT / "forecasts/increments/paths.parquet")
        .set_index(INDEX)
        .sort_index()
    )
    assert base.index.is_unique
    plotted = base[["actual", "origin_rate"]].copy()
    results = []

    def score(model, series, seed, show):
        assert series.index.equals(base.index) and np.isfinite(series).all()
        if show:
            plotted[model] = series
        error = (series - base.actual) * 100
        # Absolute error uses rate per 100 devices. Relative error uses per-device actual.
        by_issue = pd.DataFrame(
            {
                "daily_mae": error.abs(),
                "signed_rpe": error / base.actual.where(base.actual > 0),
            }
        )
        summary = by_issue.groupby(level=["batch", "origin"]).mean()
        summary["day120_mae"] = error.xs(END, level="day").abs()
        results.append(summary.assign(model=model, seed=seed).reset_index())

    for name in INCREMENTS:
        score(name, base[name], 0, True)
    for seed in (17, 42, 73):
        data = (
            pd.read_parquet(
                ROOT / f"forecasts/multi_seed/seed-{seed}/paths.parquet",
                columns=INDEX + ["actual", *TREES, *NEURAL],
            )
            .set_index(INDEX)
            .sort_index()
        )
        pd.testing.assert_series_equal(data.actual, base.actual)
        for name in TREES + NEURAL:
            score(name, data[name], seed, seed == 42)
    for percent, name in zip((0, 10, 50, 100), CHRONOS):
        for seed in (17,) if percent == 0 else (17, 42, 73):
            for folder, label in [("chronos_adaptation", name), ("timesfm_adaptation", f"TimesFM 2.5, {name}")]:
                parts = [
                    pd.read_parquet(
                        ROOT / f"forecasts/{folder}/{y}-{percent}-{seed}.parquet",
                        columns=INDEX + ["forecast", "actual"],
                    )
                    for y in sorted(base.YEAR.unique())
                ]
                run = pd.concat(parts).set_index(INDEX).sort_index()
                pd.testing.assert_series_equal(run.actual, base.actual)
                score(label, run.forecast, seed, seed == 42 or percent == 0)
    c3 = pd.read_parquet(ROOT / "forecasts/chronos3_small/text_paths.parquet").set_index(INDEX).sort_index()
    pd.testing.assert_series_equal(c3.actual, base.actual, check_exact=True)
    for name, column in zip(C3, ("published", "matched", "text")):
        score(name, c3[column], 17, True)
    scores = (
        pd.concat(results)
        .groupby(["batch", "origin", "model"])[
            ["daily_mae", "day120_mae", "signed_rpe"]
        ]
        .mean()
    )
    support = base.groupby(level=["batch", "origin"]).agg(
        forecast_days=("actual", "size"),
        scored_days=("actual", "count"),
        positive_days=("actual", lambda a: (a > 0).sum()),
    )
    return plotted, scores, support


def atlas(plotted, index, years):
    groups = [names for _, names in FAMILIES]
    for year, batches in index.groupby("YEAR"):
        if years and year not in years:
            continue
        directory = OUT / f"batches-{year}.pdf"
        fig, axes = plt.subplots(4, len(groups), figsize=(16.5, 9))
        fig.subplots_adjust(
            left=0.055, right=0.982, bottom=0.085, top=0.815, hspace=0.50, wspace=0.32
        )
        title = fig.text(0.025, 0.968, "", fontsize=16, weight="bold")
        subtitle = fig.text(0.025, 0.928, "", fontsize=10)
        fig.text(
            0.025,
            0.021,
            "Rates in incidents per 100 devices. Black with dots = recorded IFIR; the line ends at the last observation. Scales vary by panel. Curves start at the last known rate. Fitted models shown at seed 42.",
            fontsize=9,
        )
        lines = {}
        for j, names in enumerate(groups):
            for i, s in enumerate(ORIGINS):
                ax = axes[i, j]
                for k, name in enumerate(names):
                    (lines[i, j, name],) = ax.plot(
                        [],
                        [],
                        color=COLORS[k],
                        ls=STYLES[k],
                        lw=1.1,
                        label=DISPLAY.get(name, name),
                    )
                (lines[i, j, "actual"],) = ax.plot([], [], color="#12181e", lw=1.8, marker=".", markevery=6, ms=3)
                ax.grid(axis="y", alpha=0.18)
                ax.tick_params(labelsize=8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.set(xlim=(s, 120), xticks=[s, (s + 120) // 2, 120])
                if j == 0:
                    ax.set_ylabel(f"Issued day {s}", fontsize=9)
                if i == 3:
                    ax.set_xlabel("Monitoring day", fontsize=8)
            fig.text(
                axes[0,j].get_position().x0, 0.885, FAMILIES[j][0], fontsize=10, weight="bold"
            )
            handles = [lines[0, j, n] for n in names]
            fig.legend(
                handles=handles,
                loc="upper left",
                bbox_to_anchor=(axes[0,j].get_position().x0, 0.88),
                ncols=2,
                fontsize=7,
                frameon=False,
                handlelength=1.5,
                columnspacing=0.8,
                borderaxespad=0,
            )
        with PdfPages(directory.with_suffix(".part")) as pdf:
            for batch, row in batches.iterrows():
                title.set_text(
                    f"Batch {batch}    |    {row.BU}  /  {row.SEGMENT2}  /  {row.GEO}"
                )
                subtitle.set_text(
                    f"Delivery {year}-{row.MONTH:02d}    |    {row.devices:,} devices    |    Observed through day {row.last_day}    |    {row.atlas_page} of {len(batches)}"
                )
                block = plotted.xs(batch)
                for i, s in enumerate(ORIGINS):
                    eligible = s <= row.last_day
                    for ax in axes[i]:
                        ax.set_visible(eligible)
                    if not eligible:
                        continue
                    d = block.xs(s)
                    days = np.r_[s, d.index]
                    for j, names in enumerate(groups):
                        ax = axes[i, j]
                        for name in [*names, "actual"]:
                            lines[i, j, name].set_data(
                                days, 100 * np.r_[d.origin_rate.iloc[0], d[name]]
                            )
                        ax.relim()
                        ax.autoscale_view(scalex=False)
                pdf.savefig(fig)
        plt.close(fig)
        directory.with_suffix(".part").replace(directory)
        print(f"{year}: {len(batches)} batch pages", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        help="Render PDFs for these delivery years only.",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Rebuild the CSV tables without rendering plots.",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plotted, scores, support = collect()
    raw, _ = load_panel()
    index = (
        raw.groupby("batch")
        .first()[KEY + ["VOLUME"]]
        .rename(columns={"VOLUME": "devices"})
    )
    index["last_day"] = raw.groupby("batch").IFIR_DAY.max()
    index["atlas_file"] = "batches-" + index.YEAR.astype(str) + ".pdf"
    index["atlas_page"] = index.groupby("YEAR").cumcount() + 1
    expected = [
        (b, s) for b, end in index.last_day.items() for s in ORIGINS if s <= end
    ]
    assert list(support.index) == expected and list(support.forecast_days) == [
        END - s for _, s in expected
    ]
    assert np.array_equal(
        support.scored_days, [index.at[b, "last_day"] - s for b, s in expected]
    )
    assert scores.groupby(level=["batch", "origin"]).size().eq(sum(len(names) for _, names in FAMILIES)).all()
    index.to_csv(OUT / "index.csv")
    result = scores.join(support, on=["batch", "origin"]).join(index, on="batch")
    result.to_csv(
        OUT / "batch-scores.csv.gz",
        float_format="%.9g",
        compression={"method": "gzip", "mtime": 0},
    )
    # Equal weight per observed day within issue day, per scorable issue day within batch,
    # and finally per scorable batch. Missing measurements retain missing errors.
    per_batch = scores.groupby(level=["batch", "model"]).mean()
    wide = per_batch.daily_mae.unstack().rename(
        columns={name: f"Chronos-2 {name}" for name in CHRONOS}
    )
    index.join(wide).to_csv(OUT / "daily-mae-by-batch.csv", float_format="%.9g")
    overall = per_batch.groupby(level="model").mean()
    daily = scores.daily_mae.groupby(level=["model", "origin"]).mean().unstack()
    daily.columns = [f"day{s}_daily_mae" for s in daily.columns]
    daily.join(overall).to_csv(OUT / "summary.csv", float_format="%.9g")
    if not args.tables_only:
        atlas(plotted, index, args.years)


if __name__ == "__main__":
    main()
