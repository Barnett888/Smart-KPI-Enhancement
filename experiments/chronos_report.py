"""Validate fold outputs and compare Chronos-2 against the common benchmark."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fixed_origin import ORIGINS, ROOT, load_panel, training_cutoff

KEY = ["batch", "origin", "day"]
SEEDS = (17, 42, 73)
FRACTIONS = (0, 10, 50, 100)
NAMES = ["Zero-shot", "10%", "50%", "100%"]
COLORS = ["#81559c", "#1c8b86", "#be7925", "#17649c"]


def read_runs(directory, baseline):
    metrics, selected, examples = [], [], {}
    raw, _ = load_panel()
    for pct in FRACTIONS:
        for seed in (17,) if pct == 0 else SEEDS:
            runs = []
            for year in sorted(baseline.YEAR.unique()):
                stem = directory / f"{year}-{pct}-{seed}"
                run = pd.read_parquet(stem.with_suffix(".parquet"))
                assert run.seed.eq(seed).all() and run.percent.eq(pct).all()
                assert baseline.loc[baseline.YEAR.eq(year)].index.equals(
                    run.set_index(KEY).sort_index().index
                )
                runs.append(run)
                if pct:
                    ids = pd.read_csv(stem.with_suffix(".csv"))
                    full = pd.read_csv(directory / f"{year}-100-{seed}.csv")
                    assert ids.batch.is_unique and (ids.training_days >= 2).all()
                    assert (
                        full.iloc[: int(np.ceil(len(full) * pct / 100))]
                        .reset_index(drop=True)
                        .equals(ids)
                    )
                    cutoff = training_cutoff(raw, year)
                    valid = raw.loc[raw.report_date <= cutoff].groupby("batch").size()
                    valid = valid[valid >= 2]
                    assert pd.Index(full.batch).sort_values().equals(valid.index)
                    assert ids.cutoff.eq(str(cutoff.date())).all()
                    np.testing.assert_array_equal(
                        ids.training_days, valid.loc[ids.batch]
                    )
                    selected.append(
                        [
                            year,
                            pct,
                            seed,
                            len(ids),
                            ids.training_days.sum(),
                            ids.cutoff.iloc[0],
                        ]
                    )
            frame = pd.concat(runs).set_index(KEY).sort_index()
            assert baseline.index.equals(frame.index) and baseline.actual.equals(
                frame.actual
            )
            expected = (
                frame.raw.clip(lower=baseline.origin_rate)
                .groupby(level=KEY[:2])
                .cummax()
            )
            np.testing.assert_array_equal(frame.forecast, expected)
            prev = (
                frame.forecast.groupby(level=KEY[:2])
                .shift()
                .fillna(baseline.origin_rate)
            )
            assert np.isfinite(frame.forecast).all() and frame.forecast.ge(prev).all()
            for origin in ORIGINS:
                g = frame.xs(origin, level="origin")
                e = g.forecast - g.actual
                positive = g.actual > 0
                endpoint = e.xs(120, level="day").dropna()
                metrics.append(
                    [
                        pct,
                        seed,
                        origin,
                        e.count(),
                        len(endpoint),
                        100 * e.abs().mean(),
                        100 * endpoint.abs().mean(),
                        100 * (e[positive] / g.actual[positive]).mean(),
                    ]
                )
            if pct == 0 or seed == 42:
                examples[pct] = frame.xs(51, level="origin").forecast
    scores = pd.DataFrame(
        metrics,
        columns=[
            "percent",
            "seed",
            "origin",
            "observations",
            "endpoints",
            "daily_mae",
            "endpoint_mae",
            "signed_rpe",
        ],
    )
    folds = pd.DataFrame(
        selected,
        columns=["year", "percent", "seed", "batches", "training_rows", "cutoff"],
    )
    return scores, folds, examples


def compare(scores, reference, output):
    trees = pd.read_csv(reference / "metrics_summary.csv").merge(
        pd.read_csv(reference / "endpoint_metrics_summary.csv"), on=["origin", "model"]
    )
    deterministic = pd.read_csv(reference / "increment_metrics.csv").merge(
        pd.read_csv(reference / "increment_endpoints.csv"), on=["origin", "model"]
    )
    main_models = [
        "PooledAgeProfile",
        "AgeProfile",
        "PrefixPace",
        "Persistence",
        "XGBoost",
        "CatBoost",
        "LightGBM",
        "TFT",
        "TiDE",
        "DeepAR",
    ]
    summary = scores.groupby(["percent", "origin"]).mean(numeric_only=True)
    fig, axes = plt.subplots(
        1, 2, figsize=(7.4, 4.8), layout="constrained", sharey=True
    )
    for ax, metric, title in zip(
        axes, ["daily_mae", "endpoint_mae"], ["Daily MAE", "Day-120 MAE"]
    ):
        col = "mae" if metric == "daily_mae" else "day120_mae"
        comp = pd.concat(
            [
                trees.set_index(["model", "origin"])[col + "_mean"],
                deterministic.set_index(["model", "origin"])[col],
            ]
        )
        comp = (
            comp[~comp.index.duplicated(keep="last")]
            .unstack()
            .loc[main_models, list(ORIGINS)]
            * 100
        )
        values = np.vstack(
            [summary[metric].unstack().loc[list(FRACTIONS), list(ORIGINS)], comp]
        )
        # Shade ranks within each column so the largest neural errors do not hide close comparisons.
        ranks = pd.DataFrame(values).rank(axis=0, method="min").to_numpy()
        ax.imshow(ranks, cmap="Blues_r", vmin=-1, vmax=len(values) + 1, aspect="auto")
        for row, col_idx in np.ndindex(values.shape):
            ax.text(
                col_idx,
                row,
                f"{values[row, col_idx]:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if ranks[row, col_idx] <= 5 else "#152837",
            )
        ax.set(
            xticks=range(4),
            xticklabels=ORIGINS,
            xlabel="Forecast issue day",
            title=title,
        )
        ax.axhline(3.5, color="white", lw=2)
    axes[0].set_yticks(
        range(len(values)),
        [f"Chronos-2 {n}" for n in NAMES]
        + ["Pooled increments", "Age profile", "Prefix pace"]
        + main_models[3:],
    )
    fig.savefig(output / "chronos-comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def line(ax, series, origin_rate, label, color, style="-"):
    ax.plot(
        [51, *series.index],
        100 * np.r_[origin_rate, series],
        label=label,
        color=color,
        ls=style,
        lw=1.4,
    )


def plot_batches(baseline, examples, tree_path, output):
    data = baseline.xs(51, level="origin")
    end = data.xs(120, level="day").dropna(subset="actual")
    ordered = (
        (end.PooledAgeProfile - end.actual)
        .abs()
        .sort_index()
        .sort_values(kind="stable")
    )
    trees = pd.read_parquet(tree_path, filters=[("origin", "=", 51)]).set_index(
        ["batch", "day"]
    )
    fig = plt.figure(figsize=(8.2, 4.9), layout="constrained")
    grid = fig.add_gridspec(4, 3, height_ratios=[1, 0.12, 1, 0.12])
    axes = np.empty((2, 3), dtype=object)
    for j in range(3):
        axes[0, j] = fig.add_subplot(grid[0, j])
        axes[1, j] = fig.add_subplot(grid[2, j])
        axes[0, j].tick_params(labelbottom=False)
    for j, q in enumerate((0.1, 0.5, 0.9)):
        batch = ordered.index[int(np.floor(q * (len(ordered) - 1) + 0.5))]
        d = data.xs(batch)
        row = d.iloc[0]

        for ax in axes[:, j]:
            line(ax, d.actual, row.origin_rate, "Observed", "#141c22")
            ax.grid(axis="y", alpha=0.16)
        for pct, name, color, style in zip(
            FRACTIONS, NAMES, COLORS, ["--", ":", "-.", "-"]
        ):
            line(
                axes[0, j],
                examples[pct].xs(batch).reindex(d.index),
                row.origin_rate,
                name,
                color,
                style,
            )
        ax = axes[1, j]
        line(
            ax,
            examples[100].xs(batch).reindex(d.index),
            row.origin_rate,
            "Chronos-2 100%",
            COLORS[-1],
        )
        line(
            ax,
            d.PooledAgeProfile,
            row.origin_rate,
            "Pooled increments",
            "#0a8777",
            "--",
        )
        for model, color, style in zip(
            ["XGBoost", "CatBoost", "LightGBM"],
            ["#b06521", "#974e86", "#586a91"],
            [":", "-.", "--"],
        ):
            line(
                ax,
                trees.xs(batch)[model].reindex(d.index),
                row.origin_rate,
                model,
                color,
                style,
            )
        axes[0, j].set_title(
            f"{int(q * 100)}th percentile · {row.GEO}\n{row.BU} · {row.YEAR}-{row.MONTH:02}",
            fontsize=9,
        )
        ax.set(xticks=[51, 85, 120], xlabel="Monitoring day")
    for ax in axes[:, 0]:
        ax.set_ylabel("Incidents per 100 devices")
    for row in range(2):
        legend_ax = fig.add_subplot(grid[2 * row + 1, :])
        legend_ax.axis("off")
        handles, labels = axes[row, 0].get_legend_handles_labels()
        legend_ax.legend(
            handles,
            labels,
            loc="center",
            ncol=len(handles),
            frameon=False,
            fontsize=8,
            columnspacing=1.3,
        )
    fig.savefig(output / "chronos-batches.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=ROOT / "forecasts" / "chronos_adaptation"
    )
    args = parser.parse_args()
    baseline = (
        pd.read_parquet(ROOT / "forecasts/increments/paths.parquet")
        .set_index(KEY)
        .sort_index()
    )
    scores, folds, examples = read_runs(args.input, baseline)
    reference = ROOT / "docs/reference"
    output = ROOT / "docs/figures"
    scores.to_csv(reference / "chronos_scores.csv", index=False)
    folds.to_csv(reference / "chronos_folds.csv", index=False)
    compare(scores, reference, output)
    plot_batches(
        baseline, examples, ROOT / "forecasts/multi_seed/seed-42/paths.parquet", output
    )


if __name__ == "__main__":
    main()
