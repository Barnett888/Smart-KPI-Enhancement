"""Validate fold outputs and compare Chronos-2 against the common benchmark."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fixed_origin import ORIGINS, ROOT, load_panel, training_cutoff

KEY = ["batch", "origin", "day"]
SEEDS = (17, 42, 73)
FRACTIONS = (0, 10, 50, 100)


def read_runs(directory, baseline):
    metrics, selected = [], []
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
    return scores, folds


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
    scores, folds = read_runs(args.input, baseline)
    reference = ROOT / "docs/reference"
    scores.to_csv(reference / "chronos_scores.csv", index=False)
    folds.to_csv(reference / "chronos_folds.csv", index=False)


if __name__ == "__main__":
    main()
