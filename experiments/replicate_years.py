"""Matched two-year evaluation at four issue setups for the focused RQ3 comparison."""
import argparse
from itertools import combinations

import numpy as np
import pandas as pd

from fixed_origin import forecast_cases
from forecast_panel import COMPARISON_AGES, DEFAULT_SEEDS, END, ROOT, load_panel, training_cutoff, year_end_cases

CACHE = ROOT / ".cache/year-end/replication-2023"
REF = ROOT / "docs/reference"
OUT = REF / "year_replication"
POOLED = "Pooled increments"
TREE = "CatBoost (fixed)"
FOUNDATIONS = [f"{family}, {mode}" for family in ("Chronos-2", "TimesFM 2.5")
               for mode in ("zero-shot", "100%")]
MODELS = [POOLED, TREE, *FOUNDATIONS]
METRICS = ["mae", "mse", "r2", "signed_rpe"]
YEARS = [2023, 2024]
SETUPS = ["December 31", *[f"Day {age}" for age in COMPARISON_AGES]]


def trees(horizon=False):
    raw, meta = load_panel()
    CACHE.mkdir(exist_ok=True, parents=True)
    parts = []
    for year in YEARS:
        train = raw.loc[raw.report_date <= training_cutoff(raw, year)]
        panel = raw.loc[raw.YEAR == year]
        snapshot = year_end_cases(panel, year)
        fixed = pd.concat([snapshot.assign(origin=age) for age in COMPARISON_AGES], ignore_index=True)
        fixed["scenario"] = fixed.index
        for cases, is_snapshot in [(snapshot, True), (fixed, False)]:
            for seed in DEFAULT_SEEDS:
                paths = forecast_cases(train, panel, meta, cases, ["CatBoost"], 0, seed + year,
                                       tree_seed=seed, tree_settings=dict(max_depth=5, n_estimators=128, learning_rate=.05))
                if horizon:
                    directory = ROOT / ".cache/horizon" / str(year)
                    directory.mkdir(parents=True, exist_ok=True)
                    paths.rename(columns={"CatBoost": "forecast"})[["batch", "origin", "day", "forecast"]].to_parquet(
                        directory / f"{TREE}_{seed}_{not is_snapshot}.parquet", index=False)
                    continue
                end = paths.loc[paths.day.eq(END), ["batch", "origin", "actual", "CatBoost"]]
                setup = SETUPS[0] if is_snapshot else "Day " + end.origin.astype(str)
                parts.append(end.rename(columns={"CatBoost": "forecast"}).assign(
                    year=year, setup=setup, model=TREE, seed=seed))
    if not horizon:
        pd.concat(parts, ignore_index=True).to_parquet(CACHE / "fixed_tree.parquet", index=False)


def endpoints():
    pooled = pd.read_parquet(REF / "pooling_ablation/endpoints.parquet").query("year in @YEARS")
    pooled = pooled.rename(columns={"partial": "forecast", "age": "origin"}).assign(model=POOLED, seed=0)
    parts = [pooled, pd.read_parquet(CACHE / "fixed_tree.parquet")]
    for fixed in [False, True]:
        file = "fixed_age_endpoints.parquet" if fixed else "endpoints.parquet"
        published = pd.read_parquet(REF / "year_end" / file).query("model in @FOUNDATIONS")
        if not fixed:
            published["setup"] = SETUPS[0]
        parts.append(published.assign(year=2024))
        directory = CACHE / "fixed-ages" if fixed else CACHE
        for model in FOUNDATIONS:
            for seed in DEFAULT_SEEDS:
                rows = pd.read_csv(directory / f"{model}_endpoints_{seed}.csv")
                assert rows.model.eq(model).all() and rows.seed.eq(seed).all() and rows.day.eq(END).all()
                setup = "Day " + rows.origin.astype(str) if fixed else SETUPS[0]
                parts.append(rows.assign(year=2023, setup=setup))
    columns = ["year", "setup", "model", "seed", "batch", "origin", "actual", "forecast"]
    return pd.concat([frame[columns] for frame in parts], ignore_index=True).sort_values(columns[:5])


def summarize():
    raw, _ = load_panel()
    data = endpoints()
    scores, intervals = [], []
    for year in YEARS:
        panel = raw.loc[raw.YEAR == year]
        cases = year_end_cases(panel, year).set_index("batch")
        observations = panel.pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE").loc[cases.index]
        truth = observations[END].to_numpy()
        assert np.isfinite(truth).all()
        positive = truth > 0
        rng = np.random.default_rng(42)
        draws = rng.integers(len(truth), size=(5000, len(truth)))
        positive_draws = draws if positive.all() else rng.integers(positive.sum(), size=(5000, positive.sum()))
        for setup in SETUPS:
            sample = data.loc[(data.year == year) & (data.setup == setup)]
            origins = cases.origin.to_numpy() if setup == SETUPS[0] else np.full(len(truth), int(setup.split()[1]))
            anchors = observations.to_numpy()[np.arange(len(truth)), origins]
            estimates, boot = {}, {}
            for model in MODELS:
                forecasts = sample.loc[sample.model.eq(model)]
                seeds = (0,) if model == POOLED else DEFAULT_SEEDS
                assert set(forecasts.seed) == set(seeds)
                loss = []
                for seed in seeds:
                    rows = forecasts.loc[forecasts.seed.eq(seed)].set_index("batch").sort_index()
                    pd.testing.assert_index_equal(rows.index, cases.index)
                    np.testing.assert_array_equal(rows.origin, origins)
                    np.testing.assert_allclose(rows.actual, truth, atol=1e-14, rtol=0)
                    assert np.isfinite(rows.forecast).all() and (rows.forecast >= anchors - 1e-12).all()
                    loss.append(rows.forecast.to_numpy() - truth)
                errors = np.asarray(loss)
                # Average each batch's losses across seeds before resampling whole batches.
                absolute = np.abs(errors).mean(axis=0)
                squared = (errors**2).mean(axis=0)
                relative = (100 * errors[:, positive] / truth[positive]).mean(axis=0)
                mse = squared.mean()
                estimates[model] = np.array([absolute.mean(), mse, 1 - mse / truth.var(), relative.mean()])
                mse_draws = squared[draws].mean(axis=1)
                variance = truth[draws].var(axis=1)
                boot[model] = np.column_stack((absolute[draws].mean(axis=1), mse_draws,
                    1 - mse_draws / np.where(variance > 0, variance, np.nan), relative[positive_draws].mean(axis=1)))
            values = pd.DataFrame.from_dict(estimates, orient="index", columns=METRICS)
            losses = values.assign(r2=-values.r2, signed_rpe=values.signed_rpe.abs())
            for model in MODELS:
                dominated = (losses.le(losses.loc[model]).all(axis=1) & losses.lt(losses.loc[model]).any(axis=1)).any()
                scores.append(dict(year=year, setup=setup, model=model, batches=len(truth), positive=positive.sum(),
                                   nondominated=not dominated, **values.loc[model].to_dict()))
            for a, b in combinations(MODELS, 2):
                diff = boot[a] - boot[b]
                diff[:, 3] = abs(boot[a][:, 3]) - abs(boot[b][:, 3])
                point = estimates[a] - estimates[b]
                point[3] = abs(estimates[a][3]) - abs(estimates[b][3])
                for k, metric in enumerate(["mae", "mse", "r2", "abs_signed_rpe"]):
                    lower, upper = np.nanquantile(diff[:, k], [.025, .975])
                    intervals.append(dict(year=year, setup=setup, first=a, second=b, metric=metric,
                                          difference=point[k], low=lower, high=upper))
    scores = pd.DataFrame(scores)
    # Four foundation settings and pooling reuse the published 2024 predictions.
    reference = pd.read_csv(REF / "year_end/issue_age_metrics.csv")
    shared = [POOLED, *FOUNDATIONS]
    published = reference[reference.model.isin(shared)].set_index(["setup", "model"]).sort_index()
    repeated = scores[(scores.year == 2024) & scores.model.isin(shared)].set_index(["setup", "model"]).sort_index()
    pd.testing.assert_frame_equal(repeated[METRICS], published[METRICS], rtol=1e-10, atol=1e-12)
    OUT.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT / "endpoints.parquet", index=False)
    scores.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUT / "paired_differences.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["trees", "horizon-trees", "summarize"])
    args = parser.parse_args()
    if args.action in ("trees", "horizon-trees"):
        trees(horizon=args.action == "horizon-trees")
    else:
        summarize()
