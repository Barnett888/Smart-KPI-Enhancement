"""Score the pooling ablations and the six-model replication over every forecast day."""
import numpy as np
import pandas as pd

from forecast_panel import DEFAULT_SEEDS, END, ROOT, load_panel, training_cutoff
from pooling_ablation import MODELS as ABLATIONS, fit_profile, forecast
from replicate_years import FOUNDATIONS, POOLED, REF, SETUPS, TREE

PATHS = ROOT / ".cache/horizon"
METRICS = ["mae", "mse", "signed_rpe", "mape"]


def batch_losses(actual, predicted):
    # Both matrices have one row per batch. Observed prefix days have been masked.
    error = predicted - actual
    relative = 100 * error / np.where(actual > 0, actual, np.nan)
    daily = [abs(error), error**2, relative, abs(relative)]
    return pd.DataFrame({metric: pd.DataFrame(values).mean(axis=1)
                         for metric, values in zip(METRICS, daily, strict=True)})


def read_path(directory, name, seed, fixed, ages, actual, reference):
    frame = pd.read_parquet(directory / f"{name}_{seed}_{fixed}.parquet")
    if fixed:
        frame = frame[frame.origin == ages.iloc[0]]
    assert not frame.duplicated(["batch", "day"]).any()
    np.testing.assert_array_equal(frame.origin, frame.batch.map(ages))
    grid = frame.pivot(index="batch", columns="day", values="forecast").reindex(
        index=ages.index, columns=range(END+1))
    assert np.array_equal(np.isfinite(grid), np.isfinite(actual))
    saved = reference.query("model == @name and seed == @seed").set_index("batch").loc[ages.index]
    np.testing.assert_array_equal(saved.origin, ages)
    np.testing.assert_allclose(saved.actual, actual[:, -1], atol=1e-14, rtol=0)
    np.testing.assert_allclose(saved.forecast, grid[END], atol=1e-10, rtol=1e-7)
    return grid.to_numpy()


def main():
    raw, _ = load_panel()
    archived = pd.read_parquet(REF / "year_replication/endpoints.parquet")
    archived_pool = pd.read_parquet(REF / "pooling_ablation/endpoints.parquet")
    ablation, replication, intervals = [], [], []
    days = np.arange(END+1)
    for year in [2022, 2023, 2024]:
        train = raw[raw.report_date <= training_cutoff(raw, year)]
        profile, variance = fit_profile(train)
        flat, flat_variance = fit_profile(train, flat_age=True)
        prefixes = forecast(raw, year)
        observations = raw[raw.YEAR == year].pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE")
        for setup in SETUPS:
            prefix = prefixes[prefixes.setup == setup].set_index("batch").sort_index()
            saved_pool = archived_pool.query("year == @year and setup == @setup").set_index("batch").sort_index()
            pd.testing.assert_index_equal(prefix.index, saved_pool.index)
            np.testing.assert_allclose(prefix[list(ABLATIONS)], saved_pool[list(ABLATIONS)], atol=1e-14, rtol=0)
            ages = prefix.age
            truth = observations.loc[ages.index].to_numpy()
            visible = days > ages.to_numpy()[:, None]
            actual = np.where(visible, truth, np.nan)
            assert np.isfinite(actual).sum() == visible.sum()
            anchors = truth[np.arange(len(ages)), ages]
            observed, expected = prefix.observed_additions, prefix.expected
            ratio = observed.div(expected.where(expected > 0)).fillna(1)
            adjusted = (1 + variance * observed) / (1 + variance * expected)
            flat_adjusted = (1 + flat_variance * observed) / (1 + flat_variance * prefix.flat_expected)
            loss = {}
            for name, shape, multiplier in zip(ABLATIONS, [flat, profile, profile, profile],
                                                [flat_adjusted, np.ones(len(ages)), ratio, adjusted], strict=True):
                predicted = anchors[:, None] + np.asarray(multiplier)[:, None] * (shape - shape[ages][:, None])
                np.testing.assert_allclose(predicted[:, -1], prefix[name], atol=1e-14, rtol=0)
                loss[name] = batch_losses(actual, predicted)
            stats = dict(year=year, setup=setup, batches=len(ages),
                         positive=int(loss["partial"].signed_rpe.count()))
            center = pd.DataFrame(actual).mean(axis=1).mean()
            var = pd.DataFrame((actual-center)**2).mean(axis=1).mean()
            def record(name, results):
                means = results.mean()
                return dict(**stats, model=name, **means.to_dict(), r2=1-means.mse/var)
            for name in ABLATIONS:
                ablation.append(record(name, loss[name]))
            relative = pd.concat([loss["batch_ratio"].signed_rpe, loss["partial"].signed_rpe], axis=1).dropna().to_numpy()
            draws = np.random.default_rng(42).integers(len(relative), size=(5000, len(relative)))
            absolute_bias = abs(relative[draws].mean(axis=1))
            delta = abs(relative.mean(axis=0))
            low, high = np.quantile(absolute_bias[:, 0]-absolute_bias[:, 1], [.025,.975])
            intervals.append(dict(**stats, comparison="shrinkage gain (pp)", difference=delta[0]-delta[1], low=low, high=high))
            if year == 2022:
                continue
            ref = archived.query("year == @year and setup == @setup")
            np.testing.assert_allclose(prefix.partial, ref.query("model == @POOLED").set_index("batch").loc[ages.index].forecast,
                                       atol=1e-14, rtol=0)
            loss[POOLED] = loss["partial"]
            for name in [TREE, *FOUNDATIONS]:
                directory = PATHS / str(year) if year == 2023 or name == TREE else PATHS
                by_seed = [batch_losses(actual, read_path(directory, name, seed, setup != "December 31", ages, actual, ref))
                           for seed in DEFAULT_SEEDS]
                loss[name] = sum(by_seed) / len(by_seed)
            for name in [POOLED, TREE, *FOUNDATIONS]:
                replication.append(record(name, loss[name]))
            draws = np.random.default_rng(42).integers(len(ages), size=(5000,len(ages)))
            for first, second in [(POOLED,TREE), (FOUNDATIONS[1],FOUNDATIONS[0]), (FOUNDATIONS[3],FOUNDATIONS[2])]:
                diff = (loss[first].mae-loss[second].mae).to_numpy()
                low, high = np.quantile(diff[draws].mean(axis=1), [.025,.975])
                intervals.append(dict(**stats, comparison=f"{first} minus {second} MAE", difference=diff.mean(), low=low, high=high))
    rep = pd.DataFrame(replication)
    shared = rep.query("year == 2024 and model != @TREE").set_index(["setup","model"]).sort_index()
    previous = pd.read_csv(REF / "year_end/horizon_metrics.csv").set_index(["setup","model"]).loc[shared.index]
    np.testing.assert_allclose(shared[previous.columns], previous, atol=1e-10, rtol=1e-10)
    pd.DataFrame(ablation).to_csv(REF / "pooling_ablation/horizon_scores.csv", index=False)
    rep.to_csv(REF / "year_replication/horizon_scores.csv", index=False)
    pd.DataFrame(intervals).to_csv(REF / "year_replication/horizon_intervals.csv", index=False)


if __name__ == "__main__":
    main()
