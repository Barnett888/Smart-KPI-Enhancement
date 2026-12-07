"""Score delivered IFIR forecasts in native units with equal weight per batch."""
import numpy as np
import pandas as pd

from fixed_origin import ROOT, TREE_MODELS, NEURAL_MODELS

KEY = ["batch", "origin", "day"]


def batch_average(values):
    return values.groupby(level=["batch", "origin"]).mean().groupby(level="batch").mean()


def main():
    runs = ROOT / "forecasts"
    base = pd.read_parquet(runs / "increments/paths.parquet").set_index(KEY).sort_index()
    actual = base.actual.dropna()
    days = actual.index.get_level_values("day")
    populations = {"before_day_120": actual[days < 120], "day_120": actual[days == 120]}
    assert sum(map(len, populations.values())) == len(actual)
    rows = []

    def score(data, column, model):
        pd.testing.assert_series_equal(data.actual, base.actual)
        for period, y in populations.items():
            forecast = data.loc[y.index, column].astype(float)
            error = forecast - y
            assert np.isfinite(error).all()
            mae = batch_average(error.abs())
            mse = batch_average(error ** 2)
            rpe = batch_average(100 * error / y.where(y > 0)).dropna()
            center = batch_average(y).mean()
            variance = batch_average((y - center) ** 2).mean()
            rows.append(dict(period=period, model=model, mae=mae.mean(), mse=mse.mean(),
                             r2=1-mse.mean()/variance, pinball=mae.mean()/2,
                             signed_rpe=rpe.mean(), batches=len(mae), rpe_batches=len(rpe),
                             scored_rows=len(y)))

    def check_delivered_path(run):
        pd.testing.assert_series_equal(run.actual, base.actual)
        assert run.index.is_unique and np.isfinite(run.raw).all()
        anchored = run.raw.clip(lower=base.origin_rate)
        expected = anchored.groupby(level=["batch", "origin"]).cummax()
        np.testing.assert_array_equal(run.forecast, expected)

    chronos3 = pd.read_parquet(runs / "chronos3_small/paths.parquet").set_index(KEY).sort_index()
    check_delivered_path(chronos3)
    chronos3_name = "Chronos-3 Small, Zero-shot"
    score(chronos3, "forecast", chronos3_name)
    text_paths = pd.read_parquet(runs / "chronos3_small/text_paths.parquet").set_index(KEY).sort_index()
    for column in ("matched", "text"):
        score(text_paths, column, f"Chronos-3 Small, {column}")
    score(base, "PooledAgeProfile", "PooledAgeProfile")
    for seed in (17, 42, 73):
        data = pd.read_parquet(runs / f"multi_seed/seed-{seed}/paths.parquet").set_index(KEY).sort_index()
        for model in (*TREE_MODELS, *NEURAL_MODELS):
            score(data, model, model)
        for pct in ((0, 10, 50, 100) if seed == 17 else (10, 50, 100)):
            setting = f"{pct}%" if pct else "Zero-shot"
            for directory, prefix in [("chronos_adaptation", ""), ("timesfm_adaptation", "TimesFM 2.5, ")]:
                paths = (runs / directory / f"{year}-{pct}-{seed}.parquet" for year in base.YEAR.unique())
                run = pd.concat(pd.read_parquet(path) for path in paths).set_index(KEY).sort_index()
                pd.testing.assert_series_equal(run.actual, base.actual)
                if prefix:
                    check_delivered_path(run)
                score(run, "forecast", prefix + setting)
    result = pd.DataFrame(rows).groupby(["period", "model"]).mean().sort_values(["period", "mae"])
    endpoint = result.loc["day_120"]
    reference = pd.read_csv(ROOT / "docs/batch-results/summary.csv").set_index("model").loc[endpoint.index]
    np.testing.assert_allclose(endpoint.mae, reference.day120_mae / 100, rtol=1e-7)
    result.to_csv(ROOT / "docs/reference/overall_metrics.csv")


if __name__ == "__main__":
    main()
