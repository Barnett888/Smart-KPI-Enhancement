"""Score daily forecasts for the four Table 6.3 setups, weighting batches equally."""

import numpy as np
import pandas as pd

from forecast_panel import END, ROOT, load_panel

REFERENCE = ROOT / "docs/reference/year_end"
PATHS = ROOT / ".cache/horizon"


def score(frame):
    observed = frame.IFIR_RATE
    error = frame.forecast - observed
    batch = frame.batch
    mean_rate = observed.groupby(batch).mean().mean()
    variance = (observed - mean_rate).pow(2).groupby(batch).mean().mean()
    mse = error.pow(2).groupby(batch).mean().mean()
    relative = 100 * error / observed.where(observed > 0)
    if relative.groupby(batch).count().eq(0).any():
        raise ValueError("A batch has no positive observation over its forecast horizon")
    return {
        "mae": error.abs().groupby(batch).mean().mean(),
        "mse": mse,
        "r2": 1 - mse / variance,
        "signed_rpe": relative.groupby(batch).mean().mean(),
        "mape": relative.abs().groupby(batch).mean().mean(),
    }


def main():
    raw, _ = load_panel()
    raw = raw.rename(columns={"IFIR_DAY": "day"})[["batch", "day", "IFIR_RATE"]]
    scores = []
    for fixed, file in [(False, "endpoints"), (True, "fixed_age_endpoints")]:
        reference = pd.read_parquet(REFERENCE / f"{file}.parquet")
        reference = reference.loc[reference.model.ne("Chronos-3 Small, matched")]
        for (model, seed), endpoints in reference.groupby(["model", "seed"]):
            path = PATHS / f"{model}_{seed}_{fixed}.parquet"
            daily = pd.read_parquet(path).merge(raw, on=["batch", "day"], how="left", validate="many_to_one")
            keys = ["batch", "origin"]
            expected = endpoints.set_index(keys).sort_index()
            actual = daily.loc[daily.day == END].set_index(keys).sort_index()
            pd.testing.assert_index_equal(expected.index, actual.index)
            np.testing.assert_allclose(actual.forecast, expected.forecast, rtol=1e-7, atol=1e-10,
                                       err_msg=str(path))
            np.testing.assert_allclose(actual.IFIR_RATE, expected.actual, rtol=0, atol=1e-14)
            sizes = daily.groupby(keys).size()
            assert not daily.duplicated(keys + ["day"]).any()
            assert daily.day.gt(daily.origin).all() and daily.day.le(END).all()
            assert np.isfinite(daily[["forecast", "IFIR_RATE"]]).all().all()
            np.testing.assert_array_equal(sizes, END - sizes.index.get_level_values("origin"))
            daily["setup"] = "Day " + daily.origin.astype(str) if fixed else "December 31"
            for setup, rows in daily.groupby("setup"):
                assert rows.batch.nunique() == 172
                scores.append(dict(model=model, seed=seed, setup=setup, **score(rows)))
    runs = pd.DataFrame(scores)
    columns = ["signed_rpe", "mape", "mae", "mse", "r2"]
    runs.groupby(["setup", "model"])[columns].mean().to_csv(REFERENCE / "horizon_metrics.csv")


if __name__ == "__main__":
    main()
