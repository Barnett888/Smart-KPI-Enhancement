"""Paired component ablations in day-120 IFIR forecasts."""
import numpy as np
import pandas as pd

from forecast_panel import COMPARISON_AGES, END, ROOT, load_panel, training_cutoff, year_end_cases

REFERENCE = ROOT / "docs/reference/year_end"
OUTPUT = ROOT / "docs/reference/pooling_ablation"
MODELS = ("flat_age", "historical", "batch_ratio", "partial")


def fit_profile(train, *, flat_age=False):
    daily = train.assign(incidents=train.groupby("batch").CUM_FAILED_QTY.diff()).dropna(subset=["incidents"])
    exposure = daily.groupby("IFIR_DAY").agg(incidents=("incidents", "sum"), devices=("VOLUME", "sum"))
    fallback = exposure.incidents.sum() / exposure.devices.sum()
    rates = (exposure.incidents / exposure.devices).reindex(range(1, END + 1), fill_value=fallback)
    if flat_age:
        rates[:] = fallback
    cumulative = np.r_[0., rates.cumsum()]
    totals = daily.groupby("batch").agg(n=("incidents", "sum"), volume=("VOLUME", "first"), age=("IFIR_DAY", "max"))
    expected = totals.volume * cumulative[totals.age]
    if not (expected > 0).any():
        raise ValueError("A positive historical incident profile is required for this ablation")
    variance = max(0., (((totals.n - expected)**2 - totals.n).sum()) / (expected**2).sum())
    return cumulative, variance


def forecast(raw, year):
    cutoff = training_cutoff(raw, year)
    train = raw.loc[raw.report_date <= cutoff]
    cumulative, variance = fit_profile(train)
    flat, flat_variance = fit_profile(train, flat_age=True)
    cohort = raw[raw.YEAR == year]
    cases = year_end_cases(cohort, year).set_index("batch")
    records = cohort.set_index(["batch", "IFIR_DAY"])
    initial = records.xs(0, level="IFIR_DAY").loc[cases.index, "CUM_FAILED_QTY"]
    frames = []
    for setup in ("December 31", *COMPARISON_AGES):
        age = cases.origin if setup == "December 31" else np.full(len(cases), setup)
        prefix = records.loc[pd.MultiIndex.from_arrays([cases.index, age])].droplevel("IFIR_DAY")
        assert prefix.report_date.min() > cutoff and (prefix.index == cases.index).all()
        n = prefix.CUM_FAILED_QTY - initial
        expected = prefix.VOLUME * cumulative[age]
        weight = variance * expected / (1 + variance * expected)
        ratio = n.div(expected.where(expected > 0)).fillna(1.)
        partial = (1 + variance * n) / (1 + variance * expected)
        flat_expected = prefix.VOLUME * flat[age]
        flat_multiplier = (1 + flat_variance * n) / (1 + flat_variance * flat_expected)
        future = cumulative[END] - cumulative[age]
        assert ((expected > 0) | (n == 0)).all()
        rows = pd.DataFrame(dict(year=year, cutoff=cutoff.date(), setup=setup if isinstance(setup, str) else f"Day {setup}",
                                 age=age, expected=expected, observed_additions=n, variance=variance, weight=weight,
                                 flat_expected=flat_expected, flat_variance=flat_variance,
                                 flat_age=prefix.IFIR_RATE + flat_multiplier * (flat[END] - flat[age]),
                                 historical=prefix.IFIR_RATE + future, batch_ratio=prefix.IFIR_RATE + ratio * future,
                                 partial=prefix.IFIR_RATE + partial * future))
        assert np.isfinite(rows[list(MODELS)]).all().all()
        assert rows[list(MODELS)].ge(prefix.IFIR_RATE, axis=0).all().all()
        np.testing.assert_allclose(partial, (1-weight) + weight*ratio)
        rows["actual"] = records.xs(END, level="IFIR_DAY").loc[rows.index, "IFIR_RATE"]
        frames.append(rows.reset_index())
    return pd.concat(frames, ignore_index=True)


def summarize(rows):
    summaries = []
    for (year, setup), group in rows.groupby(["year", "setup"]):
        e = group.expected
        strata = {"all": np.ones(len(group), dtype=bool), "E=0": e == 0,
                  "0<E<1": (e > 0) & (e < 1), "1<=E<10": (e >= 1) & (e < 10), "E>=10": e >= 10}
        for label, mask in strata.items():
            g = group.loc[mask]
            if g.empty:
                continue
            truth = g.actual.to_numpy()
            errors = g[list(MODELS)].to_numpy() - truth[:, None]
            # Within a setup each batch contributes once. Resample the same batches for both methods.
            rng = np.random.default_rng(42)
            draws = rng.integers(len(g), size=(5000, len(g)))
            positive = truth > 0
            rpe = 100 * errors[positive] / truth[positive, None]
            if positive.any():
                rpe_draws = draws if positive.all() else rng.integers(len(rpe), size=(5000, len(rpe)))
                full = rpe[:, MODELS.index("partial")]
                full_boot = abs(full[rpe_draws].mean(axis=1))
            for k, model in enumerate(MODELS):
                err = errors[:, k]
                diff = abs(g.partial.to_numpy() - truth) - abs(err)
                ci = np.quantile(diff[draws].mean(axis=1), [.025,.975])
                gain, low, high = np.nan, np.nan, np.nan
                if positive.any():
                    gain = abs(rpe[:, k].mean()) - abs(full.mean())
                    boot_gain = abs(rpe[:, k][rpe_draws].mean(axis=1)) - full_boot
                    low, high = np.quantile(boot_gain, [.025, .975])
                summaries.append(dict(year=year, setup=setup, stratum=label, model=model,
                    batches=len(g), positive=positive.sum(), mae=abs(err).mean(), mse=(err**2).mean(),
                    r2=1-(err**2).mean()/truth.var() if truth.var()>0 else np.nan,
                    signed_rpe=100*(err[positive]/truth[positive]).mean() if positive.any() else np.nan,
                    partial_minus_model_mae=diff.mean(), ci_low=ci[0], ci_high=ci[1],
                    abs_rpe_gain_pp=gain, rpe_ci_low=low, rpe_ci_high=high,
                    mean_weight=g.weight.mean()))
    return pd.DataFrame(summaries)


def main():
    raw, _ = load_panel()
    rows = pd.concat([forecast(raw, year) for year in (2022, 2023, 2024)], ignore_index=True)
    assert not rows.duplicated(["year", "setup", "batch"]).any()
    snapshot = pd.read_parquet(REFERENCE / "endpoints.parquet").assign(setup="December 31")
    fixed = pd.read_parquet(REFERENCE / "fixed_age_endpoints.parquet")
    archived = pd.concat([snapshot, fixed]).query("model == 'Pooled increments'").set_index(["setup","batch"]).sort_index()
    reproduced = rows[rows.year == 2024].set_index(["setup","batch"]).sort_index()
    pd.testing.assert_index_equal(archived.index, reproduced.index, exact=True)
    np.testing.assert_allclose(archived[["forecast","actual"]], reproduced[["partial","actual"]], atol=1e-14, rtol=0)
    OUTPUT.mkdir(exist_ok=True)
    rows.to_parquet(OUTPUT / "endpoints.parquet", index=False)
    summarize(rows).to_csv(OUTPUT / "scores.csv", index=False)


if __name__ == "__main__":
    main()
