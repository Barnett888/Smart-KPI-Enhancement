"""Forecast day 120 on the common year-end cohort and audit the four issue setups."""
import argparse

import numpy as np
import pandas as pd

from fixed_origin import END, NEURAL_MODELS, ROOT, TREE_MODELS, forecast_cases
from forecast_panel import COMPARISON_AGES, load_panel, training_cutoff, year_end_cases
from year_end_report import FOUNDATIONS, SEEDS

CACHE = ROOT / ".cache/year-end/fixed-ages"
REFERENCE = ROOT / "docs/reference/year_end"
CPU_MODELS = (*TREE_MODELS, *NEURAL_MODELS, "Pooled increments")
COLUMNS = ["model", "seed", "batch", "origin", "origin_rate", "day", "actual", "forecast"]


def forecast_cpu(figure_paths=False, horizon_paths=False, fixed_ages=True):
    raw, meta = load_panel()
    train = raw[raw.report_date <= training_cutoff(raw, 2024)]
    cohort = raw[raw.YEAR == 2024]
    cases = year_end_cases(cohort, 2024)
    if fixed_ages:
        cases = pd.concat([cases.assign(origin=age) for age in COMPARISON_AGES], ignore_index=True)
    cases["scenario"] = cases.index
    trials = pd.read_csv(REFERENCE / "tuning.csv", float_precision="round_trip")
    CACHE.mkdir(parents=True, exist_ok=True)
    for model in CPU_MODELS:
        pooled = model == "Pooled increments"
        for seed in ((0,) if pooled else (42,) if figure_paths else SEEDS):
            settings = {}
            steps = 0
            if not pooled:
                row, = trials.query(
                    "phase == 'validation' and selected and seed == @seed and model == @model"
                ).itertuples()
                params = {"learning_rate": row.learning_rate}
                for key in ("max_depth", "n_estimators", "hidden_size", "lstm_n_layers",
                            "n_head", "decoder_output_dim"):
                    if pd.notna(getattr(row, key)):
                        params[key] = int(getattr(row, key))
                if model in NEURAL_MODELS:
                    steps = int(row.steps)
                    settings["neural_settings"] = params
                else:
                    settings["tree_settings"] = params
            name = "PooledAgeProfile" if pooled else model
            frame = forecast_cases(train, cohort, meta, cases, [name], steps,
                                   seed + 2024, tree_seed=seed, **settings)
            if horizon_paths:
                output = ROOT / ".cache/horizon"
                output.mkdir(parents=True, exist_ok=True)
                frame[["batch", "origin", "day", name]].rename(columns={name: "forecast"}).to_parquet(
                    output / f"{model}_{seed}_{fixed_ages}.parquet", index=False)
                continue
            if figure_paths:
                frame[["batch", "origin", "day", name]].rename(columns={name: "forecast"}).to_parquet(
                    CACHE / f"{model}_paths.parquet", index=False)
                continue
            end = frame.loc[frame.day.eq(END)].rename(columns={name: "forecast"})
            end.assign(model=model, seed=seed)[COLUMNS].to_csv(
                CACHE / f"{model}_endpoints_{seed}.csv", index=False)


def summarize():
    raw, _ = load_panel()
    cohort = raw[raw.YEAR == 2024]
    cases = year_end_cases(cohort, 2024).set_index("batch")
    rates = cohort.pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE").loc[cases.index]
    current = pd.read_parquet(REFERENCE / "endpoints.parquet").assign(setup="December 31")
    fixed = []
    for model in (*CPU_MODELS, *FOUNDATIONS):
        for seed in ((0,) if model == "Pooled increments" else SEEDS):
            data = pd.read_csv(CACHE / f"{model}_endpoints_{seed}.csv", float_precision="round_trip")
            assert data.model.eq(model).all() and data.seed.eq(seed).all()
            assert set(data.origin) == set(COMPARISON_AGES)
            fixed.append(data.assign(setup="Day " + data.origin.astype(str)))
    added = pd.concat(fixed, ignore_index=True)[COLUMNS + ["setup"]]
    combined = pd.concat([current, added], ignore_index=True)
    scores = []
    for (setup, model, seed), rows in combined.groupby(["setup", "model", "seed"]):
        g = rows.set_index("batch").sort_index()
        pd.testing.assert_index_equal(g.index, rates.index)
        assert g.day.eq(END).all() and np.isfinite(g.forecast).all()
        origins = cases.origin if setup == "December 31" else np.full(len(g), int(setup.split()[1]))
        np.testing.assert_array_equal(g.origin, origins)
        np.testing.assert_allclose(g.origin_rate, rates.to_numpy()[np.arange(len(g)), origins],
                                   rtol=0, atol=1e-14)
        np.testing.assert_allclose(g.actual, rates[END], rtol=0, atol=1e-14)
        assert (g.forecast >= g.origin_rate - 1e-12).all()
        e = g.forecast - g.actual
        scores.append(dict(setup=setup, model=model, seed=seed, batches=len(g),
                           mae=e.abs().mean(), mse=e.pow(2).mean(),
                           r2=1-e.pow(2).sum()/((g.actual-g.actual.mean())**2).sum(),
                           signed_rpe=100*(e/g.actual.where(g.actual>0)).mean()))
    scores = pd.DataFrame(scores)
    expected = current.groupby("model").seed.nunique()
    for _, subset in scores.groupby("setup"):
        pd.testing.assert_series_equal(subset.groupby("model").seed.nunique(), expected)
    means = scores.groupby(["setup", "model"])[["mae", "mse", "r2", "signed_rpe"]].mean()
    pd.testing.assert_frame_equal(means.loc["December 31"],
        pd.read_csv(REFERENCE / "metrics.csv").set_index("model").sort_index())
    added.to_parquet(REFERENCE / "fixed_age_endpoints.parquet", index=False)
    scores.to_csv(REFERENCE / "issue_age_metrics_by_seed.csv", index=False)
    means.to_csv(REFERENCE / "issue_age_metrics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["forecast", "figure-paths", "horizon-paths", "summarize"])
    args = parser.parse_args()
    if args.action == "horizon-paths":
        for fixed_ages in (False, True):
            forecast_cpu(horizon_paths=True, fixed_ages=fixed_ages)
    elif args.action != "summarize":
        forecast_cpu(figure_paths=args.action == "figure-paths")
    else:
        summarize()
