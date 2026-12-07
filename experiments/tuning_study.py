"""Chronological evaluation shared by the tree and neural Optuna studies."""

import optuna
import pandas as pd

from fixed_origin import run_year


def run_study(raw, meta, model, validation_year, test_year, seeds, trials,
              default_configuration, suggest, run_options, output, year_end=False):
    """Select by validation MAE, then compare with the default configuration on later deliveries."""
    records = []

    def evaluate(year, phase, number, params):
        scores = []
        for seed in seeds:
            predictions, cutoff, _ = run_year(
                raw, meta, year, [model], base_seed=seed, year_end=year_end, **run_options(params)
            )
            if year_end:
                predictions = predictions.loc[predictions.day.eq(120)]
                if predictions.batch.duplicated().any() or predictions.actual.isna().any():
                    raise ValueError("Expected one recorded endpoint per open batch")
                if phase == "test" and number == study.best_trial.number:
                    endpoint = predictions[["batch", "origin", "day", "origin_rate", "actual", model]]
                    endpoint = endpoint.rename(columns={model: "forecast"}).assign(model=model, seed=seed)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    endpoint.to_csv(output.with_stem(f"{output.stem}_endpoints_{seed}"), index=False)
            scored = predictions.dropna(subset=["actual"])
            if scored.empty:
                raise ValueError(f"No observed {year} targets")
            error = scored[model] - scored.actual
            mse = error.pow(2).mean()
            variance = scored.actual.var(ddof=0)
            relative = error / scored.actual.where(scored.actual > 0)
            mae = error.abs().mean()
            scores.append(mae)
            records.append({
                "model": model, "phase": phase, "year": year, "fit_through": cutoff.date(),
                "trial": number, "seed": seed, **params, "rows": len(error),
                "mae": mae, "mse": mse, "r2": 1 - mse / variance if variance else float("nan"),
                "signed_rpe": 100 * relative.mean(),
            })
        return sum(scores) / len(scores)

    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=5)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.enqueue_trial(default_configuration)

    def objective(trial):
        return evaluate(validation_year, "validation", trial.number, suggest(trial))

    study.optimize(objective, n_trials=trials)
    best = study.best_trial
    if test_year is not None:
        evaluate(test_year, "test", best.number, best.params)
        if best.params != default_configuration:
            evaluate(test_year, "test", 0, default_configuration)
    frame = pd.DataFrame(records)
    for column, params in [("selected", best.params), ("default_configuration", default_configuration)]:
        frame[column] = frame[list(params)].eq(pd.Series(params)).all(axis=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)


def validate_design(raw, year, test_year, seeds, trials):
    years = sorted(raw.YEAR.unique())
    if year not in years[1:] or trials < 2:
        raise ValueError("Choose a validation year with training history and at least two trials")
    if (not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0
            or max(seeds) > 2**31 - 1 - max(years)):
        raise ValueError("Expected distinct nonnegative seeds within the training seed range")
    if test_year is not None and (
        test_year not in years or test_year <= year
        or raw.loc[raw.YEAR == year, "report_date"].max() >= pd.Timestamp(test_year, 1, 1)
    ):
        raise ValueError("Test deliveries must follow all validation outcomes")
