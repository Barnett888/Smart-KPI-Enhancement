"""Compare tree capacities on a held-out cohort year using recursive forecast MAE."""

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from forecast_panel import DEFAULT_SEEDS

from fixed_origin import ROOT, TREE_MODELS, load_panel, run_year


def evaluate(raw, meta, year, models, depth, iterations, seeds):
    settings = {"max_depth": depth, "n_estimators": iterations}
    results = []
    for seed in seeds:
        frame, cutoff, _ = run_year(
            raw, meta, year, models, 0, settings, base_seed=seed
        )
        scored = frame.dropna(subset=["actual"])
        if scored.empty:
            raise ValueError("The cohort has no observed targets.")
        for name in models:
            results.append(
                {
                    "model": name,
                    "year": year,
                    "fit_through": cutoff.date(),
                    **settings,
                    "seed": seed,
                    "scored_days": len(scored),
                    "mae": (scored[name] - scored.actual).abs().mean(),
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=TREE_MODELS, default=TREE_MODELS)
    parser.add_argument(
        "--year", type=int, help="Validation cohort year (default: second year)"
    )
    parser.add_argument("--depths", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--iterations", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--output", type=Path, default=ROOT / "forecasts/tuning.csv")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument(
        "--test-year",
        type=int,
        help="Compare selected and default settings on a later cohort year",
    )
    parser.add_argument("--optuna", action="store_true", help="Run the expanded adaptive search")
    parser.add_argument("--trials", type=int, default=15, help="Optuna trials per model")
    parser.add_argument("--year-end", action="store_true",
                        help="Tune and test on day 120, forecasting once per open batch on December 31")
    args = parser.parse_args()
    if args.year_end and not args.optuna:
        parser.error("--year-end requires the Optuna study (--optuna)")
    if min(args.depths + args.iterations) < 1:
        parser.error("Depths and iterations must be positive.")
    raw, meta = load_panel()
    years = sorted(raw.YEAR.unique())
    year = years[1] if args.year is None else args.year
    if year not in years[1:]:
        parser.error(
            f"Choose a validation year with a preceding training year: {years[1:]}"
        )
    if (
        len(set(args.seeds)) != len(args.seeds)
        or min(args.seeds) < 0
        or max(args.seeds) > 2**31 - 1 - max(years)
    ):
        parser.error(
            "Seeds must be distinct and fit the allowed range after adding the cohort year."
        )
    if args.test_year is not None:
        if args.test_year not in years or args.test_year <= year:
            parser.error("Choose a later test cohort year present in the extract.")
        last_validation = raw.loc[raw.YEAR == year, "report_date"].max()
        if last_validation >= pd.Timestamp(year=args.test_year, month=1, day=1):
            parser.error(
                "Validation outcomes must be available before the test year's training cutoff."
            )
    models = list(dict.fromkeys(args.models))
    if args.optuna:
        from tuning_study import run_study, validate_design

        validate_design(raw, year, args.test_year, args.seeds, args.trials)
        default_configuration = {"max_depth": 5, "n_estimators": 128, "learning_rate": 0.05}

        def suggest(trial):
            return {
                "max_depth": trial.suggest_int("max_depth", 2, 8),
                "n_estimators": trial.suggest_categorical("n_estimators", [32, 64, 128, 256]),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            }

        for name in models:
            run_study(raw, meta, name, year, args.test_year, args.seeds, args.trials,
                      default_configuration, suggest, lambda p: {"steps": 0, "tree_settings": p},
                      args.output.with_stem(f"{args.output.stem}_{name}"), year_end=args.year_end)
        return
    results = []
    for depth, iterations in product(
        sorted(set(args.depths)), sorted(set(args.iterations))
    ):
        results.extend(
            evaluate(raw, meta, int(year), models, depth, iterations, args.seeds)
        )
    trials = pd.DataFrame(results)
    scores = (
        trials.groupby(
            [
                "model",
                "year",
                "fit_through",
                "max_depth",
                "n_estimators",
                "scored_days",
            ],
            as_index=False,
        )
        .agg(mae=("mae", "mean"), mae_sd=("mae", "std"), n_seeds=("seed", "size"))
        .rename(columns={"year": "validation_year"})
        .sort_values(["model", "mae", "max_depth", "n_estimators"])
    )
    selected = scores.groupby("model", sort=False).head(1)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out.with_stem(out.stem + "_by_seed"), index=False)
    scores.to_csv(out, index=False)
    print(selected.to_string(index=False))
    if args.test_year is not None:
        checks = []
        for row in selected.itertuples():
            chosen = (row.max_depth, row.n_estimators)
            default_configuration = (5, 128)
            for depth, iterations in dict.fromkeys([chosen, default_configuration]):
                runs = evaluate(
                    raw,
                    meta,
                    args.test_year,
                    [row.model],
                    depth,
                    iterations,
                    args.seeds,
                )
                for run in runs:
                    run.update(
                        selected=(depth, iterations) == chosen,
                        default_configuration=(depth, iterations) == default_configuration,
                    )
                checks.extend(runs)
        pd.DataFrame(checks).to_csv(out.with_stem(out.stem + "_test"), index=False)


if __name__ == "__main__":
    main()
