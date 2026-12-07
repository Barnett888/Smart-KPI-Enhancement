"""Tune DeepAR, TFT and TiDE using Optuna on calendar-bounded delivery cohorts."""

import argparse
from pathlib import Path

from fixed_origin import NEURAL_MODELS, ROOT, load_panel
from forecast_panel import DEFAULT_SEEDS
from tuning_study import run_study, validate_design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=NEURAL_MODELS, default=NEURAL_MODELS)
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--test-year", type=int, default=2024)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "forecasts/tuning")
    parser.add_argument("--year-end", action="store_true",
                        help="Tune and test on day 120, forecasting once per open batch on December 31")
    args = parser.parse_args()
    raw, meta = load_panel()
    validate_design(raw, args.year, args.test_year, args.seeds, args.trials)
    architecture = {
        "DeepAR": ("lstm_n_layers", [1, 2, 3], 1),
        "TFT": ("n_head", [1, 2, 4], 1),
        "TiDE": ("decoder_output_dim", [4, 8, 16, 32], 8),
    }
    for name in dict.fromkeys(args.models):
        key, choices, default = architecture[name]
        default_configuration = {"hidden_size": 16, "learning_rate": 0.001, "steps": 100, key: default}

        def suggest(trial):
            return {
                "hidden_size": trial.suggest_categorical("hidden_size", [8, 16, 32, 64]),
                "learning_rate": trial.suggest_float("learning_rate", 0.0001, 0.005, log=True),
                "steps": trial.suggest_categorical("steps", [50, 100, 200]),
                key: trial.suggest_categorical(key, choices),
            }

        run_study(raw, meta, name, args.year, args.test_year, args.seeds, args.trials,
                  default_configuration, suggest, lambda p: {"steps": p["steps"], "neural_settings": p},
                  args.output_dir / f"{name}.csv", year_end=args.year_end)


if __name__ == "__main__":
    main()
