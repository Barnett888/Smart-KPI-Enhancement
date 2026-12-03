"""Compare tree capacities on a held-out cohort year using recursive forecast MAE."""

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from fixed_origin import ROOT, TREE_MODELS, load_panel, run_year


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=TREE_MODELS, default=TREE_MODELS)
    parser.add_argument(
        "--year", type=int, help="Validation cohort year (default: second year)"
    )
    parser.add_argument("--depths", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--iterations", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--output", type=Path, default=ROOT / "forecasts/tuning.csv")
    args = parser.parse_args()
    if min(args.depths + args.iterations) < 1:
        parser.error("Depths and iterations must be positive.")
    raw, meta = load_panel()
    years = sorted(raw.YEAR.unique())
    year = years[1] if args.year is None else args.year
    if year not in years[1:]:
        parser.error(
            f"Choose a validation year with a preceding training year: {years[1:]}"
        )
    results = []
    for depth, iterations in product(
        sorted(set(args.depths)), sorted(set(args.iterations))
    ):
        settings = {"max_depth": depth, "n_estimators": iterations}
        models = list(dict.fromkeys(args.models))
        frame, cutoff, _ = run_year(raw, meta, int(year), models, 0, settings)
        scored = frame.dropna(subset=["actual"])
        if scored.empty:
            raise ValueError("The validation cohort has no observed targets.")
        for name in models:
            results.append(
                {
                    "model": name,
                    "validation_year": year,
                    "fit_through": cutoff.date(),
                    **settings,
                    "scored_days": len(scored),
                    "mae": (scored[name] - scored.actual).abs().mean(),
                }
            )
    scores = pd.DataFrame(results).sort_values(
        ["model", "mae", "max_depth", "n_estimators"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output, index=False)
    print(scores.groupby("model", sort=False).head(1).to_string(index=False))


if __name__ == "__main__":
    main()
