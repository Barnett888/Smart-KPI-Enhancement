"""Refit the benchmark per seed and summarize paired scores with equal seed weights."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

from fixed_origin import NEURAL_MODELS, ROOT, TREE_MODELS
from verify_fixed_origin import verify

DEFAULT_SEEDS = (17, 42, 73)
OUTPUT = ROOT / "forecasts" / "multi_seed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Verify and aggregate existing seed runs",
    )
    args = parser.parse_args()
    seeds = sorted(args.seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        parser.error("Supply at least two distinct seeds.")

    records = {"metrics": [], "endpoint_metrics": []}
    coverage = {
        "metrics": ["batches", "scored_days"],
        "endpoint_metrics": ["complete_batches"],
    }
    for seed in seeds:
        folder = args.output / f"seed-{seed}"
        if not args.summarize_only:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("fixed_origin.py")),
                    "--seed",
                    str(seed),
                    "--output",
                    str(folder),
                ],
                check=True,
            )
        verify(folder)
        manifest = json.loads((folder / "manifest.json").read_text())
        if (
            manifest["seed"] != seed
            or manifest["models"] != list(TREE_MODELS + NEURAL_MODELS)
            or manifest["steps"] != 100
        ):
            raise ValueError(f"Unexpected benchmark configuration in {folder}")
        for name, frames in records.items():
            scores = (
                pd.read_csv(folder / f"{name}.csv")
                .set_index(["origin", "model"])
                .sort_index()
            )
            if not scores.index.is_unique:
                raise ValueError(f"Duplicate scores in {folder / name}")
            if frames:
                pd.testing.assert_frame_equal(
                    frames[0][coverage[name]], scores[coverage[name]], check_exact=True
                )
            frames.append(scores.assign(seed=seed))

    for name, frames in records.items():
        per_seed = pd.concat(frames).reset_index()
        per_seed.to_csv(args.output / f"{name}_by_seed.csv", index=False)
        grouped = per_seed.groupby(["origin", "model"], sort=True)
        metric_names = frames[0].columns.drop([*coverage[name], "seed"])
        summary = grouped[list(metric_names)].agg(["mean", "std"])
        summary.columns = ["_".join(key) for key in summary.columns]
        summary = (
            grouped[coverage[name]]
            .first()
            .join(grouped.seed.size().rename("n_seeds"))
            .join(summary)
        )
        summary.to_csv(args.output / f"{name}_summary.csv")


if __name__ == "__main__":
    main()
