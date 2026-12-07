"""Train on calendar-bounded data and forecast the remaining monitoring cycle."""

import argparse
import hashlib
import json
import logging
import os
import platform
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_panel import (
    BLOCK, DATA, END, INCREMENT_MODELS, KEY, NEURAL_MODELS, ORIGINS, OUTPUT,
    ROOT, SEED, TREE_MODELS, WINDOW, load_panel, training_cutoff, year_end_cases,
)
from train_neural import neural_paths
from train_trees import fit_tree, tree_features, tree_matrix, tree_paths


def run_year(raw, meta, year, models, steps, tree_settings=None, base_seed=SEED, neural_settings=None, year_end=False):
    cohort = raw[raw.YEAR == year]
    cutoff = training_cutoff(raw, year)
    train = raw[raw.report_date <= cutoff]
    if year_end:
        cases = year_end_cases(cohort, year)
    else:
        last_age = cohort.groupby("batch").IFIR_DAY.max()
        cases = pd.DataFrame(
            [(b, o) for b, t in last_age.items() for o in ORIGINS if o <= t],
            columns=["batch", "origin"],
        )
        cases["scenario"] = cases.index
    at_origin = cases.merge(
        cohort,
        left_on=["batch", "origin"],
        right_on=["batch", "IFIR_DAY"],
        validate="one_to_one",
    )
    if (
        len(at_origin) != len(cases)
        or at_origin.report_date.min() < train.report_date.max()
    ):
        raise ValueError("Fit contains rows later than forecast issuance")
    result = forecast_cases(
        train,
        cohort,
        meta,
        cases,
        models,
        steps,
        base_seed + year,
        tree_settings,
        base_seed,
        neural_settings,
    )
    return result, cutoff, len(train)


def increment_paths(name, train, prefixes, origin):
    """Accumulate nonnegative daily rates scaled by incidents observed since day zero."""
    histories = prefixes.groupby("scenario", sort=True)
    first, last = histories.first(), histories.last()
    observed_change = (
        (last.CUM_FAILED_QTY - first.CUM_FAILED_QTY) / last.VOLUME
    ).to_numpy()
    pace = np.divide(observed_change, origin, out=np.zeros_like(observed_change), where=origin > 0)
    days = np.minimum(origin[:, None] + np.arange(1, END - origin.min() + 1), END)
    increase = pace[:, None] * (days - origin[:, None])
    if name in ("AgeProfile", "PooledAgeProfile"):
        # Each device contributes one exposure for each observed day after day zero.
        daily = train.assign(
            incidents=train.groupby("batch").CUM_FAILED_QTY.diff()
        ).dropna(subset=["incidents"])
        if daily.incidents.lt(0).any():
            raise ValueError(
                "Cumulative incident counts decreased in the training records."
            )
        exposures = daily.groupby("IFIR_DAY")[["incidents", "VOLUME"]].sum()
        rate = exposures.incidents / exposures.VOLUME
        fallback = daily.incidents.sum() / daily.VOLUME.sum()
        weights = rate.reindex(range(1, END + 1), fill_value=fallback).to_numpy()
        cumulative = np.r_[0.0, np.cumsum(weights)]
        supported = cumulative[origin] > 0
        scale = observed_change[supported] / cumulative[origin[supported]]
        increase[supported] = scale[:, None] * (
            cumulative[days[supported]] - cumulative[origin[supported], None]
        )
        if name == "PooledAgeProfile":
            # Moment estimate of extra-Poisson variation in batch multipliers.
            totals = daily.groupby("batch").agg(
                count=("incidents", "sum"),
                volume=("VOLUME", "first"),
                age=("IFIR_DAY", "max"),
            )
            expected = totals.volume * cumulative[totals.age]
            if expected.sum() > 0:
                variance = max(
                    0.0,
                    (
                        ((totals["count"] - expected) ** 2 - totals["count"]).sum()
                        / (expected**2).sum()
                    ),
                )
                volume = last.VOLUME.to_numpy()
                multiplier = (1 + variance * observed_change * volume) / (
                    1 + variance * volume * cumulative[origin]
                )
                increase = multiplier[:, None] * (
                    cumulative[days] - cumulative[origin, None]
                )
    return last.IFIR_RATE.to_numpy()[:, None] + increase


def forecast_cases(
    train, cohort, meta, cases, models, steps, seed, tree_settings=None, tree_seed=SEED, neural_settings=None
):
    prefixes = (
        cases.merge(cohort, on="batch")
        .query("IFIR_DAY <= origin")
        .sort_values(["scenario", "IFIR_DAY"])
    )
    lengths = prefixes.groupby("scenario").size().reindex(cases.scenario)
    if not np.array_equal(lengths, cases.origin + 1):
        raise ValueError("Missing observations in a forecast prefix")
    keys = cases.batch.to_numpy()
    origin = cases.origin.to_numpy()
    actual = cohort.set_index(["batch", "IFIR_DAY"]).IFIR_RATE
    index = np.arange(1, END - min(origin) + 1)[None, :] + origin[:, None]
    ii, jj = np.where(index <= END)
    rows = cases.iloc[ii][["batch", "origin"]].reset_index(drop=True)
    rows["day"] = index[ii, jj]
    rows["actual"] = actual.reindex(
        pd.MultiIndex.from_arrays([rows.batch, rows.day])
    ).to_numpy()
    preds = {}
    for name in models:
        print(
            f"{seed} {name}: {len(train):,} training rows; {len(cases):,} origins",
            flush=True,
        )
        if name in TREE_MODELS:
            preds.update(
                tree_paths(
                    name,
                    train,
                    prefixes,
                    meta,
                    keys,
                    origin,
                    seed,
                    tree_settings,
                    tree_seed,
                )
            )
        elif name in INCREMENT_MODELS:
            preds[name] = increment_paths(name, train, prefixes, origin)
        else:
            preds[name] = neural_paths(
                name, train, prefixes, meta, keys, origin, steps, seed, neural_settings
            )
    start = (
        prefixes.groupby("scenario")
        .tail(1)
        .sort_values("scenario")
        .IFIR_RATE.to_numpy()
    )
    rows["Persistence"] = start[ii]
    for name, values in preds.items():
        vals = values[ii, jj]
        if not np.isfinite(vals).all():
            raise ValueError(f"Nonfinite forecasts for {name}")
        if name in NEURAL_MODELS:
            rows[name + "_raw"] = vals
            delivered = np.maximum(values.astype(float), start[:, None])
            vals = np.maximum.accumulate(delivered, axis=1)[ii, jj]
        rows[name] = vals
    rows["origin_rate"] = start[ii]
    return rows.merge(meta[KEY], left_on="batch", right_index=True)


def write_parquet(df, file):
    tmp = file.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, file)


def summarize(frame, raw, models, output):
    metrics = []
    for age, part in frame.groupby("origin"):
        scored = part.dropna(subset=["actual"])
        for model in models:
            err = scored[model] - scored.actual
            prev = part.groupby("batch")[model].shift()
            floor = prev.fillna(part.origin_rate)
            failed = (part[model] < floor) | (part[model] < 0)
            metrics.append(
                {
                    "origin": age,
                    "model": model,
                    "batches": part.batch.nunique(),
                    "scored_days": len(scored),
                    "mae": err.abs().mean(),
                    "mse": (err**2).mean(),
                    "wape": 100 * err.abs().sum() / scored.actual.abs().sum(),
                    "failed_paths": failed.groupby(part.batch).any().sum(),
                }
            )
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    completed = set(raw.loc[raw.IFIR_DAY == END, "batch"])
    endpoints = frame[(frame.day == END) & frame.batch.isin(completed)]
    endpoint_metrics = []
    for age, part in endpoints.groupby("origin"):
        for model in models:
            err = part[model] - part.actual
            endpoint_metrics.append(
                {
                    "origin": age,
                    "model": model,
                    "complete_batches": len(part),
                    "day120_mae": err.abs().mean(),
                    "day120_bias": err.mean(),
                }
            )
    pd.DataFrame(endpoint_metrics).to_csv(output / "endpoint_metrics.csv", index=False)


def issue_latest(raw, meta, models, steps, output, base_seed):
    # Each incomplete batch starts exactly where its own recorded history ends.
    last = raw.groupby("batch").IFIR_DAY.max()
    cases = last[last < END].rename("origin").reset_index()
    cases["scenario"] = cases.index
    latest = forecast_cases(
        raw, raw, meta, cases, models, steps, base_seed, tree_seed=base_seed
    )
    if len(latest) != int((END - last).sum()) or latest.actual.notna().any():
        raise ValueError("Incomplete latest forecast delivery")
    write_parquet(latest, output / "latest.parquet")
    latest.drop(columns="actual").to_csv(
        output / "latest.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    print(
        f"{len(meta)} total batches; {len(latest):,} outstanding days in {latest.batch.nunique()} batches",
        flush=True,
    )


def main(family=None, output=OUTPUT):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=family or TREE_MODELS + NEURAL_MODELS + INCREMENT_MODELS,
        default=family or TREE_MODELS + NEURAL_MODELS,
    )
    parser.add_argument(
        "--steps", type=int, default=100, help="Neural optimizer steps per annual fit"
    )
    parser.add_argument("--output", type=Path, default=output)
    parser.add_argument(
        "--seed", type=int, default=SEED, help="Base random seed (default 42)"
    )
    args = parser.parse_args()
    if args.steps < 1 or len(set(args.models)) != len(args.models):
        parser.error("Use a positive step budget and distinct model names.")
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    raw, meta = load_panel()
    if not 0 <= args.seed <= 2**31 - 1 - int(raw.YEAR.max()):
        parser.error(
            "Seed must fit a nonnegative signed 32-bit integer after adding the cohort year."
        )
    args.output.mkdir(parents=True, exist_ok=True)
    frames = []
    folds = {}
    for year in sorted(raw.YEAR.unique()):
        frame, date, n = run_year(
            raw, meta, int(year), args.models, args.steps, base_seed=args.seed
        )
        frames.append(frame)
        folds[str(year)] = {"training_as_of": str(date.date()), "training_rows": n}
    panel = pd.concat(frames, ignore_index=True).sort_values(["batch", "origin", "day"])
    if panel.duplicated(
        ["batch", "origin", "day"]
    ).any() or panel.batch.nunique() != len(meta):
        raise ValueError("Forecast coverage mismatch")
    model_columns = [
        c
        for c in panel
        if c not in KEY + ["batch", "origin", "day", "actual", "origin_rate"]
    ]
    write_parquet(panel, args.output / "paths.parquet")
    summarize(panel, raw, model_columns, args.output)
    issue_latest(raw, meta, args.models, args.steps, args.output, args.seed)
    packages = [
        "numpy",
        "pandas",
        "pyarrow",
        "torch",
        "neuralforecast",
        "lightgbm",
        "catboost",
        "xgboost-cpu",
        "xgboost",
    ]
    versions = {}
    for pkg in packages:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    manifest = {
        "seed": args.seed,
        "path_rule": "first >= origin; subsequent >= previous",
        "steps": args.steps,
        "models": args.models,
        "python": platform.python_version(),
        "packages": versions,
        "data_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "folds": folds,
        "latest_fit_rows": len(raw),
        "target": "recorded IFIR_RATE (incidents per device)",
        "report_date_assumption": "cohort month end + monitoring age in days",
        "output_sha256": {
            file: hashlib.sha256((args.output / file).read_bytes()).hexdigest()
            for file in [
                "paths.parquet",
                "latest.parquet",
                "latest.csv.gz",
                "metrics.csv",
                "endpoint_metrics.csv",
            ]
        },
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
