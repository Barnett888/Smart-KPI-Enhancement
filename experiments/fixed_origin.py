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

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PCSD_BU_RAW_DATA.csv"
OUTPUT = ROOT / "forecasts" / "fixed_origin"
KEY = ["YEAR", "MONTH", "BU", "SEGMENT2", "GEO"]
ORIGINS = (21, 51, 82, 110)
END = 120
SEED = 42
WINDOW = 14
BLOCK = 7
TREE_MODELS = ("LightGBM", "XGBoost", "CatBoost")
NEURAL_MODELS = ("DeepAR", "TFT", "TiDE")
INCREMENT_MODELS = ("AgeProfile", "PooledAgeProfile", "PrefixPace")


def load_panel():
    raw = pd.read_csv(DATA, keep_default_na=False)
    raw = raw.sort_values(KEY + ["IFIR_DAY"]).reset_index(drop=True)
    groups = raw.groupby(KEY, sort=True)
    if not np.array_equal(groups.cumcount(), raw.IFIR_DAY):
        raise ValueError("Each batch must have consecutive ages starting at day zero.")
    if (groups.VOLUME.nunique() != 1).any() or (raw.VOLUME <= 0).any():
        raise ValueError("Expected positive constant batch volumes.")
    if raw.IFIR_DAY.max() != END or not np.isfinite(raw.IFIR_RATE).all():
        raise ValueError("Unexpected final age or invalid rate.")
    if raw.IFIR_RATE.lt(0).any() or groups.IFIR_RATE.diff().lt(0).any():
        raise ValueError(
            "Expected nonnegative, non-decreasing cumulative IFIR within each batch."
        )
    raw["batch"] = groups.ngroup()
    meta = raw.drop_duplicates("batch").set_index("batch")[KEY + ["VOLUME"]]
    dates = pd.to_datetime({"year": raw.YEAR, "month": raw.MONTH, "day": 1})
    raw["report_date"] = (
        dates + pd.offsets.MonthEnd(0) + pd.to_timedelta(raw.IFIR_DAY, unit="D")
    )
    return raw, meta


def tree_features(static, day, volume, last, previous, oldest, count, include_lags):
    parts = [static, np.column_stack([day, volume, count, last - previous])]
    if include_lags:
        parts.append(np.column_stack([last, previous, oldest]))
    return np.column_stack(parts)


def fit_tree(name, x, y, settings, tree_seed):
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    cls, options = {
        "LightGBM": (
            LGBMRegressor,
            {
                "n_jobs": 2,
                "verbosity": -1,
                "deterministic": True,
                "force_col_wise": True,
            },
        ),
        "XGBoost": (XGBRegressor, {"n_jobs": 2, "tree_method": "hist"}),
        "CatBoost": (
            CatBoostRegressor,
            {"thread_count": 2, "verbose": False, "allow_writing_files": False},
        ),
    }[name]
    # Fixed common capacity. The archived settings were tuned on the entire extract.
    capacity = {"n_estimators": 128, "max_depth": 5, "learning_rate": 0.05}
    capacity.update(settings or {})
    model = cls(random_state=tree_seed, **capacity, **options)
    model.fit(x, y)
    return model


def tree_matrix(rows, encoded, include_lags):
    grouped = rows.groupby("batch", sort=False)
    lags = [
        grouped.IFIR_RATE.shift(i)
        .fillna(grouped.IFIR_RATE.transform("first"))
        .to_numpy()
        for i in (1, 2, 3)
    ]
    prior_count = grouped.CUM_FAILED_QTY.shift().fillna(
        grouped.CUM_FAILED_QTY.transform("first")
    )
    x = tree_features(
        encoded[rows.batch],
        rows.IFIR_DAY,
        rows.VOLUME,
        *lags,
        prior_count,
        include_lags,
    )
    return x


def tree_paths(name, train, prefixes, meta, keys, origin, seed, settings, tree_seed):
    columns = list(
        pd.get_dummies(meta.loc[train.batch.unique(), KEY].astype(str), dtype=float)
    )
    encoded = (
        pd.get_dummies(meta[KEY].astype(str), dtype=float)
        .reindex(columns=columns, fill_value=0)
        .to_numpy()
    )
    histories = prefixes.groupby("scenario", sort=True)
    # Different origins duplicate a batch. Lag and calibration calculations stay within a scenario.
    prefix_rows = prefixes.copy()
    prefix_rows["batch"] = prefix_rows.scenario
    vol = meta.loc[keys, "VOLUME"].to_numpy()
    last_rows = histories.tail(1).sort_values("scenario")
    buffers = []
    for lag in range(3):
        buffers.append(
            prefixes.loc[prefixes.IFIR_DAY == prefixes.origin - lag]
            .sort_values("scenario")
            .IFIR_RATE.to_numpy()
        )
    out = {}
    for include_lags in (True, False):
        x = tree_matrix(train, encoded, include_lags)
        mask = train.IFIR_DAY.to_numpy() > 0
        model = fit_tree(
            name, x[mask], train.IFIR_RATE.to_numpy()[mask], settings, tree_seed
        )
        x_prefix = tree_matrix(prefix_rows, encoded[keys], include_lags)
        prefix_mask = prefixes.IFIR_DAY > 0
        residual = prefixes.loc[prefix_mask, "IFIR_RATE"].to_numpy() - model.predict(
            x_prefix[prefix_mask]
        )
        bias = (
            pd.Series(residual)
            .groupby(prefixes.loc[prefix_mask, "scenario"].to_numpy())
            .mean()
            .clip(lower=0)
            .to_numpy()
        )
        for noise_enabled in (True, False) if include_lags else (False,):
            rng = np.random.default_rng(seed)
            lags = np.vstack(buffers).copy()
            prev = lags[0].copy()
            count = last_rows.CUM_FAILED_QTY.to_numpy().copy()
            steps = []
            for lead in range(1, END - origin.min() + 1):
                x = tree_features(
                    encoded[keys], origin + lead, vol, *lags, count, include_lags
                )
                if noise_enabled:
                    amp = (
                        0.01
                        if len(steps) < 2
                        else np.clip(
                            2.5 * np.diff(steps[-6:], axis=0).std(axis=0), 0.005, 0.015
                        )
                    )
                    for j, high in enumerate((2.0, 1.7, 1.4)):
                        x[:, -3 + j] *= 1 + amp * rng.uniform(-0.5, high, len(keys))
                pred = np.maximum(prev, model.predict(x) + bias)
                steps.append(pred)
                prev = pred
                count = pred * vol
                lags = np.vstack([pred, lags[:2]])
            suffix = (
                "" if noise_enabled else ("_no_noise" if include_lags else "_no_lags")
            )
            out[name + suffix] = np.stack(steps, axis=1)
    return out


def neural_paths(name, train, prefixes, meta, keys, origin, steps, seed):
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.models import TFT, DeepAR, TiDE

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    static = pd.get_dummies(meta[KEY].astype(str), dtype=float)
    known = static.loc[train.batch.unique()].any()
    static = static.loc[:, known].copy()
    static["log_volume"] = np.log1p(meta.VOLUME) / 10
    options = {
        "h": BLOCK,
        "input_size": WINDOW,
        "max_steps": steps,
        "random_seed": seed,
        "learning_rate": 0.001,
        "scaler_type": "standard",
        "batch_size": 32,
        "windows_batch_size": 64,
        "valid_batch_size": 128,
        "stat_exog_list": list(static),
        "accelerator": "cpu",
        "devices": 1,
        "logger": False,
        "enable_progress_bar": False,
        "enable_checkpointing": False,
        "enable_model_summary": False,
    }
    if name == "DeepAR":
        model = DeepAR(
            **options, lstm_hidden_size=16, lstm_n_layers=1, trajectory_samples=16
        )
    elif name == "TFT":
        model = TFT(**options, hidden_size=16, n_head=1)
    else:
        model = TiDE(
            **options, hidden_size=16, decoder_output_dim=8, temporal_decoder_dim=16
        )
    nf = NeuralForecast(models=[model], freq=1)
    fit = train.rename(
        columns={"batch": "unique_id", "IFIR_DAY": "ds", "IFIR_RATE": "y"}
    )[["unique_id", "ds", "y"]].copy()
    # Keep a complete window for every series passed to the training loader.
    fit = fit.groupby("unique_id").filter(lambda g: len(g) >= WINDOW + BLOCK)
    ids = fit.unique_id.unique()
    fit_static = static.loc[ids].rename_axis("unique_id").reset_index()
    nf.fit(df=fit, static_df=fit_static)
    ctx = prefixes.rename(
        columns={"scenario": "unique_id", "IFIR_DAY": "ds", "IFIR_RATE": "y"}
    )[["unique_id", "ds", "y"]]
    ctx = ctx.groupby("unique_id", sort=True).tail(WINDOW)
    prediction_static = (
        static.loc[keys].reset_index(drop=True).rename_axis("unique_id").reset_index()
    )
    blocks = []
    for lead in range(1, END - origin.min() + 1, BLOCK):
        pred = nf.predict(df=ctx, static_df=prediction_static, verbose=False).set_index(
            ["unique_id", "ds"]
        )
        # Join using the model-returned keys; never assume loader/group order.
        ages = origin[:, None] + np.arange(lead, lead + BLOCK)
        expected = pd.MultiIndex.from_arrays(
            [np.repeat(np.arange(len(keys)), BLOCK), ages.ravel()],
            names=pred.index.names,
        )
        if not pred.index.is_unique or len(pred) != len(expected):
            raise ValueError("Duplicate or missing neural forecast keys")
        values = pred.loc[expected, name].to_numpy().reshape(len(keys), BLOCK)
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid {name} forecast")
        blocks.append(values)
        next_rows = expected.to_frame(index=False).assign(y=values.ravel())
        ctx = (
            pd.concat([ctx, next_rows])
            .sort_values(["unique_id", "ds"])
            .groupby("unique_id")
            .tail(WINDOW)
        )
    return np.column_stack(blocks)


def training_cutoff(raw, year):
    if year == raw.YEAR.min():
        return raw.report_date.min() + pd.Timedelta(days=min(ORIGINS))
    return pd.Timestamp(year=int(year), month=1, day=1) - pd.Timedelta(days=1)


def run_year(raw, meta, year, models, steps, tree_settings=None, base_seed=SEED):
    cohort = raw[raw.YEAR == year]
    cutoff = training_cutoff(raw, year)
    train = raw[raw.report_date <= cutoff]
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
    )
    return result, cutoff, len(train)


def increment_paths(name, train, prefixes, origin):
    """Accumulate nonnegative daily rates scaled by incidents observed since day zero."""
    histories = prefixes.groupby("scenario", sort=True)
    first, last = histories.first(), histories.last()
    observed_change = (
        (last.CUM_FAILED_QTY - first.CUM_FAILED_QTY) / last.VOLUME
    ).to_numpy()
    pace = observed_change / origin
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
    train, cohort, meta, cases, models, steps, seed, tree_settings=None, tree_seed=SEED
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
                name, train, prefixes, meta, keys, origin, steps, seed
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=TREE_MODELS + NEURAL_MODELS + INCREMENT_MODELS,
        default=TREE_MODELS + NEURAL_MODELS,
    )
    parser.add_argument(
        "--steps", type=int, default=100, help="Neural optimizer steps per annual fit"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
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
