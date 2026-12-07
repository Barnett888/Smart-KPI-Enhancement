"""Fit and forecast the trees model family on fixed-origin cohorts."""

import numpy as np
import pandas as pd

from forecast_panel import END, KEY, ROOT, TREE_MODELS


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
            prefixes.loc[prefixes.IFIR_DAY == (prefixes.origin - lag).clip(lower=0)]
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
        bias = np.zeros(len(keys))
        if prefix_mask.any():
            residual = prefixes.loc[prefix_mask, "IFIR_RATE"].to_numpy() - model.predict(
                x_prefix[prefix_mask]
            )
            bias = (
                pd.Series(residual)
                .groupby(prefixes.loc[prefix_mask, "scenario"].to_numpy())
                .mean()
                .clip(lower=0)
                .reindex(last_rows.scenario, fill_value=0.0)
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


if __name__ == "__main__":
    from fixed_origin import main

    main(TREE_MODELS, ROOT / "forecasts/trees_training")
