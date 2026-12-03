"""Run the fixed-origin IFIR timing ablation and the recursive tree comparator."""

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["YEAR", "MONTH", "BU", "SEGMENT2", "GEO"]
SETTINGS = json.loads((ROOT / "models/best_tuned_params_lgb.json").read_text())
AGES = (7, 14, 30)


def load_panel():
    df = pd.read_csv(ROOT / "data/PCSD_BU_RAW_DATA.csv", keep_default_na=False)
    groups = df.sort_values(KEY + ["IFIR_DAY"]).groupby(KEY, sort=True)
    keys, counts, volumes = [], [], []
    for key, rows in groups:
        if rows.IFIR_DAY.max() < 120:
            continue
        assert np.array_equal(rows.IFIR_DAY, np.arange(121))
        assert rows.VOLUME.nunique() == 1 and rows.VOLUME.iloc[0] > 0
        assert (rows.CUM_FAILED_QTY.diff().dropna() >= 0).all()
        keys.append(key)
        volumes.append(rows.VOLUME.iloc[0])
        counts.append(rows.CUM_FAILED_QTY.to_numpy())
    return pd.DataFrame(keys, columns=KEY), np.asarray(counts), np.asarray(volumes)


def direct_features(meta, count, volume, age, days):
    features = meta.copy()
    features["volume"] = volume
    features["count"] = count[:, age]
    features["rate"] = count[:, age] / volume * 10000
    for window in (1, 3, 7):
        features[f"recent_{window}"] = count[:, age] - count[:, age - window]
    features = features.loc[features.index.repeat(len(days))].reset_index(drop=True)
    features["day"] = np.tile(days, len(meta))
    return features


def recursive_forecast(meta, rates, counts, volume, train, test, age):
    # Batch-vectorized version of the submission's recursive loop. Observed
    # numeric features are held at their cutoff values for all future rows.
    def rows(indices, days):
        base = meta.iloc[indices].to_numpy().repeat(len(days), axis=0)
        features = pd.DataFrame(base)
        features["day"] = np.tile(days, len(indices))
        features["volume"] = volume[indices].repeat(len(days))
        features["cum"] = counts[np.ix_(indices, days)].ravel()
        features["trend"] = (
            rates[np.ix_(indices, days)]
            - rates[np.ix_(indices, np.maximum(days - 1, 0))]
        ).ravel()
        for k in (1, 2, 3):
            features[f"lag{k}"] = rates[
                np.ix_(indices, np.maximum(days - k, 0))
            ].ravel()
        return features

    model = lgb.LGBMRegressor(
        **SETTINGS["lgb_hyperparameters"], verbosity=-1, random_state=42, n_jobs=2
    )
    history = rows(train, np.arange(121))
    model.fit(history.to_numpy(), rates[train].ravel())
    prefix = rows(test, np.arange(age + 1))
    bias = np.maximum(
        0,
        (
            rates[test, : age + 1]
            - model.booster_.predict(prefix.to_numpy(), num_threads=2).reshape(
                len(test), -1
            )
        ).mean(axis=1),
    )
    x = rows(test, np.array([age]))
    lags = [x[f"lag{k}"].to_numpy().copy() for k in (1, 2, 3)]
    prev = rates[test, age]
    out = []
    inf = SETTINGS["inference_parameters"]
    rng = np.random.default_rng(42)
    for day in range(age + 1, 121):
        x["day"] = day
        noise = (
            inf["base_noise"]
            if len(out) < 2
            else np.clip(
                np.std(np.diff(out[-6:], axis=0), axis=0) * 2.5,
                inf["min_noise"],
                inf["max_noise"],
            )
        )
        for k, scale in enumerate((2.0, 1.7, 1.4)):
            x[f"lag{k + 1}"] = lags[k] * (
                1 + noise * rng.uniform(-0.5, scale, len(test))
            )
        pred = np.maximum(
            prev, model.booster_.predict(x.to_numpy(), num_threads=2) + bias
        )
        out.append(pred)
        prev = pred
        lags = [pred, *lags[:2]]
    return np.array(out).T * 10000


def run():
    keys, counts, volume = load_panel()
    month = keys.YEAR * 12 + keys.MONTH
    train = np.flatnonzero(month <= 2023 * 12 + 8)
    test = np.flatnonzero(month >= 2024 * 12 + 1)
    rates = counts / volume[:, None]

    # Fit vocabulary on training metadata. Unknown category gets zero indicators.
    def encode(frame):
        return pd.get_dummies(frame.astype(str), dtype=float, drop_first=False)

    vocab = encode(keys.iloc[train]).columns
    meta = encode(keys).reindex(columns=vocab, fill_value=0)
    peer_key = list(keys[["BU", "SEGMENT2", "GEO"]].itertuples(index=False, name=None))
    peer_ids = {key: [i for i in train if peer_key[i] == key] for key in set(peer_key)}
    summary = []
    print("Train and test batches", len(train), len(test))
    # Use the historical trainer's dropped-reference encoding for its comparator.
    legacy_cols = []
    for field in ("BU", "SEGMENT2", "GEO", "YEAR", "MONTH"):
        levels = sorted(keys.iloc[train][field].unique())
        legacy_cols.extend(f"{field}_{level}" for level in levels[1:])
    for age in AGES:
        days = np.arange(age + 1, 121)
        actual = rates[test][:, days] * 10000
        start = rates[test, age, None] * 10000
        predictions = {"flat": np.broadcast_to(start, actual.shape)}
        rem = (rates[:, days] - rates[:, age, None]) * 10000
        predictions["peers"] = start + np.stack(
            [np.median(rem[peer_ids[peer_key[i]] or train], axis=0) for i in test]
        )
        predictions["recursive"] = recursive_forecast(
            meta[legacy_cols], rates, counts, volume, train, test, age
        )
        # Direct models share the same training horizons, objective and capacity.
        fit_days = np.unique(np.r_[days[::7], 120])
        x = direct_features(
            meta.iloc[train], counts[train], volume[train], age, fit_days
        )
        y = ((rates[train][:, fit_days] - rates[train, age, None]) * 10000).ravel()
        future = direct_features(meta.iloc[test], counts[test], volume[test], age, days)
        for name in ("current", "timing"):
            cols = [c for c in x if name == "timing" or not c.startswith("recent_")]
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=150,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.04,
                verbosity=-1,
                n_jobs=2,
                random_state=42,
            )
            model.fit(x[cols], y)
            change = model.predict(future[cols]).reshape(actual.shape)
            predictions[name] = start + np.maximum.accumulate(
                np.maximum(change, 0), axis=1
            )
        for name, pred in predictions.items():
            if (
                not np.isfinite(pred).all()
                or (np.diff(pred, axis=1, prepend=start) < 0).any()
            ):
                raise ValueError(
                    f"{name} produced an invalid cumulative path at day {age}"
                )
            error = np.abs(pred - actual)
            for i, endpoint, curve in zip(test, error[:, -1], error.mean(axis=1)):
                summary.append([*keys.iloc[i], volume[i], age, name, endpoint, curve])
    result = pd.DataFrame(
        summary, columns=KEY + ["volume", "age", "model", "endpoint", "curve"]
    )
    for metric in ("endpoint", "curve"):
        print(
            metric,
            result.pivot_table(index="age", columns="model", values=metric).round(2),
        )
        delta = result.pivot(index=KEY + ["age"], columns="model", values=metric)
        delta = (delta.timing - delta.current).rename("delta").reset_index()
        for age, part in delta.groupby("age"):
            # Paired resampling of whole delivery months keeps within-month dependence.
            blocks = (
                part.groupby(["YEAR", "MONTH"]).delta.agg(["sum", "size"]).to_numpy()
            )
            draws = np.random.default_rng(42).integers(
                len(blocks), size=(10000, len(blocks))
            )
            samples = blocks[draws].sum(axis=1)
            print(
                age,
                "timing minus current",
                round(part.delta.mean(), 2),
                "95% interval",
                np.quantile(samples[:, 0] / samples[:, 1], [0.025, 0.975]).round(2),
            )
    print(
        "Median endpoint error",
        result.pivot_table(
            index="age", columns="model", values="endpoint", aggfunc="median"
        ).round(2),
    )
    pivot = result.pivot(
        index=KEY + ["volume", "age"], columns="model", values="endpoint"
    )
    pivot["delta"] = pivot.timing - pivot.current
    by_volume = pivot.reset_index()
    by_volume["volume_group"] = pd.cut(by_volume.volume, [0, 100, 1000, np.inf])
    print(
        "Endpoint timing minus current, by volume",
        by_volume.groupby(["age", "volume_group"], observed=True)
        .delta.agg(["size", "mean"])
        .round(2),
    )
    return result


if __name__ == "__main__":
    run()
