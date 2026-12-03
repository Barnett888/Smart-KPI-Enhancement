"""Recompute the archived comparison and ablation tables from keyed predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "forecasts" / "archive_reproduction"
KEY = ["BU", "SEGMENT2", "GEO", "YEAR", "MONTH"]
INDEX = KEY + ["TIME_STEP"]
MODELS = {
    "LightGBM": "LGB",
    "XGBoost": "XGBoost",
    "CatBoost": "CAT",
    "DeepAR": "DEEPAR",
    "TFT": "TFT",
    "TiDE": "TIDE",
}
ABLATIONS = {"LightGBM": "lgb", "XGBoost": "xgb", "CatBoost": "cat"}


def read_file(path):
    cols = INDEX + ["DATA_TYPE", "IFIR_RATE", "PREDICTED_IFIR_RATE"]
    df = (
        pd.read_csv(
            path, keep_default_na=False, na_values=[""], usecols=lambda c: c in cols
        )
        .set_index(INDEX)
        .sort_index()
    )
    if not df.index.is_unique:
        raise ValueError(f"Duplicate batch/day in {path}")
    return df


def failures(series, truth):
    path = series.dropna().rename("p").reset_index()
    grouped = path.groupby(KEY)
    first = grouped.cumcount() == 0
    assert (grouped.TIME_STEP.diff().dropna() == 1).all()
    previous = path.loc[first, INDEX].copy()
    previous.TIME_STEP -= 1
    floor = 0.998 * grouped.p.shift()
    floor.loc[first] = 1.001 * truth.loc[pd.MultiIndex.from_frame(previous)].to_numpy()
    bad = (path.p < 0) | (path.p < floor - (1e-12 + 1e-7 * floor.abs()))
    by_batch = path.assign(bad=bad).groupby(KEY).bad.any()
    return int(by_batch.sum()), len(by_batch)


def errors(pred, truth):
    e = pred - truth
    return {
        "mae": e.abs().mean(),
        "mse": (e**2).mean(),
        "r2": 1 - (e**2).sum() / ((truth - truth.mean()) ** 2).sum(),
        "wape": 100 * e.abs().sum() / truth.abs().sum(),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ROOT / "data/PCSD_BU_RAW_DATA.csv", keep_default_na=False)
    truth = raw.rename(columns={"IFIR_DAY": "TIME_STEP"}).set_index(INDEX).IFIR_RATE
    comparisons = []
    ablations = []
    for tag in ("0_8", "0_05"):
        fraction = float(tag.replace("_", "."))
        scored = {}
        counts = {}
        for name, prefix in MODELS.items():
            frame = read_file(
                ROOT / f"forecasts/results/{prefix}_forecasts_ratio_{tag}.csv"
            )
            series = frame.query("DATA_TYPE == 'TEST'").PREDICTED_IFIR_RATE.dropna()
            assert np.allclose(
                frame.loc[series.index, "IFIR_RATE"], truth.loc[series.index]
            )
            scored[name] = series
            counts[name] = failures(frame.PREDICTED_IFIR_RATE, truth)
        matched = pd.concat(scored, axis=1, join="inner")
        subset = truth.loc[matched.index]
        comparison = pd.DataFrame(
            [
                dict(
                    fraction=fraction,
                    model=name,
                    matched_days=len(matched),
                    matched_batches=subset.groupby(level=KEY).ngroups,
                    **errors(matched[name], subset),
                    failed_paths=counts[name][0],
                    available_paths=counts[name][1],
                )
                for name in MODELS
            ]
        )
        comparison["rank"] = comparison.mae.rank(method="min").astype(int)
        comparisons.append(comparison.sort_values("rank"))
        for name, short in ABLATIONS.items():
            idx = scored[name].index
            target = truth.loc[idx]
            for v, label in enumerate(["Full", "w/o lags", "w/o perturbations"]):
                if v:
                    frame = read_file(
                        ROOT / f"ablation_{v}/ablation_{v}_{short}_{tag}.csv"
                    ).loc[idx]
                    series = frame.PREDICTED_IFIR_RATE
                    assert series.notna().all() and np.allclose(target, frame.IFIR_RATE)
                else:
                    series = scored[name]
                metrics = errors(series, target)
                if v == 0:
                    base = metrics["mae"]
                ablations.append(
                    {
                        "fraction": fraction,
                        "model": name,
                        "variant": label,
                        "matched_days": len(idx),
                        "mae": metrics["mae"],
                        "mse": metrics["mse"],
                        "delta_mae_pct": 100 * (metrics["mae"] / base - 1),
                    }
                )
    pd.concat(comparisons).to_csv(OUT / "table_6_1.csv", index=False)
    pd.DataFrame(ablations).to_csv(OUT / "table_6_2.csv", index=False)


if __name__ == "__main__":
    main()
