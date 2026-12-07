"""Audit delivered paths against the dated source panel, with a record per origin and run."""

import numpy as np
import pandas as pd

from fixed_origin import END, NEURAL_MODELS, ORIGINS, ROOT, TREE_MODELS, load_panel
from multi_seed import DEFAULT_SEEDS
from overall_metrics import KEY


def indexed(path):
    return pd.read_parquet(path).set_index(KEY).sort_index()


def main():
    source, meta = load_panel()
    rates = source.pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE")
    expected = []
    for origin in ORIGINS:
        eligible = rates.loc[rates[origin].notna()]
        horizon = END - origin
        keys = pd.MultiIndex.from_product([eligible.index, [origin], range(origin + 1, END + 1)], names=KEY)
        expected.append(pd.DataFrame({
            "actual": eligible.loc[:, origin + 1:END].to_numpy().ravel(),
            "anchor": np.repeat(eligible[origin].to_numpy(), horizon),
        }, index=keys))
    reference = pd.concat(expected).sort_index()
    records = []

    def audit(frame, column, model, seed):
        pd.testing.assert_index_equal(frame.index, reference.index)
        pd.testing.assert_series_equal(frame.actual, reference.actual, check_exact=True)
        pred = frame[column]
        if not np.isfinite(pred).all() or pred.lt(reference.anchor).any():
            raise ValueError(f"Invalid forecast for {model}, seed {seed}")
        if pred.groupby(level=KEY[:2]).diff().lt(0).any():
            raise ValueError(f"Decreasing path for {model}, seed {seed}")
        for origin in ORIGINS:
            actual = frame.actual.xs(origin, level="origin")
            error = (pred.xs(origin, level="origin") - actual).abs()
            endpoints = error.xs(END, level="day").dropna()
            daily = error.drop(END, level="day").dropna()
            records.append(dict(model=model, seed=seed, origin=origin,
                                issued_batches=actual.index.unique("batch").size,
                                predicted_rows=len(actual), observed_rows=actual.count(),
                                before_120_batches=daily.index.unique("batch").size,
                                before_120_rows=len(daily), endpoint_batches=len(endpoints),
                                before_120_mae=daily.groupby(level="batch").mean().mean(),
                                endpoint_mae=endpoints.mean()))

    runs = ROOT / "forecasts"
    base = indexed(runs / "increments/paths.parquet")
    audit(base, "PooledAgeProfile", "Pooled increments", "deterministic")
    for seed in DEFAULT_SEEDS:
        base = indexed(runs / f"multi_seed/seed-{seed}/paths.parquet")
        ablations = [f"{tree}_{variant}" for tree in TREE_MODELS for variant in ("no_noise", "no_lags")]
        for model in (*TREE_MODELS, *NEURAL_MODELS, *ablations):
            audit(base, model, model, seed)
        for pct in ((0, 10, 50, 100) if seed == 17 else (10, 50, 100)):
            for folder, model in [("chronos_adaptation", "Chronos-2"), ("timesfm_adaptation", "TimesFM 2.5")]:
                parts = []
                for year in sorted(meta.YEAR.unique()):
                    fold = indexed(runs / folder / f"{year}-{pct}-{seed}.parquet")
                    ids = meta.index[meta.YEAR == year]
                    pd.testing.assert_index_equal(fold.index, reference.loc[ids].index)
                    if "seed" in fold and not (fold.seed.eq(seed) & fold.percent.eq(pct)).all():
                        raise ValueError("Fold settings disagree with its filename")
                    parts.append(fold)
                frame = pd.concat(parts).sort_index()
                label = f"{model}, {pct}%" if pct else f"{model}, zero-shot"
                audit(frame, "forecast", label, seed if pct else "single inference")

    folder = runs / "chronos3_small"
    original = indexed(folder / "paths.parquet")
    text_original = indexed(folder / "text_paths.parquet")
    for seed in DEFAULT_SEEDS:
        replay = folder / f"replay-{seed}"
        plain = indexed(replay / "paths.parquet")
        assert plain.seed.eq(seed).all()
        pd.testing.assert_frame_equal(plain.drop(columns="seed"), original.drop(columns="seed"), check_exact=True)
        text = indexed(replay / "text_paths.parquet")
        pd.testing.assert_frame_equal(text, text_original, check_exact=True)
        pd.testing.assert_series_equal(plain.forecast, text.published, check_names=False, check_exact=True)
        audit(plain, "forecast", "Chronos-3 Small, zero-shot", seed)
        audit(text, "matched", "Chronos-3 Small, matched series-only", seed)
        audit(text, "text", "Chronos-3 Small, IFIR description", seed)

    out = ROOT / "docs/reference/coverage_by_run.csv"
    pd.DataFrame(records).to_csv(out, index=False)
    print(f"Verified {len(reference):,} forecast keys for each of {len(records) // len(ORIGINS)} runs")


if __name__ == "__main__":
    main()
