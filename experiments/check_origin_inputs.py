"""Regression check: future outcomes and input row order must not affect forecasts."""

import numpy as np
import pandas as pd
from fixed_origin import (
    KEY,
    INCREMENT_MODELS,
    NEURAL_MODELS,
    TREE_MODELS,
    forecast_cases,
    load_panel,
)


def main():
    raw, meta = load_panel()
    # Use earlier batches for fitting and two different cutoff ages for predictions.
    fit = raw[(raw.YEAR == 2021) & (raw.MONTH == 1) & (raw.IFIR_DAY <= 21)]
    sample = raw[(raw.YEAR == 2022) & (raw.MONTH == 1)]
    ids = sample.batch.unique()[:2]
    sample = sample[sample.batch.isin(ids)].copy()
    cases = pd.DataFrame({"batch": ids, "origin": [21, 51], "scenario": [0, 1]})
    hidden = sample.copy()
    horizon = hidden.IFIR_DAY > hidden.batch.map(cases.set_index("batch").origin)
    hidden.loc[horizon, "IFIR_RATE"] += 10.0
    hidden.loc[horizon, "CUM_FAILED_QTY"] += 100000
    changed = hidden.sample(frac=1, random_state=10)
    args = {
        "meta": meta,
        "cases": cases,
        "models": TREE_MODELS + NEURAL_MODELS + INCREMENT_MODELS,
        "steps": 2,
        "seed": 42,
    }
    original = forecast_cases(fit, sample, **args)
    altered = forecast_cases(fit, changed, **args)
    ix = KEY + ["origin", "day"]
    original = original.set_index(ix).sort_index()
    altered = altered.set_index(ix).sort_index()
    assert not np.array_equal(original.actual, altered.actual)
    pd.testing.assert_frame_equal(
        original.drop(columns="actual"),
        altered.drop(columns="actual"),
        check_exact=True,
    )
    print(
        "Passed: all forecast columns and keys are identical after replacing future outcomes and shuffling input rows."
    )


if __name__ == "__main__":
    main()
