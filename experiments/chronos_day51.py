"""Day-51 zero-shot IFIR comparison. Optional dependency: chronos-forecasting==2.3.2."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos2Pipeline
from huggingface_hub import snapshot_download


DATA = Path(__file__).resolve().parents[1] / "data" / "PCSD_BU_RAW_DATA.csv"
BATCH = ["BU", "SEGMENT2", "GEO", "YEAR", "MONTH"]
MODEL_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


def main():
    records = pd.read_csv(DATA, keep_default_na=False)
    rates = records.pivot(index=BATCH, columns="IFIR_DAY", values="IFIR_RATE")
    rates = rates.loc[rates[51].notna()]
    history = rates.loc[:, range(52)].to_numpy()
    if not np.isfinite(history).all():
        raise ValueError("Expected daily records from day 0 through day 51.")
    torch.set_num_threads(4)
    checkpoint = snapshot_download("amazon/chronos-2", revision=MODEL_REVISION)
    model = Chronos2Pipeline.from_pretrained(checkpoint, device_map="cpu")
    with torch.inference_mode():
        quantiles, _ = model.predict_quantiles(
            list(history.astype("float32")),
            prediction_length=69,
            quantile_levels=[0.5],
            batch_size=32,
            cross_learning=False,
        )
    raw = np.stack([q.numpy()[0, :, 0] for q in quantiles])
    if not np.isfinite(raw).all():
        raise ValueError("Forecast contains a non-finite value.")
    anchored = np.column_stack([history[:, -1], raw])
    violations = (np.diff(anchored, axis=1) < 0).any(axis=1)
    forecast = np.maximum.accumulate(anchored, axis=1)[:, 1:]
    actual = rates.loc[:, range(52, 121)].to_numpy()
    error = forecast - actual
    positive = actual > 0
    print(f"Batches with a raw decrease: {violations.sum()} of {len(rates)}")
    print(f"Observed batch-days: {np.isfinite(actual).sum()}")
    print(f"Daily MAE per 100 devices: {100 * np.nanmean(np.abs(error)):.6f}")
    print(f"Day-120 MAE per 100 devices: {100 * np.nanmean(np.abs(error[:, -1])):.6f}")
    print(f"Mean signed RPE (%): {100 * (error[positive] / actual[positive]).mean():.6f}")


if __name__ == "__main__":
    main()
