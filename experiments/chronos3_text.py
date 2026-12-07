"""Compare one fixed IFIR statement with matched and published series-only forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline
from chronos.chronos3.text import Chronos3TextEncoder, ForecastTexts, ItemTranslation, Statement
from huggingface_hub import snapshot_download

from chronos3_zero_shot import MODEL_REVISION
from fixed_origin import END, ORIGINS, ROOT, load_panel, write_parquet
from overall_metrics import KEY, batch_average


DESCRIPTION = (
    "This series is the cumulative number of recorded field incidents per delivered device "
    "in one Lenovo batch. Through monitoring day 120 the rate stays flat on days with "
    "no new incidents and rises when new incidents are recorded. Batch size is fixed."
)
ENCODER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def run_origin(pipe, panel, origin):
    horizon = END - origin
    cutoff = panel.loc[panel.IFIR_DAY == origin].set_index("batch")
    history = panel.loc[
        panel.batch.isin(cutoff.index) & (panel.IFIR_DAY <= origin),
        ["batch", "report_date", "IFIR_RATE"],
    ]
    statement = Statement(DESCRIPTION, type="mean_trend", variate="IFIR_RATE",
                          episodes=((-origin - 1, horizon - 1),))
    texts = ForecastTexts("D", horizon, 1, {
        str(batch): ItemTranslation(date, (statement,))
        for batch, date in cutoff.report_date.items()
    })
    forecasts = []
    for mode, text in [("matched", None), ("text", texts)]:
        pred = pipe.predict_df(
            history, text=text, prediction_length=horizon, freq="D", id_column="batch",
            timestamp_column="report_date", target="IFIR_RATE", quantile_levels=[0.5],
            cross_learning=False, symmetric_averaging=False, context_upsampling=False,
            trend_differencing=False, batch_size=32,
        )
        pred["origin"] = origin
        pred["day"] = origin + (pred.report_date - pred.batch.map(cutoff.report_date)).dt.days
        median = pred.set_index(KEY)["0.5"].sort_index()
        if not median.index.is_unique or not np.isfinite(median).all():
            raise ValueError("Invalid forecast keys or medians")
        anchor = median.index.get_level_values("batch").map(cutoff.IFIR_RATE)
        delivered = median.clip(lower=anchor).groupby(level=["batch", "origin"]).cummax()
        forecasts.append(delivered.rename(mode))
    return pd.concat(forecasts, axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=ROOT / "forecasts/chronos3_small")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    checkpoint = snapshot_download("amazon/chronos-3-small", revision=MODEL_REVISION,
                                   allow_patterns=["config.json", "model.safetensors"])
    encoder = snapshot_download("Qwen/Qwen3-Embedding-0.6B", revision=ENCODER_REVISION,
                                allow_patterns=["*.json", "model.safetensors", "*.txt"],
                                ignore_patterns=["*/*"])
    pipe = Chronos3Pipeline.from_pretrained(checkpoint, device_map=args.device)
    pipe.text_encoder = Chronos3TextEncoder(pipe.model.text_config, device=args.device, model_id=encoder)
    panel, _ = load_panel()
    parts = []
    for origin in ORIGINS:
        parts.append(run_origin(pipe, panel, origin))
        print(f"Completed issue day {origin}", flush=True)
    paths = pd.concat(parts).sort_index()
    base = pd.read_parquet(args.output / "paths.parquet").set_index(KEY).sort_index()
    pd.testing.assert_index_equal(paths.index, base.index)
    if paths.isna().any().any():
        raise ValueError("Missing forecast")
    paths["published"] = base.forecast
    paths["actual"] = base.actual
    output = args.output
    write_parquet(paths.reset_index(), output / "text_paths.parquet")
    scored = paths.dropna(subset=["actual"])
    day = scored.index.get_level_values("day")
    scores = []
    for period, rows in [("before_day_120", scored[day < END]), ("day_120", scored[day == END])]:
        for mode in ["published", "matched", "text"]:
            losses = batch_average((rows[mode] - rows.actual).abs())
            scores.append(dict(period=period, mode=mode, mae=losses.mean(), batches=len(losses),
                               forecasts=len(rows)))
    results = pd.DataFrame(scores)
    results.to_csv(args.output / "text_scores.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
