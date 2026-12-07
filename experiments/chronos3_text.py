"""Encode the fixed IFIR description and forecast the matched text comparison."""
import numpy as np
import pandas as pd
from chronos.chronos3.text import Chronos3TextEncoder, ForecastTexts, ItemTranslation, Statement

from forecast_panel import END

KEY = ["batch", "origin", "day"]
MODEL_REVISION = "807c03969daac1d7048aa2af2b7dadcee11d4747"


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
