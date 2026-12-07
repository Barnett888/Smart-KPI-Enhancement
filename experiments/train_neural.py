"""Fit and forecast the neural model family on fixed-origin cohorts."""

import numpy as np
import pandas as pd

from forecast_panel import BLOCK, END, KEY, NEURAL_MODELS, ROOT, WINDOW


def neural_paths(name, train, prefixes, meta, keys, origin, steps, seed, settings=None):
    import torch
    from neuralforecast import NeuralForecast
    from neuralforecast.models import TFT, DeepAR, TiDE

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    static = pd.get_dummies(meta[KEY].astype(str), dtype=float)
    known = static.loc[train.batch.unique()].any()
    static = static.loc[:, known].copy()
    static["log_volume"] = np.log1p(meta.VOLUME) / 10
    settings = settings or {}
    width = settings.get("hidden_size", 16)
    options = {
        "h": BLOCK,
        "input_size": WINDOW,
        "max_steps": steps,
        "random_seed": seed,
        "learning_rate": settings.get("learning_rate", 0.001),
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
            **options,
            lstm_hidden_size=width,
            lstm_n_layers=settings.get("lstm_n_layers", 1),
            trajectory_samples=16,
        )
    elif name == "TFT":
        model = TFT(**options, hidden_size=width, n_head=settings.get("n_head", 1))
    else:
        model = TiDE(
            **options,
            hidden_size=width,
            decoder_output_dim=settings.get("decoder_output_dim", 8),
            temporal_decoder_dim=16,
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
    # For short histories extend the first known rate to the left of day zero.
    short = ctx.groupby("unique_id").size()
    padding = []
    for series, length in short[short < WINDOW].items():
        first = ctx.loc[ctx.unique_id.eq(series)].iloc[0]
        padding.append(pd.DataFrame({"unique_id": series, "ds": np.arange(length - WINDOW, 0),
                                     "y": first.y}))
    if padding:
        ctx = pd.concat([*padding, ctx]).sort_values(["unique_id", "ds"])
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


if __name__ == "__main__":
    from fixed_origin import main

    main(NEURAL_MODELS, ROOT / "forecasts/neural_training")
