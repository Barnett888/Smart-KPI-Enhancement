"""Calendar-bounded zero-shot and full-parameter Chronos-2 adaptation."""

import math

import numpy as np
import pandas as pd
import torch
from forecast_panel import END, ORIGINS


MODEL_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"


def fine_tune(pipe, histories, ids, seed, device, origins=ORIGINS):
    """One shuffled pass over complete selected histories, one split per batch."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(ids)
    model = pipe.model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01)
    patch = model.chronos_config.output_patch_size
    probe = model.output_patch_embedding.output_layer.weight
    before = probe.detach().clone()
    for start in range(0, len(order), 16):
        inputs, targets = [], []
        for batch in order[start : start + 16]:
            rate = histories[batch]
            splits = [s + 1 for s in origins if s + 1 < len(rate)]
            split = int(rng.choice(splits)) if splits else len(rate) // 2
            inputs.append(torch.from_numpy(rate[:split].copy()))
            targets.append(torch.from_numpy(rate[split:].copy()))
        context = torch.nn.utils.rnn.pad_sequence(
            inputs, batch_first=True, padding_value=float("nan"), padding_side="left"
        ).to(device)
        target = torch.nn.utils.rnn.pad_sequence(
            targets, batch_first=True, padding_value=float("nan")
        ).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(
            context=context,
            future_target=target,
            num_output_patches=math.ceil(target.shape[1] / patch),
        ).loss
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    if torch.equal(probe.detach(), before):
        raise RuntimeError("Fine-tuning did not change the forecast head")
    model.eval()


@torch.inference_mode()
def forecast(pipe, rates, ids, seed, percent, origins=ORIGINS):
    frames = []
    for s in origins:
        group = rates.loc[ids].dropna(subset=[s])
        history = group.loc[:, :s].to_numpy()
        if not np.isfinite(history).all():
            raise ValueError("Incomplete forecast history")
        q, _ = pipe.predict_quantiles(
            list(history.astype("float32")),
            prediction_length=END - s,
            quantile_levels=[0.5],
            cross_learning=False,
            batch_size=32,
        )
        raw = np.stack([v.cpu().numpy()[0, :, 0] for v in q])
        anchored = np.column_stack([history[:, -1], raw])
        if not np.isfinite(anchored).all():
            raise ValueError("Non-finite forecast")
        pred = np.maximum.accumulate(anchored, axis=1)[:, 1:]
        frames.append(
            pd.DataFrame(
                {
                    "batch": np.repeat(group.index, END - s),
                    "origin": s,
                    "day": np.tile(np.arange(s + 1, END + 1), len(group)),
                    "forecast": pred.ravel(),
                    "raw": raw.ravel(),
                    "actual": group.loc[:, s + 1 : END].to_numpy().ravel(),
                    "seed": seed,
                    "percent": percent,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
