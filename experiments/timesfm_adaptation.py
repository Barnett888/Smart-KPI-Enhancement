"""Matched TimesFM 2.5 evaluation using the archived Chronos-2 cohort selections."""
import gc

import numpy as np
import pandas as pd
import torch
import timesfm
from huggingface_hub import snapshot_download
from timesfm.torch import util

from fixed_origin import END, ORIGINS, ROOT, load_panel, training_cutoff, write_parquet

REVISION = "1d952420fba87f3c6dee4f240de0f1a0fbc790e3"
OUT = ROOT / "forecasts/timesfm_adaptation"


def adapt(model, histories, ids, seed, origins=ORIGINS):
    """Train the backbone and short-horizon quantiles on one split per history."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(ids)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-6, weight_decay=0.01, fused=True)
    levels = torch.tensor(model.config.quantiles, device=model.device)
    model.train()
    probe = model.output_projection_point.state_dict()
    probe_key = next(iter(probe))
    before = probe[probe_key].clone()
    for start in range(0, len(order), 16):
        prefix, targets = [], []
        for batch in order[start:start + 16]:
            series = histories[batch]
            splits = [s + 1 for s in origins if s + 1 < len(series)]
            split = int(rng.choice(splits)) if splits else len(series) // 2
            prefix.append(series[:split])
            targets.append(series[split:])
        length = ((max(map(len, prefix)) + model.p - 1) // model.p) * model.p
        x = np.full((len(prefix), length), np.nan, dtype='float32')
        y = np.full((len(prefix), max(map(len, targets))), np.nan, dtype='float32')
        for j, (ctx, future) in enumerate(zip(prefix, targets)):
            x[j, -len(ctx):] = ctx
            y[j, :len(future)] = future
        patches = torch.from_numpy(x).to(model.device).reshape(len(prefix), -1, model.p)
        mask = patches.isnan()
        patches = patches.nan_to_num()
        n = mu = sigma = torch.zeros(len(prefix), device=model.device)
        normalized = []
        for i in range(patches.shape[1]):
            (n, mu, sigma), _ = util.update_running_stats(n, mu, sigma, patches[:, i], mask[:, i])
            normalized.append(util.revin(patches[:, i], mu, sigma).masked_fill(mask[:, i], 0))
        target = torch.from_numpy(y).to(model.device)
        valid = target.isfinite()
        target = util.revin(target.nan_to_num(), mu, sigma)
        optimizer.zero_grad(set_to_none=True)
        (_, _, output, _), _ = model(torch.stack(normalized, dim=1), mask)
        q = output[:, -1].reshape(len(prefix), model.o, model.q)[:, :y.shape[1], 1:]
        residual = target[..., None] - q
        loss = torch.maximum(levels * residual, (levels - 1) * residual)[valid].mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    if torch.equal(before, model.output_projection_point.state_dict()[probe_key]):
        raise RuntimeError("Forecast head did not change")
    model.eval()


@torch.inference_mode()
def forecast(pipe, rates, origins=ORIGINS):
    pieces = []
    for s in origins:
        group = rates.dropna(subset=[s])
        context = group.loc[:, :s].to_numpy()
        assert np.isfinite(context).all()
        median, _ = pipe.forecast(horizon=END-s, inputs=list(context.astype('float32')))
        assert np.isfinite(median).all()
        anchored = np.column_stack([context[:, -1], median])
        pieces.append(pd.DataFrame(dict(batch=np.repeat(group.index, END-s), origin=s,
            day=np.tile(np.arange(s+1, END+1), len(group)), raw=median.ravel(),
            forecast=np.maximum.accumulate(anchored, axis=1)[:, 1:].ravel(),
            actual=group.loc[:, s+1:END].to_numpy().ravel())))
    return pd.concat(pieces, ignore_index=True)


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    checkpoint = snapshot_download("google/timesfm-2.5-200m-pytorch", revision=REVISION, local_files_only=True)
    raw, meta = load_panel()
    rates = raw.pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE")
    OUT.mkdir(exist_ok=True)
    for year in sorted(meta.YEAR.unique()):
        cutoff = training_cutoff(raw, year)
        train = raw[raw.report_date <= cutoff]
        histories = {i: g.IFIR_RATE.to_numpy(dtype="float32") for i, g in train.groupby("batch") if len(g) >= 2}
        cohort = rates.loc[meta.index[meta.YEAR == year]]
        for seed in (17, 42, 73):
            for pct in ((0, 10, 50, 100) if seed == 17 else (10, 50, 100)):
                name = f"{year}-{pct}-{seed}"
                dest = OUT / (name + ".parquet")
                if dest.exists():
                    continue
                torch.manual_seed(int(seed+year))
                pipe = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint, torch_compile=False)
                pipe.compile(timesfm.ForecastConfig(max_context=128, max_horizon=128, per_core_batch_size=32,
                    force_flip_invariance=False, infer_is_positive=False))
                if pct:
                    ids = pd.read_csv(ROOT / "forecasts/chronos_adaptation" / (name + ".csv"))
                    assert ids.cutoff.eq(str(cutoff.date())).all()
                    assert all(len(histories[i]) == n for i,n in zip(ids.batch, ids.training_days))
                    adapt(pipe.model, histories, ids.batch.to_numpy(), seed+year)
                rows = forecast(pipe, cohort)
                write_parquet(rows, dest)
                print(name, len(rows), flush=True)
                del pipe
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
