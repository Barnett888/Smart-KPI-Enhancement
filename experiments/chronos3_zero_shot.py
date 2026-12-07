"""Forecast each Lenovo batch independently with the pinned Chronos-3 Small model."""

import argparse
from pathlib import Path

import torch
from chronos import Chronos3Pipeline
from huggingface_hub import snapshot_download

from chronos_adaptation import forecast
from fixed_origin import ROOT, load_panel, write_parquet


MODEL_REVISION = "807c03969daac1d7048aa2af2b7dadcee11d4747"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=ROOT / "forecasts/chronos3_small")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    checkpoint = snapshot_download(
        "amazon/chronos-3-small",
        revision=MODEL_REVISION,
        allow_patterns=["config.json", "model.safetensors"],
    )
    pipe = Chronos3Pipeline.from_pretrained(checkpoint, device_map=args.device)
    raw, meta = load_panel()
    rates = raw.pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE")
    paths = forecast(pipe, rates, meta.index, seed=args.seed, percent=0)
    out = args.output / "paths.parquet"
    write_parquet(paths, out)
    print(f"Wrote {len(paths):,} forecasts to {out}")


if __name__ == "__main__":
    main()
