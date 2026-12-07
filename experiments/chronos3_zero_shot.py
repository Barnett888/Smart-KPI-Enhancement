"""Forecast each Lenovo batch independently with the pinned Chronos-3 Small model."""

import argparse

import torch
from chronos import Chronos3Pipeline
from huggingface_hub import snapshot_download

from chronos_adaptation import forecast
from fixed_origin import ROOT, load_panel, write_parquet


MODEL_REVISION = "807c03969daac1d7048aa2af2b7dadcee11d4747"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = snapshot_download(
        "amazon/chronos-3-small",
        revision=MODEL_REVISION,
        allow_patterns=["config.json", "model.safetensors"],
    )
    pipe = Chronos3Pipeline.from_pretrained(checkpoint, device_map=args.device)
    raw, meta = load_panel()
    rates = raw.pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE")
    paths = forecast(pipe, rates, meta.index, seed=17, percent=0)
    out = ROOT / "forecasts/chronos3_small/paths.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(paths, out)
    print(f"Wrote {len(paths):,} forecasts to {out}")


if __name__ == "__main__":
    main()
