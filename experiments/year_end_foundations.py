"""Forecast the held-out year-end cohort using fixed foundation-model settings."""
import argparse
import gc
import math

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download

from forecast_panel import COMPARISON_AGES, END, ROOT, load_panel, training_cutoff, year_end_cases

OUT = ROOT / ".cache/year-end"


def save(parts, model, seed, output):
    result = pd.concat(parts, ignore_index=True)
    if result.duplicated(["batch", "origin"]).any() or not np.isfinite(result.forecast).all():
        raise ValueError("Invalid day-120 forecasts")
    result.assign(model=model, seed=seed).to_csv(output / f"{model}_endpoints_{seed}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=["chronos2", "chronos3", "timesfm"])
    parser.add_argument("--fixed-ages", action="store_true",
                        help="Issue at days 30, 60 and 90 for the same year-end cohort.")
    parser.add_argument("--figure-paths", action="store_true",
                        help="Save seed-42 daily paths for the fixed-age chapter figure.")
    parser.add_argument("--replicate-2023", action="store_true",
                        help="Repeat the RQ3 zero-shot and full-adaptation comparison for 2023.")
    parser.add_argument("--horizon-paths", action="store_true",
                        help="Save daily forecasts for every seed and configuration in Table 6.3.")
    args = parser.parse_args()
    if args.horizon_paths and args.figure_paths:
        parser.error("Choose full horizon scoring or figure paths.")
    if args.replicate_2023 and (args.figure_paths or args.family == "chronos3"):
        parser.error("The 2023 comparison uses Chronos-2 and TimesFM endpoints.")
    if args.figure_paths:
        args.fixed_ages = True
    root = OUT / "replication-2023" if args.replicate_2023 else OUT
    output = root / "fixed-ages" if args.fixed_ages else root
    output.mkdir(parents=True, exist_ok=True)
    raw, _ = load_panel()
    year = 2023 if args.replicate_2023 else 2024
    cohort = raw[raw.YEAR == year]
    cases = year_end_cases(cohort, year)
    rates = cohort.pivot(index="batch", columns="IFIR_DAY", values="IFIR_RATE")
    histories = {i: g.IFIR_RATE.to_numpy(dtype="float32")
                 for i, g in raw[raw.report_date <= training_cutoff(raw, year)].groupby("batch")
                 if len(g) >= 2}
    groups = list(cases.groupby("origin"))
    origins = sorted(cases.origin.unique())
    # Keep adaptation origins fixed across experiments; vary only the test prefixes.
    if args.fixed_ages:
        groups = [(age, cases) for age in COMPARISON_AGES]
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    if args.family == "timesfm":
        import timesfm
        from timesfm_adaptation import REVISION, adapt, forecast
        checkpoint = snapshot_download("google/timesfm-2.5-200m-pytorch", revision=REVISION, local_files_only=True)
    elif args.family == "chronos2":
        from chronos import Chronos2Pipeline
        from chronos_adaptation import MODEL_REVISION, fine_tune, forecast
        checkpoint = snapshot_download("amazon/chronos-2", revision=MODEL_REVISION, local_files_only=True)
    else:
        from chronos import Chronos3Pipeline
        from chronos3_text import Chronos3TextEncoder, ENCODER_REVISION, MODEL_REVISION, run_origin
        from chronos_adaptation import forecast
        checkpoint = snapshot_download("amazon/chronos-3-small", revision=MODEL_REVISION, local_files_only=True,
                                       allow_patterns=["config.json", "model.safetensors"])
        encoder = snapshot_download("Qwen/Qwen3-Embedding-0.6B", revision=ENCODER_REVISION, local_files_only=True,
                                    allow_patterns=["*.json", "model.safetensors", "*.txt"], ignore_patterns=["*/*"])

    fractions = [0, 100] if args.replicate_2023 else [0, 10, 50, 100]
    for seed in ((42,) if args.figure_paths else (17, 42, 73)):
        perm = np.random.default_rng(seed + year).permutation(sorted(histories))
        for percent in ([0] if args.figure_paths or args.family == "chronos3" else fractions):
            name = {"timesfm": "TimesFM 2.5", "chronos2": "Chronos-2",
                    "chronos3": "Chronos-3 Small"}[args.family]
            name += ", " + (f"{percent}%" if percent else "zero-shot")
            torch.manual_seed(seed + year)
            selected = perm[:math.ceil(len(perm) * percent / 100)]
            if args.family == "timesfm":
                pipe = timesfm.TimesFM_2p5_200M_torch.from_pretrained(checkpoint, torch_compile=False)
                pipe.compile(timesfm.ForecastConfig(max_context=128, max_horizon=128, per_core_batch_size=32,
                                                    force_flip_invariance=False, infer_is_positive=False))
                if percent:
                    adapt(pipe.model, histories, selected, seed + year, origins=origins)
            elif args.family == "chronos2":
                pipe = Chronos2Pipeline.from_pretrained(checkpoint, device_map="cuda")
                if percent:
                    fine_tune(pipe, histories, selected, seed + year, "cuda", origins=origins)
            else:
                pipe = Chronos3Pipeline.from_pretrained(checkpoint, device_map="cuda")
                pipe.text_encoder = Chronos3TextEncoder(pipe.model.text_config, device="cuda", model_id=encoder)
            parts, controls = [], {"matched": [], "text": []}
            daily, text_daily = [], []
            for s, group in groups:
                ids = group.batch.to_numpy()
                data = rates.loc[ids]
                if args.figure_paths and args.family == "chronos3":
                    panel = cohort[cohort.batch.isin(ids) & cohort.IFIR_DAY.le(s)]
                    daily.append(run_origin(pipe, panel, s)["text"].rename("forecast").reset_index())
                    continue
                if args.family == "timesfm":
                    frame = forecast(pipe, data, origins=[s])
                else:
                    frame = forecast(pipe, data, ids, seed, percent, origins=[s])
                if args.figure_paths:
                    daily.append(frame[["batch", "origin", "day", "forecast"]])
                    continue
                if args.horizon_paths:
                    daily.append(frame[["batch", "origin", "day", "forecast"]])
                end = frame.loc[frame.day == END, ["batch", "origin", "day", "actual", "forecast"]].copy()
                end["origin_rate"] = end.batch.map(data[s])
                parts.append(end)
                if args.family == "chronos3":
                    panel = cohort[cohort.batch.isin(ids) & cohort.IFIR_DAY.le(s)]
                    paths = run_origin(pipe, panel, s)
                    if args.horizon_paths:
                        text_daily.append(paths.text.rename("forecast").reset_index())
                    matched = paths.xs(END, level="day")
                    for mode in controls:
                        controls[mode].append(end.assign(forecast=end.batch.map(matched[mode].droplevel("origin"))))
            if args.figure_paths:
                label = "Chronos-3 Small, text" if args.family == "chronos3" else name
                pd.concat(daily).to_parquet(output / f"{label}_paths.parquet", index=False)
                continue
            if args.horizon_paths:
                directory = ROOT / ".cache/horizon"
                if args.replicate_2023:
                    directory = directory / "2023"
                directory.mkdir(parents=True, exist_ok=True)
                for label, paths in [(name, daily), ("Chronos-3 Small, text", text_daily)]:
                    if paths:
                        pd.concat(paths, ignore_index=True).to_parquet(
                            directory / f"{label}_{seed}_{args.fixed_ages}.parquet", index=False)
            else:
                save(parts, name, seed, output)
            for mode, rows in controls.items():
                if rows and not args.horizon_paths:
                    save(rows, "Chronos-3 Small, " + mode, seed, output)
            print(name, seed, len(cases), flush=True)
            del pipe
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
