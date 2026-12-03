# Reproduce the six-model benchmark

This guide retrains and evaluates all six models under the fixed-origin protocol. To rebuild comparisons from the saved submission predictions, run `./run-local reproduce_archive.py` after installation. The [archive notes](experiments.md#archived-predictions) explain how those historical predictions were produced.

## 1 · Get the code and data

Use Bash on **Linux x86-64 with Python 3.13.18** for the verified CPU setup. Windows users can follow the same steps inside an x86-64 WSL2 Linux distribution. The checkout includes the batch data and historical prediction files.

```bash
git clone https://github.com/Barnett888/Smart-KPI-Enhancement.git
cd Smart-KPI-Enhancement
```

## 2 · Install the project environment

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/python -m pip install -r requirements-linux-cpu.lock
./run-local -m pip check
```

Look for `No broken requirements found`. The launcher selects this checkout’s environment for each command.

## 3 · Train all six models

```bash
./run-local experiments/multi_seed.py
```

The published benchmark uses three independent base seeds (17, 42 and 73). The runner verifies each run, then reports the equally weighted mean and sample standard deviation of each metric across seeds. Within each seed it fits each model for every historical cohort year and once more on the full observed extract for the open batches. Every model forecasts the same batch, origin and target-day combinations. The output also includes a flat persistence baseline and two ablations per tree model. Look for **484,409 historical forecast rows** and **8,615 outstanding days** in the verification summary.

### Individual model runs

The six named columns contain the non-decreasing forecasts. The neural runs also export `DeepAR_raw`, `TFT_raw` or `TiDE_raw` for comparison.

To reproduce one model on its own at seed 42 (use `--seed` to change it), copy its command. Each writes to a separate directory. The neural models use the same 100 optimizer steps per fit as the full benchmark.

| Model | Benchmark configuration | Standalone command |
|---|---|---|
| LightGBM | 128 boosting iterations, depth 5 | `./run-local experiments/fixed_origin.py --models LightGBM --output .cache/by-model/LightGBM` |
| XGBoost | 128 boosting iterations, depth 5, histogram tree method | `./run-local experiments/fixed_origin.py --models XGBoost --output .cache/by-model/XGBoost` |
| CatBoost | 128 boosting iterations, depth 5 | `./run-local experiments/fixed_origin.py --models CatBoost --output .cache/by-model/CatBoost` |
| DeepAR | One LSTM layer, 16 hidden units, 16 sampled trajectories | `./run-local experiments/fixed_origin.py --models DeepAR --output .cache/by-model/DeepAR` |
| TFT | Temporal Fusion Transformer, hidden size 16, one attention head | `./run-local experiments/fixed_origin.py --models TFT --output .cache/by-model/TFT` |
| TiDE | Time-series dense encoder, hidden size 16, decoder output size 8 | `./run-local experiments/fixed_origin.py --models TiDE --output .cache/by-model/TiDE` |

Verify any standalone run by passing its directory to the verifier. For example:

```bash
./run-local experiments/verify_fixed_origin.py --output .cache/by-model/TFT
```

## 4 · Compare the day-120 predictions for one open batch

Run this after the combined benchmark. It prints the batch identifiers and the last observed monitoring day, then displays each model’s forecast in incidents per 100 devices.

```bash
./run-local - <<'PYTHON'
import pandas as pd

models = ["LightGBM", "XGBoost", "CatBoost", "DeepAR", "TFT", "TiDE"]
latest = pd.read_parquet("forecasts/multi_seed/seed-42/latest.parquet")
batch = latest.loc[latest["day"].eq(120)].iloc[0]
print(batch[["YEAR", "MONTH", "BU", "SEGMENT2", "GEO", "origin"]].to_string())
print((batch[models].astype(float) * 100).rename("Incidents per 100 devices").to_string())
PYTHON
```

For the February 2025 commercial Chromebook batch in Asia Pacific, the last observation is day 110. The verified seed-42 day-120 forecasts are:

| LightGBM | XGBoost | CatBoost | DeepAR | TFT | TiDE |
|---:|---:|---:|---:|---:|---:|
| 0.396373 | 0.394823 | 0.456578 | 0.318247 | 0.334940 | 0.333629 |

These are forecasts in incidents per 100 devices. For accuracy, open `forecasts/multi_seed/metrics_summary.csv` for errors across observed future days or `endpoint_metrics_summary.csv` for the day-120 errors of completed batches. Compare models within the same forecast origin.

## 5 · Check the published scores and redraw the figures

The published [reference tables](reference/) include per-seed scores and their summaries. The files `metrics.csv` and `endpoint_metrics.csv` contain the corrected seed-42 scores. Check both multi-seed summaries on the pinned CPU environment:

```bash
diff -u docs/reference/metrics_summary.csv forecasts/multi_seed/metrics_summary.csv
diff -u docs/reference/endpoint_metrics_summary.csv forecasts/multi_seed/endpoint_metrics_summary.csv
./run-local experiments/readme_figures.py
```

An empty diff means the corresponding table matches. The figure command draws the batch example and six-model comparison from your run. To compare every forecast across two independent fits, follow the [exact replay instructions](experiments.md#forecast-files).

[Return to the project](../README.md)
