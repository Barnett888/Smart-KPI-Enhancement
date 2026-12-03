# From clone to first forecast

## 1 · Get the code and data

Use Bash on **Linux x86-64 with Python 3.13.18** for the verified CPU setup. Windows users can follow the same steps inside an x86-64 WSL2 Linux distribution. The checkout includes the batch data and historical prediction files.

```bash
git clone https://github.com/Barnett888/CIKM2026.git
cd CIKM2026
```

## 2 · Install the project environment

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/python -m pip install -r requirements-linux-cpu.lock
./run-local -m pip check
```

Look for `No broken requirements found`. The launcher selects this checkout’s environment for each command.

## 3 · Forecast with LightGBM

```bash
./run-local experiments/fixed_origin.py --models LightGBM --output .cache/first-run
./run-local experiments/verify_fixed_origin.py --output .cache/first-run
```

The first command fits LightGBM, its two ablations and the persistence baselines. The second checks the forecast keys, observed targets and path constraints. With the supplied extract, look for **484,409** historical forecast rows and **8,615** outstanding rows.

## 4 · Inspect a day-120 prediction

```bash
./run-local - <<'PYTHON'
import pandas as pd

latest = pd.read_parquet(".cache/first-run/latest.parquet")
columns = ["YEAR", "MONTH", "BU", "SEGMENT2", "GEO", "origin", "day", "LightGBM"]
print(latest.loc[latest["day"] == 120, columns].head().to_string(index=False))
PYTHON
```

Each row identifies an open batch, its last observed day (`origin`), and its predicted day-120 rate. Multiply the stored rate by 100 to compare it with the example figure.

## 5 · Run the full benchmark and redraw the figures

```bash
./run-local experiments/fixed_origin.py
./run-local experiments/verify_fixed_origin.py
./run-local experiments/readme_figures.py
```

The full run adds XGBoost, CatBoost, DeepAR, TFT and TiDE. It writes the forecasts and scores to `forecasts/fixed_origin/`. The final command uses those outputs to regenerate both README figures in `docs/figures/`.

[Return to Smart KPI](../README.md)
