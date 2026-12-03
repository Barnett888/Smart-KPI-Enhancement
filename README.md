# Smart KPI · Forecasting field incidents

A quality team monitors each batch of devices for 120 days after delivery. On day 51, the team knows how many incidents have appeared so far, but the batch still has 69 days left to run. **What incident rate should the team expect on day 120, and how might it get there?**

Smart KPI forecasts the **Initial Field Incident Rate (IFIR)** for each product, channel, region and delivery month. It takes the observed part of the daily rate history and predicts one value for every remaining day. Completed batches let us test forecasts against what happened. Open batches are where the team still needs a forecast.

[🧭 Run the project](#walkthrough) &nbsp;·&nbsp; [📊 Compare models](#results) &nbsp;·&nbsp; [📦 Read the outputs](#outputs) &nbsp;·&nbsp; [📖 Rebuild Chapter 6](#chapter)

[![Day-51 LightGBM forecast for an October 2021 commercial Chromebook batch in Asia Pacific. The forecast jumps above the observed rate at first, then ends below it.](docs/figures/forecast-example.png)](docs/figures/forecast-example.pdf)

**Reading the example.** The dotted line marks the day the forecast was issued. LightGBM had seen only the navy history. The orange forecast anticipated an early rise, then leveled off near **0.18 incidents per 100 devices**. The batch continued to accumulate incidents and reached **0.31**. Click either figure in this guide for its vector PDF.

| Batches in the extract | Historical forecasts issued | Current forecast delivery |
|---:|---:|---:|
| **2,274** batches | **8,858** batch–origin pairs | **8,615** outstanding days across **164** open batches |

<a id="walkthrough"></a>

## 🧭 From clone to first forecast

### 1 · Get the code and data

Use Bash on **Linux x86-64 with Python 3.13.18** for the verified CPU setup. Windows users can follow the same steps inside an x86-64 WSL2 Linux distribution. The checkout includes the batch data and historical prediction files.

```bash
git clone https://github.com/Barnett888/CIKM2026.git
cd CIKM2026
```

### 2 · Install the project environment

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/python -m pip install -r requirements-linux-cpu.lock
./run-local -m pip check
```

Look for `No broken requirements found`. The launcher selects this checkout’s environment for each command.

### 3 · Forecast with LightGBM

```bash
./run-local experiments/fixed_origin.py --models LightGBM --output .cache/first-run
./run-local experiments/verify_fixed_origin.py --output .cache/first-run
```

The first command fits LightGBM, its two ablations and the persistence baselines. The second checks the forecast keys, observed targets and path constraints. With the supplied extract, look for **484,409** historical forecast rows and **8,615** outstanding rows.

### 4 · Inspect a day-120 prediction

```bash
./run-local - <<'PYTHON'
import pandas as pd

latest = pd.read_parquet(".cache/first-run/latest.parquet")
columns = ["YEAR", "MONTH", "BU", "SEGMENT2", "GEO", "origin", "day", "LightGBM"]
print(latest.loc[latest["day"] == 120, columns].head().to_string(index=False))
PYTHON
```

Each row identifies an open batch, its last observed day (`origin`), and its predicted day-120 rate. Multiply the stored rate by 100 to compare it with the example figure.

### 5 · Run the full benchmark and redraw the figures

```bash
./run-local experiments/fixed_origin.py
./run-local experiments/verify_fixed_origin.py
./run-local experiments/readme_figures.py
```

The full run adds XGBoost, CatBoost, DeepAR, TFT and TiDE. It writes the forecasts and scores to `forecasts/fixed_origin/`. The final command uses those outputs to regenerate both README figures in `docs/figures/`.

<a id="results"></a>

## 📊 How accuracy changes with the forecast origin

[![Heatmap of mean absolute error for six models and two persistence baselines at days 21, 51, 82 and 110. Lower values indicate smaller forecast errors.](docs/figures/model-errors.png)](docs/figures/model-errors.pdf)

Each cell averages absolute error over the observed future batch-days available at that origin. **Lower is better**. At day 51, XGBoost scored **0.645** incidents per 100 devices and persistence scored **0.689**. By day 110, persistence scored **0.156** and XGBoost **0.271**. For this extract, the value of fitting a model depends in part on how much of the monitoring cycle remains. The day-120 endpoint errors are reported separately in `endpoint_metrics.csv`.

## 🧪 Experiment guide

| To reproduce | Run from the checkout |
|---|---|
| All six models, tree ablations and persistence baselines | `./run-local experiments/fixed_origin.py` |
| Check the full forecast and its manifest | `./run-local experiments/verify_fixed_origin.py` |
| Test whether future outcomes or input order affect predictions | `./run-local experiments/check_origin_inputs.py` |
| Compare tree hyperparameters on a held-out cohort year | `./run-local experiments/tune_trees.py` |
| Measure the value of recent incident timing at days 7, 14 and 30 | `./run-local experiments/batch_timing.py` |
| Rebuild the thesis tables and PDF figures | `./run-local reproduce_archive.py` |

The **tree tuning** command compares LightGBM, XGBoost and CatBoost with the same training cutoff, recursive forecasting code and observed validation targets. It ranks depth and iteration settings by mean absolute error across scored days and writes all candidates to `forecasts/tuning.csv`. Use `--year`, `--models`, `--depths` and `--iterations` to choose the comparison. The main benchmark retains its prespecified settings. Evaluate any choice made from this table on a later cohort.

The **timing experiment** uses its own chronological split of completed cohorts. It prints curve and endpoint errors in incidents per 10,000 devices, with paired delivery-month intervals.

<a id="outputs"></a>

## 📦 Reading a forecast

```mermaid
flowchart LR
    A["Daily batch history"] --> B["Observed prefix"]
    B --> C["Forecast to day 120"]
    C --> D["Historical origins<br/>Score observed outcomes"]
    C --> E["Latest origin<br/>Deliver outstanding days"]
    classDef observed fill:#e5f3ef,stroke:#28715f,color:#163e34
    classDef predicted fill:#e9eff9,stroke:#446899,color:#1f3658
    class A,B observed
    class C,D,E predicted
```

Each batch is identified by delivery year, delivery month, product group (`BU`), channel (`SEGMENT2`) and region (`GEO`). In the output, `origin` is the last observed monitoring day and `day` is the target day. Rates are incidents per device. A missing `actual` denotes an unobserved target and is excluded from accuracy scores.

| File in `forecasts/fixed_origin/` | What to look for |
|---|---|
| `latest.csv.gz` or `latest.parquet` | The forecast for every outstanding day of every open batch, fitted on the full observed extract. |
| `paths.parquet` | Historical paths for each batch and origin, with model predictions and observed outcomes where available. |
| `metrics.csv` | MAE, MSE, weighted absolute percentage error, coverage and number of paths violating a business rule. |
| `endpoint_metrics.csv` | Day-120 MAE and signed bias (forecast minus observed) for completed batches. |
| `manifest.json` | Training cutoffs, model list, seed, package versions and input/output checksums. |

To check exact reproducibility after the full benchmark finishes, run it again in another directory:

```bash
./run-local experiments/fixed_origin.py --output .cache/replay
./run-local experiments/verify_fixed_origin.py --compare .cache/replay
```

<a id="chapter"></a>

## 📖 Reproduce Chapter 6

`./run-local reproduce_archive.py` joins the archived forecasts and ablations to observations by the five batch identifiers and monitoring day. It writes **Tables 6.1–6.2** as CSVs and **Figures 6.1–6.4** as vector PDFs in `forecasts/archive_reproduction/`. Figure 6.2 uses the 15 split counts recovered from the original feature-importance chart.

Interpret the historical submission results separately from the fixed-origin benchmark. The original tree tests used realized incident counts and rate changes. The historical neural export assigned flattened predictions sequentially, so the archived files alone cannot establish the original neural batch assignments. The maintained benchmark trains from observed prefixes and aligns neural forecasts by batch and target day.

## 🔬 How the forecasts are made

- **Backtest.** Issue a forecast at each available age in 21, 51, 82, and 110 and extend it through day 120. A short batch enters every origin it has actually reached. Scores use observed future days only. Multiple origins can forecast the same eventual observation.
- **Training cutoff.** The extract supplies cohort month and monitoring age but no event-report timestamps. We assume availability at cohort month-end plus age in days. For each cohort year after 2021, training stops at the preceding December 31. For the first year, only the 902 rows from the first cohort month through age 21 are available for the initial fit. The first-year results include this sparse-history regime. The latest-forecast fit treats the supplied extract as one observed snapshot.
- **Tree inputs.** Training predictors use previous rates and previous cumulative count. Past the origin, predicted rates update the lag buffer, count estimate, and change. Positive mean prefix residuals supply the bias adjustment. Multiplicative lag perturbations use an explicit seed. Predicted rates have a first-step floor of 1.001 times the origin rate and a subsequent floor of 0.998 times the preceding prediction. The no-noise variant still feeds back its own predictions. The no-lag variant omits the three rate lag columns and keeps the previous count and rate change.
- **Model settings.** All trees use 128 boosting iterations, depth five, and learning rate 0.05. These fixed settings avoid importing the submission's full-extract tuning. For the new neural training we use NeuralForecast implementations, 14-day contexts, seven-day prediction blocks, and 100 optimizer steps per annual or final fit. Each neural model receives batch descriptors and log volume. Blocks are recursively extended using each model's own predictions and aligned with the model-returned scenario and target age. The neural forecasts retain their unconstrained outputs. The optimizer budget is fixed across models and was not selected by validation.
- **Evaluation.** Accuracy uses the same observed batch-days across models. The endpoint report separately measures the final value relevant to quality monitoring. Path compliance is evaluated through day 120, including unobserved days; a path fails if it is negative or breaches either floor. Constrained persistence raises the origin rate by 0.1% once and then holds it constant.
