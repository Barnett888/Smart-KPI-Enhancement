# Smart KPI · Forecasting field incidents

How much will a product cohort’s **Initial Field Incident Rate (IFIR)** change by monitoring day 120? Smart KPI takes the daily history available for a batch, forecasts the rest of its monitoring cycle, and evaluates those forecasts when observations become available.

| Batches in the supplied extract | Historical forecast origins | Outstanding days forecast |
|---:|---:|---:|
| **2,274** | **8,858** | **8,615** across 164 open batches |

[Quick start](#quick-start) · [Experiments](#experiments) · [Forecast files](#reading-a-forecast) · [Chapter 6](#reproduce-chapter-6)

## Quick start

The tested installation uses **Linux x86-64, Python 3.13.18 and CPU wheels**. On Windows, use an x86-64 Linux distribution in WSL2 for this setup. The repository includes the data and archived predictions. From a terminal with Python 3.13 and Bash available, run:

```bash
git clone https://github.com/Barnett888/CIKM2026.git
cd CIKM2026
python3.13 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/python -m pip install -r requirements-linux-cpu.lock
./run-local -m pip check
```

**Run a first forecast.** This fits LightGBM, its two ablations and the persistence baselines for all batches. The verifier checks coverage, alignment with observed rates and the tree path constraints.

```bash
./run-local experiments/fixed_origin.py --models LightGBM --output .cache/first-run
./run-local experiments/verify_fixed_origin.py --output .cache/first-run
```

## Experiments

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

## Reading a forecast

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

## Reproduce Chapter 6

`./run-local reproduce_archive.py` joins the archived forecasts and ablations to observations by the five batch identifiers and monitoring day. It writes **Tables 6.1–6.2** as CSVs and **Figures 6.1–6.4** as vector PDFs in `forecasts/archive_reproduction/`. Figure 6.2 uses the 15 split counts recovered from the original feature-importance chart.

Interpret the historical submission results separately from the fixed-origin benchmark. The original tree tests used realized incident counts and rate changes. The historical neural export assigned flattened predictions sequentially, so the archived files alone cannot establish the original neural batch assignments. The maintained benchmark trains from observed prefixes and aligns neural forecasts by batch and target day.

## How the forecasts are made

- **Backtest.** Issue a forecast at each available age in 21, 51, 82, and 110 and extend it through day 120. A short batch enters every origin it has actually reached. Scores use observed future days only. Multiple origins can forecast the same eventual observation.
- **Training cutoff.** The extract supplies cohort month and monitoring age but no event-report timestamps. We assume availability at cohort month-end plus age in days. For each cohort year after 2021, training stops at the preceding December 31. For the first year, only the 902 rows from the first cohort month through age 21 are available for the initial fit. The first-year results include this sparse-history regime. The latest-forecast fit treats the supplied extract as one observed snapshot.
- **Tree inputs.** Training predictors use previous rates and previous cumulative count. Past the origin, predicted rates update the lag buffer, count estimate, and change. Positive mean prefix residuals supply the bias adjustment. Multiplicative lag perturbations use an explicit seed. Predicted rates have a first-step floor of 1.001 times the origin rate and a subsequent floor of 0.998 times the preceding prediction. The no-noise variant still feeds back its own predictions. The no-lag variant omits the three rate lag columns and keeps the previous count and rate change.
- **Model settings.** All trees use 128 boosting iterations, depth five, and learning rate 0.05. These fixed settings avoid importing the submission's full-extract tuning. For the new neural training we use NeuralForecast implementations, 14-day contexts, seven-day prediction blocks, and 100 optimizer steps per annual or final fit. Each neural model receives batch descriptors and log volume. Blocks are recursively extended using each model's own predictions and aligned with the model-returned scenario and target age. The neural forecasts retain their unconstrained outputs. The optimizer budget is fixed across models and was not selected by validation.
- **Evaluation.** Accuracy uses the same observed batch-days across models. The endpoint report separately measures the final value relevant to quality monitoring. Path compliance is evaluated through day 120, including unobserved days; a path fails if it is negative or breaches either floor. Constrained persistence raises the origin rate by 0.1% once and then holds it constant.
