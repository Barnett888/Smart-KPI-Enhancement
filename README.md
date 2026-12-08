# Smart KPI Enhancement: Time Series Forecasting of Failure Rates for Manufacturing Quality Assurance

![Laptops on a factory inspection line beside observed and forecast incident-rate curves](docs/cover.png)

<p align="center">
  <a href="#environment-setup">🧭 Getting started</a> &nbsp; · &nbsp;
  <a href="#forecast-results">📊 Forecast results</a> &nbsp; · &nbsp;
  <a href="#reproduce-the-experiments">🧪 Reproduce the experiments</a> &nbsp; · &nbsp;
  <a href="docs/reference/year_end">📦 Forecast files</a>
</p>

## The forecasting problem

On December 31, forecast the final cumulative incident rate once for every product batch still under observation. The reporting date fixes each batch’s available history. For September through December deliveries the last monitoring day is 92, 61, 31 or 0. Every method is scored against the manufacturer’s recorded day-120 IFIR, with equal weight per batch.

| Stage | Model training cutoff | Reporting date | Open batches |
|---|---|---|---:|
| Hyperparameter selection | December 31, 2021 | December 31, 2022 | 170 |
| Held-out evaluation | December 31, 2023 | December 31, 2024 | 172 |

At the December 31 reporting date we evaluated three tuned trees, three tuned neural models, pooled increments and eleven foundation-model settings. Each stochastic setting used seeds 17, 42 and 73. At day 120, CatBoost achieved the lowest held-out MAE (0.006221 incidents per device), followed by pooled increments (0.007824) and zero-shot Chronos-3 Small (0.007898). CatBoost’s mean signed RPE was +229.9%. One September delivery contained a single device with one eventual incident. Excluding that batch in a sensitivity check gave MAE 0.005961 for CatBoost and 0.002027 for pooled increments. The published scores include all 172 batches.

[Reproduce the year-end evaluation](docs/year-end.md) · [All four metrics](docs/reference/year_end/metrics.csv) · [Model ranking](docs/figures/year_end_accuracy.pdf) · [Per-batch predictions and recorded outcomes](docs/reference/year_end/endpoints.parquet) · [Validation trials](docs/reference/year_end/tuning.csv) · [Observed and forecast endpoints](docs/figures/year_end_predictions.pdf)

RQ1 evaluates the daily IFIR through day 120 after monitoring days 30, 60 and 90 for every one of the 172 batches. The four issue setups share the December 2023 training cutoff and the settings selected on December 2022 validation. [Compare all issue setups over the forecast horizon](docs/reference/year_end/horizon_metrics.csv) · [Fixed-age forecasts by batch and seed](docs/reference/year_end/fixed_age_endpoints.parquet)

## Recorded and forecast batch trajectories

[![Recorded and forecast incident rates for three 2024 product batches at monitoring days 30, 60 and 90](docs/figures/year_end_rq1.png)](docs/figures/year_end_rq1.pdf)

Each column follows one product batch. Read down the column to see how the forecast changes as more incidents become known. The dark line traces the recorded IFIR through day 120. The colored lines show forecasts made with the history available on the indicated issue day.

## Accuracy over the forecast horizon

| Forecast issued | Model with signed RPE closest to zero | Signed RPE | Model with lowest MAE | MAE (incidents/device) |
|---|---|---:|---|---:|
| December 31 | Chronos-2, 50% | +23.99% | Chronos-2, 50% | 0.004306 |
| Day 30 | Pooled increments | +9.59% | Pooled increments | 0.001962 |
| Day 60 | Pooled increments | -4.06% | Pooled increments | 0.002034 |
| Day 90 | Chronos-2, 10% | +0.14% | Pooled increments | 0.003134 |

Signed relative percentage error (RPE) measures directional bias, so overprediction and underprediction can cancel across batches. MAE measures the size of the error regardless of direction. Each square in Figure 6.4 gives the score across the 172 held-out batches. MAE and MSE are multiplied by 1,000 as in Table 6.3. Darker blue indicates a better rank within a column. [Full metric table](docs/reference/year_end/horizon_metrics.csv)

[![Seed-averaged values of five metrics for the December 31, day-30, day-60 and day-90 forecasts](docs/figures/issue_age_ranks.png)](docs/figures/issue_age_ranks.pdf)

The [pooling ablation](docs/year-end.md#rq3-pooling-ablation) tests how the historical age profile, batch adjustment and shrinkage contribute to forecast accuracy across three delivery years.

Across the 2023 and 2024 replications, full fine-tuning improved MAE, MSE, R² and relative bias for Chronos-2 and TimesFM at days 30 and 60. At day 90, both models had lower MAE zero-shot in both years. Pooled increments were nondominated in all eight year-by-setup comparisons. Here a method dominates a competitor when it matches or improves all four scores and improves at least one. [Two-year results and paired intervals](docs/reference/year_replication/)

## Environment setup

Use Bash on x86-64 Linux or WSL2. The reported runs used Python 3.13.18, CPU PyTorch for trees, neural models and pooled increments, and a CUDA 13.2 build of PyTorch on an NVIDIA GPU with 8 GB of memory for foundation models. Run the commands below from the repository root. The checkout includes the original Lenovo records in `data/PCSD_BU_RAW_DATA.csv`.

### 1. Install the CPU environment

```bash
git clone https://github.com/Barnett888/Smart-KPI-Enhancement.git
cd Smart-KPI-Enhancement
python3.13 -m venv .venv
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.venv/bin/python -m pip install -r requirements-linux-cpu.lock
./run-local -m pip check
```

To reproduce Figure 6.4 directly from the published scores, run `./run-local experiments/plot_issue_age_ranks.py`. This writes both the vector PDF and the README preview. Continue below to regenerate predictions from the original observations.

### 2. Install the GPU environments

Use an NVIDIA driver compatible with CUDA 13.2. Chronos-2 and Chronos-3 use different releases of the same Python package. Create three environments under the ignored project cache. The checks below verify that each interpreter can use the GPU.

```bash
mkdir -p .cache/envs
for family in chronos2 timesfm chronos3; do
  envdir=".cache/envs/$family"
  python3.13 -m venv "$envdir"
  "$envdir/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu132 torch==2.15.0
  "$envdir/bin/python" -m pip install numpy==2.5.4 pandas==3.1.1 pyarrow==26.0.1
done
.cache/envs/chronos2/bin/python -m pip install 'chronos-forecasting==2.3.2' 'transformers==5.22.2'
.cache/envs/timesfm/bin/python -m pip install 'timesfm[torch]==3.0.2'
.cache/envs/chronos3/bin/python -m pip install 'chronos-forecasting[text]==3.0.0' 'transformers==5.22.2'

for family in chronos2 timesfm chronos3; do
  py=".cache/envs/$family/bin/python"
  "$py" -m pip check
  "$py" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
done
```

### 3. Download the published model revisions

The experiment runners load weights from the local Hugging Face cache. Run the downloads once with internet access under the same user account. Chronos-3 uses the Small checkpoint and a fixed IFIR description encoded by Qwen. The text comparison runs locally without a translation service.

```bash
hf=.cache/envs/chronos3/bin/hf
"$hf" download amazon/chronos-2 --revision 29ec3766d36d6f73f0696f85560a422f50e8498c --include config.json model.safetensors
"$hf" download google/timesfm-2.5-200m-pytorch --revision 1d952420fba87f3c6dee4f240de0f1a0fbc790e3 --include config.json model.safetensors
"$hf" download amazon/chronos-3-small --revision 807c03969daac1d7048aa2af2b7dadcee11d4747 --include config.json model.safetensors
"$hf" download Qwen/Qwen3-Embedding-0.6B --revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 --include '*.json' '*.txt' model.safetensors --exclude '*/*'
```

## Reproduce the experiments

**1. Select tree and neural hyperparameters and refit for the year-end test.** Each Optuna study evaluates 15 configurations on the 2022 validation batches using seeds 17, 42 and 73. The scripts refit the selected configurations through December 2023 and save the 2024 endpoint predictions in `.cache/year-end/`.

```bash
./run-local experiments/tune_trees.py --optuna --year-end --year 2022 --test-year 2024 --output .cache/year-end/tree.csv
./run-local experiments/tune_neural.py --year-end --year 2022 --test-year 2024 --output-dir .cache/year-end
```

**2. Evaluate foundation models at year-end and assemble the results.** Chronos-2 and TimesFM evaluate zero-shot inference and fine-tuning on 10%, 50% and 100% of eligible training batches. Chronos-3 evaluates zero-shot inference, a matched series-only control and the same control with the IFIR description. The report fits pooled increments and verifies batch identity, forecast coverage, recorded outcomes and selected-model scores.

```bash
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family"
done
./run-local experiments/year_end_report.py
```

**3. Repeat evaluation at fixed monitoring ages and draw Figure 6.4.** The same 172 test batches receive a day-120 forecast at each of days 30, 60 and 90. The endpoint summarizer joins those results to the December 31 evaluation. For Table 6.3 and Figure 6.4, replay all daily forecasts, check their endpoints against the archived results and score each batch over its remaining days.

```bash
./run-local experiments/fixed_age_comparison.py forecast
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --fixed-ages
done
./run-local experiments/fixed_age_comparison.py summarize
./run-local experiments/fixed_age_comparison.py horizon-paths
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --horizon-paths
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --horizon-paths --fixed-ages
done
./run-local experiments/score_horizons.py
./run-local experiments/plot_issue_age_ranks.py
```

**4. Reproduce Figure 6.3 and the pooling ablations.** Figure 6.3 uses daily paths at seed 42 and verifies their endpoints against the saved results. The ablation removes one component at a time and computes paired uncertainty intervals for three reporting years.

```bash
./run-local experiments/fixed_age_comparison.py figure-paths
for family in chronos2 timesfm chronos3; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --figure-paths
done
./run-local experiments/plot_year_end_paths.py
./run-local experiments/pooling_ablation.py
```

**5. Repeat the focused RQ3 comparison across reporting years.** For 2023, run zero-shot inference and full adaptation with both foundation models. Reuse the published 2024 forecasts for the same settings. Fit CatBoost with its fixed reference configuration separately in each year. The summarizer checks the issue age, observed prefix endpoint, day-120 outcome, test batches and seeds before computing the four scores and paired uncertainty intervals.

```bash
for family in chronos2 timesfm; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023 --fixed-ages
done
./run-local experiments/replicate_years.py trees
./run-local experiments/replicate_years.py summarize
```

[Two-year forecasts](docs/reference/year_replication/endpoints.parquet) · [Scores and nondominated methods](docs/reference/year_replication/scores.csv) · [Paired metric differences and 95% intervals](docs/reference/year_replication/paired_differences.csv)

The [year-end results directory](docs/reference/year_end/) contains trial records, endpoint predictions and per-seed and seed-averaged scores. The [ablation results](docs/reference/pooling_ablation/) contain batch-level predictions and paired comparisons. The [evaluation protocol](docs/year-end.md) explains how the scripts construct the splits and score the forecasts.


To reproduce the full-horizon component and year comparisons in thesis Section 6.4.3, first generate the 2024 daily paths as above, then run the following. The scorer verifies the day-120 predictions against the archived endpoint comparisons and uses the daily observations for scoring and paired batch intervals.

```bash
./run-local experiments/replicate_years.py horizon-trees
for family in chronos2 timesfm; do
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023 --horizon-paths
  ".cache/envs/$family/bin/python" experiments/year_end_foundations.py "$family" --replicate-2023 --horizon-paths --fixed-ages
done
./run-local experiments/horizon_replication.py
```
