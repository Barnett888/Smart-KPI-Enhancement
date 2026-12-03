# Smart KPI Enhancement: Time Series Forecasting of Failure Rates for Manufacturing Quality Assurance

![Illustration of a device inspection line transitioning into observed and forecast incident-rate curves.](docs/cover.png)

<p align="center">
  <a href="docs/getting-started.md">🧭 Reproduce all six models</a> &nbsp; · &nbsp;
  <a href="#benchmark">📊 Benchmark</a> &nbsp; · &nbsp;
  <a href="docs/experiments.md">🧪 Experiments</a> &nbsp; · &nbsp;
  <a href="docs/experiments.md#forecast-files">📦 Forecast files</a>
</p>

## The forecasting problem

A quality team monitors each batch of devices for 120 days after delivery. On day 51, the team knows how many incidents have appeared so far, but the batch still has 69 days left to run. **What incident rate should the team expect on day 120, and how might it get there?**

Smart KPI forecasts the **Initial Field Incident Rate (IFIR)** for each product, channel, region and delivery month. It takes the observed part of the daily rate history and predicts one value for every remaining day. Completed batches let us test forecasts against what happened. Open batches are where the team still needs a forecast.

## One batch, one forecast

[![Day-51 LightGBM forecast for an October 2021 commercial Chromebook batch in Asia Pacific. The forecast jumps above the observed rate at first, then ends below it.](docs/figures/forecast-example.png)](docs/figures/forecast-example.pdf)

**Reading the example.** The example uses seed 42. The dotted line marks the day the forecast was issued. LightGBM had seen only the navy history. The orange forecast anticipated an early rise, then leveled off near **0.18 incidents per 100 devices**. The batch continued to accumulate incidents and reached **0.31**. Click either figure in this guide for its vector PDF.

| Batches in the extract | Historical forecasts issued | Current forecast delivery |
|---:|---:|---:|
| **2,274** batches | **8,858** batch–origin pairs | **8,615** outstanding days across **164** open batches |

## Reproduce the models

| 🧭 Train and verify all six models | 🔬 Reproduce an experiment |
|---|---|
| Set up the CPU environment, train all six models and compare their day-120 predictions for the same open batch. | Run the six-model benchmark, test for future-data leakage, compare tree settings or reconstruct archived predictions. |
| [Follow the five-step walkthrough →](docs/getting-started.md) | [Open the experiment guide →](docs/experiments.md) |

After installing the dependencies, this command trains and verifies **LightGBM, XGBoost, CatBoost, DeepAR, TFT and TiDE** at each of three seeds (17, 42 and 73):

```bash
./run-local experiments/multi_seed.py
```

For a single model, follow the [individual training commands](docs/getting-started.md#individual-model-runs).

<a id="benchmark"></a>

## Benchmark results

[![Heatmap of mean absolute error for six models and two persistence baselines at days 21, 51, 82 and 110. Lower values indicate smaller forecast errors.](docs/figures/model-errors.png)](docs/figures/model-errors.pdf)

Each cell shows mean absolute error in incidents per 100 devices, averaged equally across seeds 17, 42 and 73, with the sample standard deviation across those three fits. Lower is better. At day 51, XGBoost scored **0.6449 ± 0.0004**, persistence **0.6889 ± 0.0000**, and DeepAR **5.6298 ± 1.0918**. Seed variation measures sensitivity to training and forecast randomness on the same data. It does not measure uncertainty across new batches.

[Per-seed scores](docs/reference/metrics_by_seed.csv) · [Mean and SD by origin](docs/reference/metrics_summary.csv) · [Day-120 endpoint results](docs/reference/endpoint_metrics_summary.csv)
