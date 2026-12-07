# Forecasting Lenovo’s day-120 field incident rate

![Laptops on a factory inspection line beside observed and forecast incident-rate curves](docs/cover.png)

<p align="center">
  <a href="docs/getting-started.md">🧭 Getting started</a> &nbsp; · &nbsp;
  <a href="#benchmark-results">📊 Benchmark</a> &nbsp; · &nbsp;
  <a href="docs/year-end.md">🧪 Reproduce the experiments</a> &nbsp; · &nbsp;
  <a href="docs/reference/year_end">📦 Forecast files</a>
</p>

## The forecasting problem

On December 31, forecast the final cumulative incident rate once for every product batch still under observation. The reporting date fixes each batch’s available history. For September through December deliveries the last monitoring day is 92, 61, 31 or 0. Every method is scored against the manufacturer’s recorded day-120 IFIR, with equal weight per batch.

| Stage | Model training cutoff | Reporting date | Open batches |
|---|---|---|---:|
| Hyperparameter selection | December 31, 2021 | December 31, 2022 | 170 |
| Held-out evaluation | December 31, 2023 | December 31, 2024 | 172 |

At the December 31 reporting date we evaluated three tuned trees, three tuned neural models, pooled increments and eleven foundation-model settings. Each stochastic setting used seeds 17, 42 and 73. CatBoost achieved the lowest held-out MAE (0.006221 incidents per device), followed by pooled increments (0.007824) and zero-shot Chronos-3 Small (0.007898). CatBoost’s mean signed RPE was +229.9%. One September delivery contained a single device with one eventual incident. Excluding that batch in a sensitivity check gave MAE 0.005961 for CatBoost and 0.002027 for pooled increments. The published scores include all 172 batches.

[Reproduce the year-end evaluation](docs/year-end.md) · [All four metrics](docs/reference/year_end/metrics.csv) · [Model ranking](docs/figures/year_end_accuracy.pdf) · [Per-batch predictions and recorded outcomes](docs/reference/year_end/endpoints.parquet) · [Validation trials](docs/reference/year_end/tuning.csv) · [Observed and forecast endpoints](docs/figures/year_end_predictions.pdf)

RQ1 also forecasts the same day-120 outcomes after monitoring days 30, 60 and 90 for every one of the 172 batches. The four issue setups share the December 2023 training cutoff and the settings selected on December 2022 validation. [Compare all issue setups](docs/reference/year_end/issue_age_metrics.csv) · [Fixed-age forecasts by batch and seed](docs/reference/year_end/fixed_age_endpoints.parquet)

## Recorded and forecast batch trajectories

[![Recorded and forecast incident rates for three 2024 product batches at monitoring days 30, 60 and 90](docs/figures/year_end_rq1.png)](docs/figures/year_end_rq1.pdf)

Each column follows one product batch. Read down the column to see how the forecast changes as more incidents become known. The dark line traces the recorded IFIR through day 120. The colored lines show forecasts made with the history available on the indicated issue day.

## Benchmark results

| Forecast issued | Model with signed RPE closest to zero | Signed RPE | Model with lowest MAE | MAE (incidents/device) |
|---|---|---:|---|---:|
| December 31 | Chronos-2, 50% | -10.99% | CatBoost | 0.006221 |
| Day 30 | Chronos-2, 100% | +0.11% | CatBoost | 0.006411 |
| Day 60 | Chronos-2, 100% | +0.17% | CatBoost | 0.006228 |
| Day 90 | TimesFM 2.5, 50% | +0.43% | Pooled increments | 0.006112 |

Signed relative percentage error (RPE) measures directional bias, so overprediction and underprediction can cancel across batches. MAE measures the size of the error regardless of direction. The heatmaps rank all settings on RPE, MAE, MSE and R² for the same 172 held-out batches. [Full metric table](docs/reference/year_end/issue_age_metrics.csv)

[![Model ranks on four metrics for the December 31, day-30, day-60 and day-90 forecasts](docs/figures/issue_age_ranks.png)](docs/figures/issue_age_ranks.pdf)

The [pooling ablation](docs/year-end.md#rq3-pooling-ablation) tests how the historical age profile, batch adjustment and shrinkage contribute to forecast accuracy across three delivery years.

## Earlier experiments

The [historical figure gallery](docs/figures/gallery/README.md) collects the original increment comparisons, model-error heatmap, Chronos panels and earlier chapter layouts. The [batch atlas](docs/batch-results/README.md) covers all 2,274 batches in the earlier four-origin experiment.
