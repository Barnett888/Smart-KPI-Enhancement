# Forecasting Lenovo’s day-120 field incident rate

![Device batches with a recorded incident-rate curve and its forecast](docs/smart-kpi.svg)

On December 31, forecast the final cumulative incident rate once for every product batch still under observation. The reporting date fixes each batch’s available history. For September through December deliveries the last monitoring day is 92, 61, 31 or 0. Every method is scored against the manufacturer’s recorded day-120 IFIR, with equal weight per batch.

| Stage | Model training cutoff | Reporting date | Open batches |
|---|---|---|---:|
| Hyperparameter selection | December 31, 2021 | December 31, 2022 | 170 |
| Held-out evaluation | December 31, 2023 | December 31, 2024 | 172 |

At the December 31 snapshot we evaluated three tuned trees, three tuned neural models, pooled increments and eleven foundation-model settings. Each stochastic setting used seeds 17, 42 and 73. CatBoost achieved the lowest held-out MAE (0.006221 incidents per device), followed by pooled increments (0.007824) and zero-shot Chronos-3 Small (0.007898). CatBoost’s mean signed RPE was +229.9%. One September delivery contained a single device with one eventual incident. Excluding that batch in a sensitivity check gave MAE 0.005961 for CatBoost and 0.002027 for pooled increments. The published scores include all 172 batches.

[Reproduce the year-end evaluation](docs/year-end.md) · [All four metrics](docs/reference/year_end/metrics.csv) · [Model ranking](docs/figures/year_end_accuracy.pdf) · [Per-batch predictions and recorded outcomes](docs/reference/year_end/endpoints.parquet) · [Validation trials](docs/reference/year_end/tuning.csv) · [Observed and forecast endpoints](docs/figures/year_end_predictions.pdf)

RQ1 also forecasts the same day-120 outcomes after monitoring days 30, 60 and 90 for every one of the 172 batches. The four issue setups share the December 2023 training cutoff and the settings selected on December 2022 validation. [Compare all issue setups](docs/reference/year_end/issue_age_metrics.csv) · [Fixed-age forecasts by batch and seed](docs/reference/year_end/fixed_age_endpoints.parquet)

The [CPU environment setup](docs/getting-started.md) and [earlier four-origin experiment record](docs/experiments.md) remain available.

[RQ3 pooling ablation](docs/year-end.md#rq3-pooling-ablation) removes the historical age profile, batch adjustment and shrinkage one at a time on three annual cohorts.

## Forecast figures

The [chapter’s selected batch trajectories](docs/figures/year_end_rq1.pdf) show the recorded cumulative incident rate alongside forecasts. The [metric heatmaps](docs/figures/issue_age_ranks.pdf) compare performance across issue setups.

[![Historical examples of recorded and forecast batch trajectories](docs/figures/gallery/forecast-example.png)](docs/figures/gallery/forecast-example.pdf)

The [historical figure gallery](docs/figures/gallery/README.md) collects the original increment comparisons, model-error heatmap, Chronos panels and earlier chapter layouts. The [batch atlas](docs/batch-results/README.md) covers all 2,274 batches in the earlier four-origin experiment.
