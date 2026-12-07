# Forecasting Lenovo’s day-120 field incident rate

On December 31, forecast the final cumulative incident rate once for every product batch still under observation. The reporting date fixes each batch’s available history. For September through December deliveries the last monitoring day is 92, 61, 31 or 0. Every method is scored against the manufacturer’s recorded day-120 IFIR, with equal weight per batch.

| Stage | Model training cutoff | Reporting date | Open batches |
|---|---|---|---:|
| Hyperparameter selection | December 31, 2021 | December 31, 2022 | 170 |
| Held-out evaluation | December 31, 2023 | December 31, 2024 | 172 |

We evaluated three tuned trees, three tuned neural models, pooled increments and eleven foundation-model settings. Each stochastic setting used seeds 17, 42 and 73. CatBoost achieved the lowest held-out MAE (0.006221 incidents per device), followed by pooled increments (0.007824) and zero-shot Chronos-3 Small (0.007898). CatBoost’s mean signed RPE was +229.9%. One September delivery contained a single device with one eventual incident. Excluding that batch in a sensitivity check gave MAE 0.005961 for CatBoost and 0.002027 for pooled increments. The published scores include all 172 batches.

[Reproduce the year-end evaluation](docs/year-end.md) · [All four metrics](docs/reference/year_end/metrics.csv) · [Model ranking](docs/figures/year_end_accuracy.pdf) · [Per-batch predictions and recorded outcomes](docs/reference/year_end/endpoints.parquet) · [Validation trials](docs/reference/year_end/tuning.csv) · [Observed and forecast endpoints](docs/figures/year_end_predictions.pdf)

The [CPU environment setup](docs/getting-started.md) and [earlier four-origin experiment record](docs/experiments.md) remain available.
