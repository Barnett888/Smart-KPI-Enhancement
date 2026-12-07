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

For a batch of fixed volume, IFIR is cumulative incidents divided by delivered devices. Zero is valid, and a day with no new incidents can leave the rate flat. All 2,274 supplied batches have constant volume and non-decreasing observed IFIR. Every delivered forecast must therefore start at or above the observed rate and stay level or rise through day 120. At the four benchmark origins, 3,389 of 8,378 positive-rate cases with a recorded next day stayed flat (40.5%). The model can forecast zero additional incidents from the very first day.

[Browse all 2,274 batches, forecast plots and per-batch scores](docs/batch-results/README.md).

## Thesis results and coverage

The [chapter tables](docs/reference/overall_metrics.csv) score forecasts in incidents per device with equal weight per batch. The [coverage audit](docs/reference/coverage_by_run.csv) gives issued batches, forecast rows, observed outcomes and errors for each model, seed and issue day. The [Chronos-3 text comparison](docs/reference/chronos3_text.csv) evaluates a fixed IFIR description against a matched series-only control. [Reproduce the full-panel seed checks](docs/experiments.md#chronos-3-text-and-seed-replay).

## Eight batch forecasts

[![LightGBM, XGBoost and CatBoost paths for eight batches across four products and regions. The left panels compare day-51 forecasts to subsequent observations. The right panels forecast the outstanding days for open batches.](docs/figures/forecast-example.png)](docs/figures/forecast-example.pdf)

Each row pairs two delivery months for the same product, channel and region. In the left column, the green curve shows what happened after the forecast was issued. In the right column, the shaded period is still unobserved. The three tree curves use seed 42 and the common benchmark settings (depth 5, 128 iterations). Every panel has its own vertical scale. The October 2021 Chromebook LightGBM forecast levels off at 0.198 incidents per 100 devices, while the batch eventually reaches 0.305. A valid cumulative curve can still underestimate later failures.

| Batches in the extract | Historical forecasts issued | Current forecast delivery |
|---:|---:|---:|
| **2,274** batches | **8,858** batch–origin pairs | **8,615** outstanding days across **164** open batches |

## When a level forecast flattens

**Pooled increments** forecasts how many additional incidents to expect each day. It first estimates a daily incident rate per device from earlier batches at the same monitoring age. Then it adjusts that rate for the batch currently being monitored. A large, well-observed batch has more influence on its own estimate. A small or sparsely observed batch borrows more from the historical pattern.

For the October 2021 Asia Pacific Chromebook batch, 8 incidents accumulated after day zero through day 51. The historical profile implied 17.2 for its 8,520 devices. Pooling gave the batch a multiplier of 0.52 times the historical rate. Adding the expected remaining incidents to the observed level gave a day-120 forecast of **0.235 incidents per 100 devices**, compared with **0.305 observed**. On the day-51 backtest, its mean path error was **0.553 incidents per 100 devices**. On day 110, persistence had a slightly smaller error (0.156 versus 0.159). The pooled model also predicted some additional incidents for all 23 completed day-51 cases whose observed rate subsequently stayed flat.

[![Fifteen completed batches grouped by product and by the 10th, 50th and 90th percentile of absolute endpoint error for the pooled increment model.](docs/figures/increment-gallery.png)](docs/figures/increment-gallery.pdf)

Each panel shows observations, pooled increments, LightGBM, XGBoost and CatBoost on identical dates. The columns show small, typical and large pooled endpoint errors within each product group. Δ is the pooled model's signed endpoint error per 100 devices. These outcome-selected cases illustrate behavior. The [full evaluation](docs/reference/increment_metrics.csv) uses all eligible batches. [Reproduce the increment study](docs/experiments.md#increment-study) · [Error by batch volume](docs/figures/increment-volume.pdf)

## Tree hyperparameter tuning

We evaluated four depth/iteration combinations per tree on 2022 cohorts, then refit the selected settings for a separate 2024 evaluation. LightGBM and CatBoost selected depth 5 and 128 iterations. XGBoost selected depth 3 and 128 iterations. On the 2024 cohorts, its MAE was **0.5669** versus **0.5672** at the benchmark depth of 5, in incidents per 100 devices. [Tuning procedure and command](docs/experiments.md#tree-hyperparameter-tuning) · [All validation candidates](docs/reference/trees.csv) · [Later-cohort scores by seed](docs/reference/trees_test.csv)

### Chronos-2 with and without fine-tuning

We compared zero-shot forecasts with full-parameter fine-tuning on 10%, 50% and 100% of eligible historical batches. Pooled increments had the lowest daily MAE on issue days 21, 51 and 82. With ten days left, Chronos-2 trained on 10% had the lowest daily MAE (0.091 incidents per 100 devices). These are retrospective comparisons across three fine-tuning seeds. [Reproduce the experiment](docs/experiments.md#zero-shot-and-few-shot-chronos-2-across-four-issue-days) · [Chronos-2 and seven comparators by issue day](docs/figures/chronos-comparison.pdf) · [Three example batches](docs/figures/chronos-batches.pdf)

## Reproduce the models

| 🧭 Train and verify all six models | 🔬 Reproduce an experiment |
|---|---|
| Set up the CPU environment, train all six models and compare their day-120 predictions for the same open batch. | Run the six-model benchmark, test for future-data leakage, compare tree settings or verify forecast coverage. |
| [Follow the five-step walkthrough →](docs/getting-started.md) | [Open the experiment guide →](docs/experiments.md) |

After installing the dependencies, this command trains and verifies **LightGBM, XGBoost, CatBoost, DeepAR, TFT and TiDE** at each of three seeds (17, 42 and 73):

```bash
./run-local experiments/multi_seed.py
```

For a single model, follow the [individual training commands](docs/getting-started.md#individual-model-runs).

<a id="benchmark"></a>

## Benchmark results

[![Heatmap of mean absolute error for six models and the persistence baseline at days 21, 51, 82 and 110. Lower values indicate smaller forecast errors.](docs/figures/model-errors.png)](docs/figures/model-errors.pdf)

Each cell shows mean absolute error in incidents per 100 devices, averaged equally across seeds 17, 42 and 73, with the sample standard deviation across those three fits. Lower is better. At day 51, XGBoost scored **0.6371 ± 0.0002**, persistence **0.6889 ± 0.0000**, and constrained DeepAR **5.7217 ± 1.0533**. The heatmap uses the delivered model paths. The per-seed tables also include raw neural predictions and their path violation counts. Seed variation measures sensitivity to training and forecast randomness on the same batches.

[Per-seed scores](docs/reference/metrics_by_seed.csv) · [Mean and SD by origin](docs/reference/metrics_summary.csv) · [Day-120 endpoint results](docs/reference/endpoint_metrics_summary.csv)
