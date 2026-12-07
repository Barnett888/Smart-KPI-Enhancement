# Forecasting Lenovo’s cumulative field incident rate

Lenovo monitors each delivery batch for 120 days. On day 51, a quality manager knows the incidents recorded so far and has 69 days left to forecast. We compare predicted cumulative incidents per delivered device (IFIR) with the rate Lenovo subsequently recorded for that same batch and monitoring day.

[Chapter metrics](docs/reference/overall_metrics.csv) · [All 2,274 batch plots and scores](docs/batch-results/README.md) · [Coverage by seed and issue day](docs/reference/coverage_by_run.csv) · [Reproduction guide](docs/experiments.md)

## Which forecasts follow the observed batch?

[![Two Chromebook batches, with recorded IFIR and forecasts grouped by model family.](docs/figures/increment-contrast.png)](docs/figures/increment-contrast.pdf)

**The black line with dots is the recorded IFIR.** Shading marks history available through day 51. The rest of the black line shows the observations withheld at issue. Each column follows one batch. Read down the column to compare every family with those same observations. Each vertical axis is labeled in incidents per 100 devices and scales to the forecasts in that panel. Fitted model curves use seed 42.

| Model family | Curves in the figures |
|---|---|
| Trees | XGBoost, CatBoost, LightGBM |
| Deep learning | Temporal Fusion Transformer (TFT), TiDE, DeepAR |
| Chronos-2 | Zero-shot and fine-tuned on 10%, 50% and 100% of eligible historical batches |
| TimesFM 2.5 | The same four training settings |
| Chronos-3 Small | Standard zero-shot, series-only matched control, and a fixed IFIR description |
| Reference methods | Pooled increments, age profile, prefix pace and persistence |

For the October 2021 Asia Pacific Chromebook batch, the **observed final rate was 0.305 per 100 devices**. Among the forecasts issued on day 51, XGBoost gave 0.229, TFT 0.502, zero-shot TimesFM 2.5 0.096, Chronos-3 Small with text 0.204, and pooled increments 0.235. The differences include both underprediction and overprediction on the same batch.

## Forecasts with and without a recorded endpoint

[![Eight observed batch histories and all model forecasts of their final rate. The highlighted row gives recorded day-120 IFIR where available.](docs/figures/forecast-example.png)](docs/figures/forecast-example.pdf)

Each pair shares its product, channel and region. The first delivery has a day-120 outcome. The second delivery was still open at extraction. Its black history stops at the last record, and a dash marks the unavailable endpoint. All model rows show historical forecasts from the indicated issue day. The [five-product gallery](docs/figures/increment-gallery.pdf) shows day-51 paths for 15 completed batches selected by the pooled model’s endpoint error. The [volume comparison](docs/figures/increment-volume.pdf) uses every completed batch.

## Accuracy across batches

[![Daily and endpoint MAE for 21 forecast settings at four issue days, measured against recorded outcomes.](docs/figures/chronos-comparison.png)](docs/figures/chronos-comparison.pdf)

The heatmap reports MAE in incidents per device. At each issue day, the left half averages error over all observed forecast days through day 120. The right half evaluates only recorded day-120 outcomes. Darker cells mark lower errors within each column. Pooled increments has the lowest daily MAE at issue days 21, 51 and 82. With ten days remaining, Chronos-3 Small with the IFIR description has the lowest daily and endpoint MAEs (0.00070 and 0.00084).

The chapter’s [overall tables](docs/reference/overall_metrics.csv) give each batch equal weight and score days before 120 separately from day 120. Pooled increments has the lowest MAE in both periods (0.004505 and 0.012611). Chronos-3 Small with text comes close (0.004506 and 0.012957). Among the three deep learning models, TFT has the lowest MAE in both periods (0.01048 and 0.02287).

## Reproduce the comparisons

The historical evaluation has 2,274 batches, 8,858 eligible batch–issue-day pairs, 484,409 predicted daily values per setting and 468,368 recorded outcomes. The 2,110 completed batches each contribute four endpoint forecasts. Trees, neural models and adapted foundation models use three training seeds. The three Chronos-3 inference configurations reproduced identical paths at seeds 17, 42 and 73.

Start with the [six-model CPU walkthrough](docs/getting-started.md), then follow the [experiment guide](docs/experiments.md) for the increment models, separate tree and neural Optuna studies, foundation models, text experiment and coverage checks. After generating the forecast files, run:

```bash
./run-local experiments/batch_atlas.py
./run-local experiments/comparison_figures.py
./run-local experiments/overall_metrics.py
```
