# Smart KPI Enhancement: Time Series Forecasting of Failure Rates for Manufacturing Quality Assurance

![Laptops on a factory inspection line beside observed and forecast incident-rate curves](docs/cover.png)

<p align="center">
  <a href="#quick-start">🧭 Quick start</a> &nbsp; · &nbsp;
  <a href="#forecast-results">📊 Forecast results</a> &nbsp; · &nbsp;
  <a href="docs/year-end.md">📖 Evaluation protocol</a> &nbsp; · &nbsp;
  <a href="docs/reproduce.md">🧪 Reproduce the experiments</a>
</p>

## The forecasting problem

How accurately can we forecast the cumulative incident rate (IFIR) of a manufacturing batch while it is still under observation? Each batch starts on its delivery month-end (day 0). Given its observed history, the model predicts one rate per remaining day through day 120.

We evaluate 17 model settings on the same 172 held-out batches from 2024. On the December 31 reporting date, September deliveries have 28 days left to forecast and December deliveries have 120. Three further comparisons give every batch the same amount of history.

| Forecast issued | Forecast days scored |
|---|---|
| December 31, 2024 | Next day through batch day 120 (28, 59, 89 or 120 days) |
| Batch day 30 | Days 31–120 |
| Batch day 60 | Days 61–120 |
| Batch day 90 | Days 91–120 |

## Quick start

To explore the published results in your browser, open the [ranked heatmap](docs/figures/issue_age_ranks.pdf) or the [full-precision scores](docs/reference/year_end/horizon_metrics.csv). To reproduce a result locally, follow the [CPU setup](docs/reproduce.md#1-install-the-cpu-environment), then run this example from the repository root. It prints the pooled-increment scores over days 31–120 and rebuilds the heatmap.

```bash
./run-local - <<'PYTHON'
import pandas as pd

scores = pd.read_csv("docs/reference/year_end/horizon_metrics.csv")
row = scores[(scores["setup"] == "Day 30") & (scores["model"] == "Pooled increments")]
print(row[["mae", "mape"]].round({"mae": 6, "mape": 2}).to_string(index=False))
PYTHON
./run-local experiments/plot_issue_age_ranks.py
```

Expected MAE is **0.001962 incidents per device** and MAPE is **32.11%**. The plotter writes a two-page PDF and a PNG preview under `docs/figures/`. To generate the forecasts themselves, follow the [experiment tutorial](docs/reproduce.md).

## Forecast results

[![Ranked heatmap of five forecast metrics for 17 model settings across four forecast windows](docs/figures/issue_age_ranks.png)](docs/figures/issue_age_ranks.pdf)

Each cell shows the score and its rank in parentheses. Darker blue indicates a better rank. MAE and MSE are multiplied by 1,000 for display. The CSV contains their original units. All scores give equal weight to each batch. [Metric definitions and scoring rules](docs/year-end.md#forecast-metrics)

- **Mixed horizons.** Chronos-2 tuned on 50% of eligible histories and standard Chronos-3 had nearly identical MAE (4.306 and 4.307 incidents per 1,000 devices). Chronos-3 with text had the lowest MAPE (40.61%).
- **Fixed horizons.** Pooled increments had the lowest MAE and MAPE at all three issue ages. CatBoost had the lowest MSE and highest R² in all four setups. [Scores for all 17 settings](docs/reference/year_end/horizon_metrics.csv)
- **Across reporting years.** Using each batch’s observed incidents improved the pooled forecast over the historical profile alone in all 12 year-by-setup comparisons. Pooled increments also had lower MAE than fixed-setting CatBoost over days 91–120 in both 2023 and 2024. [Pooling ablation](docs/reference/pooling_ablation/horizon_scores.csv) · [Two-year comparison](docs/reference/year_replication/horizon_scores.csv) · [Paired intervals](docs/reference/year_replication/horizon_intervals.csv)

## Recorded and forecast batch trajectories

[![Recorded and forecast incident rates for three 2024 product batches at monitoring days 30, 60 and 90](docs/figures/year_end_rq1.png)](docs/figures/year_end_rq1.pdf)

Each column follows one batch. Read down the column to see how the forecast changes as more observations become available. The dark curve traces recorded IFIR through day 120. Colored curves start at the issue day and show each model’s forecast.
