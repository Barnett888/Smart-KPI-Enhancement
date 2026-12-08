# Evaluating daily IFIR forecasts

## Chronological split

Each product batch has its own monitoring clock. At a calendar cutoff, a completed batch contributes days 0–120 and an open batch contributes only its recorded prefix. Training windows must fit entirely inside the available history. A November delivery, for example, contributes days 0–31 on December 31. Its subsequent observations become eligible only at a later cutoff.

| Stage | Latest training record | Complete + partial training histories | Evaluation batches |
|---|---|---:|---|
| Hyperparameter selection | Dec 31, 2021 | 341 + 173 | 170 open on Dec 31, 2022 |
| Final training and testing | Dec 31, 2023 | 1,379 + 172 | 172 open on Dec 31, 2024 |

Tree and neural hyperparameters minimize day-120 validation MAE averaged over seeds 17, 42 and 73. Final training uses the selected settings. All 172 test batches subsequently reached day 120. Their later observations supply the recorded outcomes for evaluation. [Validation trials](reference/year_end/tuning.csv)

## Forecast metrics

For batch $b$, let $s_b$ be its last observed monitoring day. On every day $t=s_b+1,\ldots,120$, the error is $e_{b,t}=\hat r_{b,t}-r_{b,t}$, where $r_{b,t}$ is recorded cumulative IFIR. Within each issue setup, write $\langle x\rangle$ for the mean over forecast days within each batch, then over batches. A 28-day forecast and a 120-day forecast therefore have equal total weight. For percentage errors, $\langle x\rangle_+$ uses only days with positive recorded IFIR in each batch.

| Metric | Overall score | Best value |
|---|---|---|
| MAE | Mean absolute daily error, $\langle \lvert e\rvert\rangle$ | Lowest |
| MSE | Mean squared daily error, $\langle e^2\rangle$ | Lowest |
| R² | $1-\mathrm{MSE}/\langle(r-\langle r\rangle)^2\rangle$ | Highest |
| Signed RPE (%) | $100\langle e/r\rangle_+$ | Closest to zero |
| MAPE (%) | $100\langle \lvert e\rvert/r\rangle_+$ | Lowest |

For models run with multiple seeds, the reported score averages across seeds. A positive signed RPE indicates average overprediction. Two daily relative errors of +10% and −10% in one batch contribute 0% signed RPE and 10% MAPE. [Daily scoring implementation](../experiments/score_horizons.py)

## RQ1 and RQ2 model comparisons

On December 31, September through December deliveries have reached monitoring days 92, 61, 31 and 0, respectively. The first scored day is always the following day. At fixed issue ages (30, 60 and 90), the same batches have 90, 60 and 30 forecast days each. The training cutoff stays fixed across setups.

Figure 6.4 ranks the 17 model settings separately for each setup and metric. The Chronos-3 rows correspond to the standard forecast and the forecast with the IFIR text description. For Chronos-2 and TimesFM, the percentage in the model name is the share of eligible historical batches used for fine-tuning. To inspect RQ2, compare zero-shot and tuned rows, or the two Chronos-3 rows, within the same panel. [Ranked heatmap](figures/issue_age_ranks.pdf) · [Unrounded scores](reference/year_end/horizon_metrics.csv)

## RQ3 pooling ablation

Across the 2022, 2023 and 2024 reporting years, the full pooled-increment model uses historical incident rates by monitoring day, adjusts them using the open batch’s observed incident count, and shrinks that adjustment toward one. Each comparison removes one component while holding forecast days and batches fixed.

| Model in the results file | Change to the full forecast |
|---|---|
| `partial` | Full model |
| `flat_age` | Fit a constant daily rate and re-estimate the multiplier variance |
| `historical` | Use historical rates with a multiplier of one |
| `batch_ratio` | Use the observed-to-expected ratio without shrinkage when the expected count is positive |

The shrinkage gain is the absolute mean signed RPE of the unshrunk model minus that of the full model, in percentage points. A positive gain means shrinkage moved average bias closer to zero. Paired 95% intervals use 5,000 draws of whole batches. All days for each sampled batch stay together. [Full-horizon ablation scores](reference/pooling_ablation/horizon_scores.csv) · [Paired intervals](reference/year_replication/horizon_intervals.csv)

## Comparison across reporting years

The 2023 and 2024 replication compares six settings on 172 batches per year. These are pooled increments, CatBoost with depth 5, 128 iterations and learning rate 0.05, and zero-shot and fully fine-tuned Chronos-2 and TimesFM. Each year uses historical records through the preceding December 31. In the paired MAE intervals, a negative pooled-minus-CatBoost difference favors pooled increments. Differences in the CSV are in incidents per device. [Two-year scores](reference/year_replication/horizon_scores.csv) · [Interval calculations](../experiments/horizon_replication.py)

## Reproduction files

Use the linked full-horizon CSVs above for the thesis results. The endpoint archives store the last prediction of each path and its recorded outcome. The daily scorer checks these against day 120 and verifies the complete sequence of forecast days before aggregating errors. The tutorial shows how to rebuild the intermediate daily paths under `.cache/horizon/`. [December 31 endpoints](reference/year_end/endpoints.parquet) · [Fixed-age endpoints](reference/year_end/fixed_age_endpoints.parquet) · [Reproduction tutorial](reproduce.md)
