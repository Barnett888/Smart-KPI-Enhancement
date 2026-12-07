# December 31 endpoint evaluation

The validation cohort contains the 170 product batches under observation on December 31, 2022. Training records end December 31, 2021. After selection, refit through December 31, 2023 and forecast once for each of the 172 batches still under observation on December 31, 2024. The monthly records use delivery month-end as day zero. September, October, November and December deliveries are therefore observed through days 92, 61, 31 and 0. The respective test counts are 44, 41, 43 and 44.

Only the day-120 recorded IFIR enters selection and scoring. Each batch has equal weight even when its remaining horizon is longer. December batches remain eligible: trees fill missing lag values with the day-zero rate and use zero prefix correction, neural models left-pad the initial context with that rate, and the pooled model starts with its population multiplier of one.

## Reproduction

Run at the repository root. The CPU benchmark environment includes Optuna. Each 15-trial TPE study evaluates the same three seeds (17, 42 and 73). The original configuration is the first trial.

```bash
./run-local experiments/tune_trees.py --optuna --year-end --year 2022 --test-year 2024 --output .cache/year-end/tree.csv
./run-local experiments/tune_neural.py --year-end --year 2022 --test-year 2024 --output-dir .cache/year-end
```

Run the following GPU experiments in their respective environments (Chronos Forecasting 2.3.2, TimesFM 3.0.2 and Chronos Forecasting 3.0.0). The pinned model files must be cached locally. For Chronos-3 text, also cache the pinned Qwen encoder. The fine-tuning fractions use nested samples of available historical batches and a fixed schedule. Zero-shot and adapted settings are evaluated at all three seeds.

```bash
python experiments/year_end_foundations.py chronos2
python experiments/year_end_foundations.py timesfm
python experiments/year_end_foundations.py chronos3
./run-local experiments/year_end_report.py
```

The report verifies the batch IDs, observed history lengths, forecast coverage and recorded endpoints against the raw data, then checks the selected tree and neural scores against the tuning logs. It fits the deterministic pooled model once. Outputs include the [endpoint predictions](reference/year_end/endpoints.parquet), [trial scores and hyperparameters](reference/year_end/tuning.csv), [scores by seed](reference/year_end/metrics_by_seed.csv) and [seed-averaged metrics](reference/year_end/metrics.csv). RPE is signed and uses positive observed endpoints.

## RQ1 comparison of forecast issue ages

The December 31 setup reproduces the operational snapshot. The fixed-age setups use the same 172 test batches and reveal only monitoring days 0 through 30, 60 or 90 before forecasting day 120. A fixed-age issue date depends on delivery month and can fall in 2025. All setups use records through December 2023 for fitting, the original validation-selected hyperparameters, and the same historical sampling and training schedule for foundation-model adaptation. Each setup is scored separately, with one endpoint per batch and seed.

Run each foundation-model command in its corresponding environment. The summarizer checks every issue age and observed endpoint against the raw cohort, verifies the December 31 metrics against the published results, then writes the combined [scores](reference/year_end/issue_age_metrics.csv), [per-seed scores](reference/year_end/issue_age_metrics_by_seed.csv) and [additional batch-level predictions](reference/year_end/fixed_age_endpoints.parquet).

```bash
./run-local experiments/fixed_age_comparison.py forecast
python experiments/year_end_foundations.py chronos2 --fixed-ages
python experiments/year_end_foundations.py timesfm --fixed-ages
python experiments/year_end_foundations.py chronos3 --fixed-ages
./run-local experiments/fixed_age_comparison.py summarize
```

Figure 6.3 uses the following seed-42 path runs (one deterministic run for pooled increments). Run each foundation-model command in its own environment. The plot checks all ten models' day-120 values against the published fixed-age endpoints before selecting the September, October and November batches closest to their respective monthly median final rates. Each column identifies its batch by the five delivery fields. Each panel overlays its forecast paths on the full observed history.

```bash
./run-local experiments/fixed_age_comparison.py figure-paths
python experiments/year_end_foundations.py chronos2 --figure-paths
python experiments/year_end_foundations.py timesfm --figure-paths
python experiments/year_end_foundations.py chronos3 --figure-paths
./run-local experiments/plot_year_end_paths.py
```

Rebuild the [RQ1 rank heat map](figures/issue_age_ranks.pdf) from the unrounded issue-age scores with `./run-local experiments/plot_issue_age_ranks.py`.

## RQ3 pooling ablation

Run `./run-local experiments/pooling_ablation.py` to compare full partial pooling with three single-component removals. Without an age profile (`flat_age`), every day uses total training additions divided by total training device-days, and the multiplier variance is re-estimated against that constant rate. Without batch adjustment (`historical`), the multiplier is one. Without shrinkage (`batch_ratio`), it is the observed-to-expected ratio. The full model (`partial`) retains all three components. The four methods use identical training records and forecast the same day-120 outcomes for the December 2022, 2023 and 2024 cohorts, both at each reporting date and at fixed ages 30, 60 and 90. When the expected count is zero each method uses its own historical baseline. Subgroup comparisons always use the full model’s expected count. No settings are tuned. The runner checks the 2024 partial-pooling forecasts against the published Table 6.3 endpoints.

[Batch-level forecasts, observed and expected additions, and shrinkage weights](reference/pooling_ablation/endpoints.parquet) · [Four metrics by year, issue setup and expected count](reference/pooling_ablation/scores.csv). Paired MAE differences subtract the comparator's MAE from partial pooling's MAE. For RPE, a positive gain means the full method brought mean signed RPE closer to zero than the comparator. In each of 5,000 paired bootstrap samples, the analysis takes the absolute value after averaging signed percentage errors for each method, then subtracts the full value from the comparator. RPE intervals use batches with positive recorded endpoints. Percentile intervals describe batch-to-batch uncertainty within a year and issue setup.
