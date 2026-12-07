# December 31 endpoint evaluation

The validation set contains the 170 product batches under observation on December 31, 2022. Training records end December 31, 2021. After selection, refit through December 31, 2023 and forecast once for each of the 172 batches still under observation on December 31, 2024. The monthly records use delivery month-end as day zero. September, October, November and December deliveries are therefore observed through days 92, 61, 31 and 0. The respective test counts are 44, 41, 43 and 44.

Only the day-120 recorded IFIR enters selection and scoring. Each batch has equal weight even when its remaining horizon is longer. December batches remain eligible: trees fill missing lag values with the day-zero rate and use zero prefix correction, neural models left-pad the initial context with that rate, and the pooled model starts with its population multiplier of one.

## Reproduction

Follow the [environment setup and ordered experiment commands](../README.md#environment-setup).

The report verifies the batch IDs, observed history lengths, forecast coverage and recorded endpoints against the raw data, then checks the selected tree and neural scores against the tuning logs. It fits the deterministic pooled model once. Outputs include the [endpoint predictions](reference/year_end/endpoints.parquet), [trial scores and hyperparameters](reference/year_end/tuning.csv), [scores by seed](reference/year_end/metrics_by_seed.csv) and [seed-averaged metrics](reference/year_end/metrics.csv). RPE is signed and uses positive observed endpoints.

## RQ1 comparison of forecast issue ages

The December 31 setup reproduces the operational snapshot. The fixed-age setups use the same 172 test batches and reveal only monitoring days 0 through 30, 60 or 90 before forecasting day 120. A fixed-age issue date depends on delivery month and can fall in 2025. All setups use records through December 2023 for fitting, the original validation-selected hyperparameters, and the same historical sampling and training schedule for foundation-model adaptation. Each setup is scored separately, with one endpoint per batch and seed.

The summarizer verifies every batch, issue age and recorded endpoint against the source data, then writes the [seed-averaged scores](reference/year_end/issue_age_metrics.csv), [per-seed scores](reference/year_end/issue_age_metrics_by_seed.csv) and [fixed-age predictions](reference/year_end/fixed_age_endpoints.parquet). Figure 6.3 checks the plotted day-120 values against these predictions. Its three columns show the September, October and November batches closest to their monthly median final rates. [Forecast trajectories](figures/year_end_rq1.pdf) · [Numeric heat map](figures/issue_age_ranks.pdf)

## RQ3 pooling ablation

Run `./run-local experiments/pooling_ablation.py` to compare full partial pooling with three single-component removals. Without an age profile (`flat_age`), every day uses total training additions divided by total training device-days, and the multiplier variance is re-estimated against that constant rate. Without batch adjustment (`historical`), the multiplier is one. Without shrinkage (`batch_ratio`), it is the observed-to-expected ratio. The full model (`partial`) retains all three components. The four methods use identical training records and forecast the same day-120 outcomes for the December 2022, 2023 and 2024 reporting dates, both at each reporting date and at fixed ages 30, 60 and 90. When the expected count is zero each method uses its own historical baseline. Subgroup comparisons always use the full model’s expected count. No settings are tuned. The runner checks the 2024 partial-pooling forecasts against the published Table 6.3 endpoints.

[Batch-level forecasts, observed and expected additions, and shrinkage weights](reference/pooling_ablation/endpoints.parquet) · [Four metrics by year, issue setup and expected count](reference/pooling_ablation/scores.csv). Paired MAE differences subtract the comparator's MAE from partial pooling's MAE. For RPE, a positive gain means the full method brought mean signed RPE closer to zero than the comparator. In each of 5,000 paired bootstrap samples, the analysis takes the absolute value after averaging signed percentage errors for each method, then subtracts the full value from the comparator. RPE intervals use batches with positive recorded endpoints. Percentile intervals describe batch-to-batch uncertainty within a year and issue setup.

### Comparison across reporting years

The focused replication compares pooled increments, fixed-setting CatBoost, and zero-shot and fully adapted Chronos-2 and TimesFM 2.5. CatBoost uses depth 5, 128 iterations and learning rate 0.05 in both years. Each annual refit uses records available through the preceding December 31. Both foundation models use the full eligible training set for one pass in the adapted condition. Model choices and adaptation fractions are fixed across years. The comparison is retrospective.

For each reporting year and issue setup, the analysis computes MAE, MSE, R² and signed mean RPE on the same batches. A method is nondominated if no competitor matches or improves every metric while improving at least one. RPE is compared by distance from zero. MSE and R² give the same ordering within a setup. Pairwise intervals use 5,000 paired bootstrap draws of whole batches with all model seeds retained. Each draw recomputes the outcome variance for R² and takes the absolute value after averaging signed percentage errors. Intervals are pointwise within a year and issue setup. [Reproduction steps](../README.md#reproduce-the-experiments) · [Paired comparisons](reference/year_replication/paired_differences.csv)
