# Earlier four-origin experiments and forecast files

The current thesis uses the [single year-end forecast protocol](year-end.md). The commands and scores below reproduce the earlier four-origin benchmark.

| To reproduce | Run from the checkout |
|---|---|
| Published mean and sample SD across seeds 17, 42 and 73 | `./run-local experiments/multi_seed.py` |
| Single seed, all six models, tree ablations and the persistence baseline | `./run-local experiments/fixed_origin.py` |
| Check the full forecast and its manifest | `./run-local experiments/verify_fixed_origin.py` |
| Test whether future outcomes or input order affect predictions | `./run-local experiments/check_origin_inputs.py` |
| Fit tree or deep-learning models separately | `./run-local experiments/train_trees.py` or `./run-local experiments/train_neural.py` |
| Tune trees using Optuna | `./run-local experiments/tune_trees.py --optuna --year 2022 --test-year 2024` |
| Tune deep-learning models using Optuna | `./run-local experiments/tune_neural.py` |

The main benchmark computes metrics separately at each seed, using identical folds and scoring rows. Tree estimator initialization uses the base seed. Neural training and tree forecast perturbations use base seed plus cohort year in the backtest and the base seed for the final fit. The `*_by_seed.csv` files retain individual scores. The `*_summary.csv` files report mean and sample SD over the runs (denominator *n* − 1). The model forecasts for open batches remain available separately for each seed.

The [tree capacity study](#tree-hyperparameter-tuning) and [expanded Optuna studies](#expanded-optuna-searches) use chronological validation and average the three benchmark seeds.


## Forecast files

```mermaid
flowchart LR
    A["Daily batch history"] --> B["Observed prefix"]
    B --> C["Forecast to day 120"]
    C --> D["Historical origins<br/>Score observed outcomes"]
    C --> E["Latest origin<br/>Deliver outstanding days"]
    classDef observed fill:#e5f3ef,stroke:#28715f,color:#163e34
    classDef predicted fill:#e9eff9,stroke:#446899,color:#1f3658
    class A,B observed
    class C,D,E predicted
```

Each batch is identified by delivery year, delivery month, product group (`BU`), channel (`SEGMENT2`) and region (`GEO`). In the output, `origin` is the last observed monitoring day and `day` is the target day. Rates are incidents per device. A missing `actual` denotes an unobserved target and is excluded from accuracy scores.

| File in `forecasts/fixed_origin/` | What to look for |
|---|---|
| `latest.csv.gz` or `latest.parquet` | The forecast for every outstanding day of every open batch, fitted on the full observed extract. |
| `paths.parquet` | Historical paths for each batch and origin, with model predictions and observed outcomes where available. |
| `metrics.csv` | MAE, MSE, weighted absolute percentage error, coverage and number of paths violating a business rule. |
| `endpoint_metrics.csv` | Day-120 MAE and signed bias (forecast minus observed) for completed batches. |
| `manifest.json` | Training cutoffs, model list, seed, package versions and input/output checksums. |

To check exact reproducibility after the full benchmark finishes, run it again in another directory:

```bash
./run-local experiments/fixed_origin.py --output .cache/replay
./run-local experiments/verify_fixed_origin.py --compare .cache/replay
```

## Forecast protocol

For fixed batch volume $V>0$ and cumulative incident count $C_t$, the target is $r_t=C_t/V$. At issue day $o$ the delivery rule is $\hat r_{o+1}\geq r_o$ and $\hat r_{t}\geq\hat r_{t-1}$ for $t>o+1$. Zero and flat segments are valid. Earlier releases forced growth on the first day or allowed small declines later. The current path check counts any decline as a violation.

- **Backtest.** Issue a forecast at each available age in 21, 51, 82, and 110 and extend it through day 120. A short batch enters every origin it has actually reached. Scores use observed future days only. Multiple origins can forecast the same eventual observation.
- **Training cutoff.** The extract supplies cohort month and monitoring age but no event-report timestamps. We assume availability at cohort month-end plus age in days. For each cohort year after 2021, training stops at the preceding December 31. For the first year, only the 902 rows from the first cohort month through age 21 are available for the initial fit. The first-year results include this sparse-history regime. The latest-forecast fit treats the supplied extract as one observed snapshot.
- **Tree inputs.** Training predictors use previous rates and previous cumulative count. Past the origin, predicted rates update the lag buffer, count estimate, and change. Positive mean prefix residuals supply the bias adjustment. Multiplicative lag perturbations use an explicit seed. Each prediction is the larger of the model estimate (including its prefix bias adjustment) and the preceding rate, starting at the last observation. The no-noise variant still feeds back its own predictions. The no-lag variant omits the three rate lag columns and keeps the previous count and rate change.
- **Model settings.** All trees use 128 boosting iterations, depth five, and learning rate 0.05. These fixed settings avoid importing the submission's full-extract tuning. For the new neural training we use NeuralForecast implementations, 14-day contexts, seven-day prediction blocks, and 100 optimizer steps per annual or final fit. Each neural model receives batch descriptors and log volume. Blocks are recursively extended using each model's own predictions and aligned with the model-returned scenario and target age. After generating the raw neural path, the delivery step takes its running maximum starting at the observed origin rate. The named model columns contain the delivered forecasts. Columns ending in `_raw` retain the original neural predictions for accuracy and violation comparisons. The optimizer budget is fixed across models and was not selected by validation.
- **Evaluation.** Accuracy uses the same observed batch-days across models. The endpoint report separately measures the final value relevant to quality monitoring. Path compliance is evaluated through day 120, including unobserved days; a path fails if it becomes negative or falls below its preceding value, including the last observation. Persistence holds the origin rate constant throughout.

## Archived predictions

The [original submission files and reproduction scripts](https://github.com/Barnett888/Smart-KPI-Enhancement/tree/653441a) remain available at the pre-cleanup revision. The current checkout uses the dated batch histories for the thesis evaluation.

## Increment study

Run the deterministic alternatives with the same annual training cutoffs and forecast origins as the level models. The family comparisons also use the saved paths for trees, deep learning and foundation models.

```bash
./run-local experiments/fixed_origin.py --models PrefixPace AgeProfile PooledAgeProfile --output forecasts/increments
./run-local experiments/verify_fixed_origin.py --output forecasts/increments
```

`PrefixPace` extends the mean daily change since day zero. `AgeProfile` estimates a device-weighted daily incident rate by monitoring age on training records. It scales that profile to the batch's observed count increase. For an age absent from the training fold, both age-profile methods use the training-wide rate per device-day. If the historical age profile has zero cumulative exposure-weighted rate through the origin, the unpooled method falls back to prefix pace.

`PooledAgeProfile` shrinks the batch multiplier toward one using a gamma–Poisson moment estimate fitted to the same training data. Sparse prefixes can borrow the historical rate even after zero observed incidents. Its daily increment is an expected rate, so a positive forecast does not imply that an individual batch must record an incident every day. The study is a follow-up on the same extract that revealed the plateau issue. Its scores are exploratory until tested on newer cohorts.

The gallery uses the observed day-120 outcome **only after forecasting**, to rank the 2,110 completed day-51 batches by absolute endpoint error within each product group. It selects the nearest index to `q × (n − 1)` at q = 0.10, 0.50 and 0.90, breaking ties by batch index. The volume plot uses all completed batches, taking the median and 90th percentile of per-batch path MAE within each volume band.

## Tree hyperparameter tuning

```bash
./run-local experiments/tune_trees.py --year 2022 --test-year 2024 --output .cache/tuning/trees.csv
```

1. Fit each tree using records available through December 31, 2021. Cross depths 3 and 5 with 64 and 128 iterations, keeping the learning rate at 0.05.
2. Forecast the 2022 cohorts from days 21, 51, 82 and 110 through day 120 with the same recursive rules as the plotted trees. Compute path MAE over all 111,888 observed batch–origin–target rows at each seed (17, 42 and 73). Each observed row has equal weight.
3. For each tree, choose the configuration with the lowest mean seed MAE. Exact ties favor smaller depth, then fewer iterations.
4. Refit the selected and benchmark configurations using records available through December 31, 2023. Score the 2024 cohorts on 111,240 observed rows per seed. All validation outcomes predate this refit. Identical selected and benchmark settings share one fit per seed.

| Tree | Depth / iterations selected | 2022 validation MAE | 2024 selected MAE | 2024 benchmark MAE |
|---|---:|---:|---:|---:|
| LightGBM | 5 / 128 | 0.4641 | 2.6569 | 2.6569 |
| XGBoost | 3 / 128 | 0.4393 | 0.5669 | 0.5672 |
| CatBoost | 5 / 128 | 0.4418 | 0.5789 | 0.5789 |

The table uses incidents per 100 devices. CSV files store incidents per device. The [grid summary](reference/trees.csv), [validation scores by seed](reference/trees_by_seed.csv) and [2024 scores by seed](reference/trees_test.csv) are included for comparison. The gallery uses the original common-capacity fits. The pooled increment model estimates its pooling strength by moments on each training fold and has no tree-depth or iteration settings.

### Expanded Optuna searches

```bash
./run-local experiments/tune_trees.py --optuna --year 2022 --test-year 2024 --output docs/reference/optuna/tree.csv
./run-local experiments/tune_neural.py --year 2022 --test-year 2024 --output-dir docs/reference/optuna
```

Each model has its own 15-trial Optuna TPE study (sampler seed 42, five startup trials including the original benchmark). For trees we search depth 2–8 inclusive, 32/64/128/256 boosting iterations and a log-scaled learning rate from 0.01 to 0.2. For neural models we search hidden width 8/16/32/64, 50/100/200 optimizer steps and a log-scaled learning rate from 0.0001 to 0.005. We also vary the number of DeepAR LSTM layers (1/2/3), TFT attention heads (1/2/4) or TiDE decoder output units (4/8/16/32). The neural context and output block stay at 14 and seven days.

Each trial scores all observed forecast rows from the four issue days on the 2022 cohort. The objective is MAE averaged over seeds 17, 42 and 73. After selection, the selected and original settings are refitted for 2024. The [per-model results](reference/optuna/) report the sampled parameters, cutoff, row count, seed and selected/benchmark flags, plus MAE, MSE, signed RPE and R². These cohort diagnostics weight every observed forecast row equally. RPE uses positive recorded rates only. Foundation-model experiments use their existing training and inference entry points.

Held-out comparison in incidents per device (learning rates rounded here):

| Model | Validation-selected settings | 2022 validation MAE | 2024 selected MAE | 2024 benchmark MAE |
|---|---|---:|---:|---:|
| LightGBM | max_depth=5, n_estimators=32, learning_rate=0.14552 | 0.004390 | 0.016561 | 0.026569 |
| XGBoost | max_depth=5, n_estimators=32, learning_rate=0.13053 | 0.004033 | 0.004871 | 0.005672 |
| CatBoost | max_depth=7, n_estimators=256, learning_rate=0.11216 | 0.004323 | 0.005639 | 0.005789 |
| DeepAR | hidden_size=8, learning_rate=0.00010443, steps=50, lstm_n_layers=2 | 0.005887 | 0.016954 | 0.128438 |
| TFT | hidden_size=32, learning_rate=0.0015267, steps=200, n_head=2 | 0.004904 | 0.021301 | 0.017534 |
| TiDE | hidden_size=16, learning_rate=0.00010238, steps=50, decoder_output_dim=32 | 0.016336 | 0.021974 | 0.036254 |

## Zero-shot and few-shot Chronos-2 across four issue days

The study forecasts each batch independently using its cumulative IFIR through day 21, 51, 82 or 110. At each year-specific training cutoff, 10%, 50% and 100% refer to **whole eligible batch histories**, rounded up. Seeds 17, 42 and 73 give nested subsets within each year and seed. Each fine-tuning run starts from the pinned pretrained checkpoint. Every selected history contributes once to a full-parameter AdamW update using the built-in quantile loss. Each update uses up to 16 histories, learning rate 1e-6, weight decay 0.01 and gradient clipping at norm 1. Each history is split at one randomly selected eligible benchmark issue day, or halfway through short records. Larger subsets give both more batches and more updates at one epoch. Forecasts use the median and the same anchored running maximum at all fractions.

Run from the repository root in a dedicated environment with PyTorch, chronos-forecasting 2.3.2, pandas, pyarrow and matplotlib. Published results used PyTorch 2.15.0 and GPU inference for all four variants. For CPU use `--device cpu`. The fold report uses the saved increment benchmark to verify the evaluation cohort.

```bash
python experiments/chronos_adaptation.py --device cuda
python experiments/chronos_report.py
```

The first command writes forecasts and exact training membership to `forecasts/chronos_adaptation`. Completed fold outputs are reused. Use a fresh `--output` directory (and matching report `--input`) to repeat the experiment from scratch. The second command checks reference targets, forecast coverage, monotonicity, cutoffs and nested membership before producing [scores by seed](reference/chronos_scores.csv) and [training sample sizes](reference/chronos_folds.csv).

### TimesFM 2.5 comparison

Use the completed Chronos-2 run's batch-selection CSVs in `forecasts/chronos_adaptation`. The TimesFM experiment reads the selected identifiers and historical training lengths for each year, seed and training fraction. It uses the PyTorch TimesFM 2.5 API from `timesfm==3.0.2` and the locally cached `google/timesfm-2.5-200m-pytorch` checkpoint at revision `1d952420fba87f3c6dee4f240de0f1a0fbc790e3`. The experiment used CUDA. From the repository root, in the TimesFM environment, run:

```bash
python experiments/timesfm_adaptation.py
```

### Chronos-3 Small zero-shot comparison

Use a separate Python environment with `chronos-forecasting==3.0.0`, PyTorch 2.15.0 and pyarrow. The runner pins Amazon's 156M-parameter Small checkpoint, uses the same four issue days and anchored median as Chronos-2, and disables cross-batch learning. The model receives only the batch's recorded IFIR prefix. Run from the repository root:

```bash
python experiments/chronos3_zero_shot.py --device cuda
```

### Chronos-3 text and seed replay

The text runner gives every eligible batch the same IFIR description as a structured trend statement, with the local Qwen text encoder. Its matched series-only control uses the same inference settings. Both apply the anchored running maximum.

After the default series-only run above, run `python experiments/chronos3_text.py --device cuda` in the same environment. This writes the reference paths and `text_scores.csv` to `forecasts/chronos3_small/`. The tested seeds change the PyTorch random state before loading the fixed inference models. To reproduce all three full-panel replays and the source-data audit:

```bash
for seed in 17 42 73; do
    output="forecasts/chronos3_small/replay-$seed"
    python experiments/chronos3_zero_shot.py --device cuda --seed "$seed" --output "$output"
    python experiments/chronos3_text.py --device cuda --seed "$seed" --output "$output"
done
./run-local experiments/audit_coverage.py
```

The audit reconstructs each eligible batch, issue day and target day from the raw extract, including forecasts awaiting outcomes. It checks target values and path constraints for every run, then checks every Chronos-3 replay against the original saved values. The output is [coverage by run and issue day](reference/coverage_by_run.csv). [Overall text scores](reference/chronos3_text.csv) use the same equal-batch averaging as the thesis.

### Equal-batch comparison

After generating all forecast files, run `./run-local experiments/overall_metrics.py` to align the forecasts with the benchmark by batch, issue day and target day, check the anchored running maximum, and write `docs/reference/overall_metrics.csv`. The two target periods are all observed forecast days before day 120 and the observed day-120 endpoints. Scores use original IFIR units and equal weight per batch.

## All batches

Generate the increment paths, the three-seed tree and neural paths, all Chronos-2 and TimesFM runs, and the Chronos-3 Small series-only and text paths first. Run `./run-local experiments/batch_atlas.py` to rebuild the [2,274 batch pages and score tables](batch-results/README.md). Use `--tables-only` for the tables or `--years 2025` to redraw a single year. Run `./run-local experiments/comparison_figures.py` for the README and thesis figures. They use the same aligned paths and repeat the recorded IFIR for every model family. Black curves end at the last observation, including for unfinished batches.
