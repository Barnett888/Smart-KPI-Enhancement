# All 2,274 batch forecasts

Start with the [daily MAE table, one row per batch](daily-mae-by-batch.csv). Its 21 model columns average that batch’s available issue-day scores. Use the [batch index](index.csv) to find a product, channel, region and delivery month. Open its delivery-year PDF and go to the one-based page in `atlas_page`. Each page shows one batch and all forecast issue days it reached. The six columns show tree models, deep learning, Chronos-2, TimesFM 2.5, Chronos-3 Small and increment baselines. The black curve with dots follows recorded IFIR; it ends when the available data end. Forecasts continue to day 120. Vertical scales are local to each panel. Stochastic curves use seed 42.

| Delivery year | PDF, one page per batch |
|---|---:|
| 2021 | [514 batches](batches-2021.pdf) |
| 2022 | [518 batches](batches-2022.pdf) |
| 2023 | [519 batches](batches-2023.pdf) |
| 2024 | [515 batches](batches-2024.pdf) |
| 2025 | [208 batches](batches-2025.pdf) |

[Download the batch scores (CSV, gzip)](batch-scores.csv.gz) for all 8,858 eligible batch and issue-day combinations across 21 settings (186,018 rows). Each row includes the identifiers, available observations, daily MAE, day-120 MAE, signed relative percentage error, and PDF page. Absolute errors use incidents per 100 devices. Signed RPE uses only positive observed IFIR. Errors average the per-seed scores for stochastic models. Empty error cells indicate that no qualifying outcome exists. These files describe forecasts from the historical evaluation cutoffs.

[All-model summary (CSV)](summary.csv) gives each batch equal weight. For each metric, average available issue-day scores within a batch, then average across batches. The four day-specific daily MAE columns average the batch errors for that issue day only. Daily MAE and signed RPE cover 2,237 distinct batches. Day-120 MAE covers 2,110. The remaining 37 batches ended at the earliest issue day and have forecasts but no subsequent outcomes. The full set of historical predictions can be regenerated with the [experiment commands](../experiments.md).
