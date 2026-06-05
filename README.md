# CIKM2026 Forecasting Pipeline

This repository contains forecasting experiments for the IFIR rate using tree-based models (XGBoost, LightGBM, CatBoost) and deep forecasting baselines (DeepAR, TFT, TiDE). The main data source is the raw CSV under `data/`, and all outputs are written to `forecasts/results/` and `forecasts/visualizations/`.

## Quick start

1. Install dependencies:

```bash
python -m pip install -r requirements.txt.txt
```

2. Train the main forecasting models:

```bash
python train_xgboost.py
python train_lgb.py
python train_catboost.py
```

3. Run the deep-learning baselines (including their own tuning loop):

```bash
python baselines.py -mdl deepar -tr 0.8
python baselines.py -mdl tft -tr 0.8
python baselines.py -mdl tide -tr 0.8
```

4. Evaluate saved forecast outputs:

```bash
python evaluate.py -mdl xgb -tr 0.8
python evaluate.py -mdl lgb -tr 0.8
python evaluate.py -mdl catb -tr 0.8
```

5. Reproduce the ablation study:

```bash
python ablation.py -ablation 1 -mdl lgb
```

## Optional tuning

Tuning for the baseline deep models is self-contained in `baselines.py`. If you want to refresh the tree-model hyperparameters separately, use:

```bash
python tune_xgboost.py
python tune_lgb.py
python tune_catboost.py
```

## Output locations

- Forecast CSV files: `forecasts/results/`
- Plots and diagnostics: `forecasts/visualizations/`
- Model hyperparameters: `models/`