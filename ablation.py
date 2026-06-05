# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import xgboost as xgb
# import lightgbm as lgb
# from catboost import CatBoostRegressor
# from tqdm import tqdm
# import config
# import json
# import warnings
# import argparse
# import os

# warnings.filterwarnings('ignore')
# plt.style.use('default')

# # ------------------------------------------------------------------------------
# # Arguments
# # ------------------------------------------------------------------------------
# parser = argparse.ArgumentParser()
# parser.add_argument('-mdl', required=True, choices=['xgb','lgb','cat'])
# parser.add_argument('-ablate', required=True, type=int, choices=[1,2])
# parser.add_argument('-tr', type=float, default=0.8)
# args = parser.parse_args()

# mdl = args.mdl
# abl = args.ablate
# tr = args.tr
# tr_str = str(tr).replace('.','_')

# # ------------------------------------------------------------------------------
# # Output Folders
# # ------------------------------------------------------------------------------
# base_root = f'ablation_{abl}'
# plot_path = os.path.join(base_root, 'plots', f'{mdl}_{tr_str}')
# csv_full = os.path.join(base_root, f'ablation_{abl}_{mdl}_{tr_str}.csv')
# os.makedirs(plot_path, exist_ok=True)

# # ------------------------------------------------------------------------------
# # Load Tuned Params
# # ------------------------------------------------------------------------------
# if mdl == 'xgb':
#     with open(config.MODELS/"best_tuned_params.json") as f:
#         tune_dict = json.load(f)
#     params = tune_dict["xgb_hyperparameters"]
# elif mdl == 'lgb':
#     with open(config.MODELS/"best_tuned_params_lgb.json") as f:
#         tune_dict = json.load(f)
#     params = tune_dict["lgb_hyperparameters"]
# else:
#     with open(config.MODELS/"best_tuned_params_cat.json") as f:
#         tune_dict = json.load(f)
#     params = tune_dict["cat_hyperparameters"]
# inf_cfg = tune_dict["inference_parameters"]

# # ------------------------------------------------------------------------------
# # Data Functions
# # ------------------------------------------------------------------------------
# def load_and_explore_data(file_path):
#     df = pd.read_csv(file_path, keep_default_na=False, na_values=['<NA>'])
#     req_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH','IFIR_DAY','IFIR_RATE']
#     miss = [c for c in req_cols if c not in df.columns]
#     if miss: raise ValueError(f"Missing: {miss}")
#     if 'FLAG_PREDICT_MONTH' in df.columns:
#         df = df.drop(columns=['FLAG_PREDICT_MONTH'])
#     return df

# def preprocess_data(df):
#     cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
#     for c in cat_cols:
#         df[c] = df[c].astype('category')
#     df = df.sort_values(cat_cols+['IFIR_DAY']).rename(columns={'IFIR_DAY':'TIME_STEP'})
#     for c in ['VOLUME','CUM_FAILED_QTY']:
#         df[c] = df.groupby(cat_cols, group_keys=False)[c].ffill().fillna(df[c].median())
#     df['LOCAL_TREND'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].diff().fillna(0)
#     return df

# # ---------------------------
# # ✅ Ablation 1: NO LAGS
# # ---------------------------
# def add_lag_features(df):
#     if abl == 1:
#         return df
#     cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
#     df = df.sort_values(cat_cols+['TIME_STEP'])
#     for lag in [1,2,3]:
#         df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].shift(lag)
#         df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)[f'lag{lag}'].bfill()
#     return df

# def prepare_model_data(df):
#     target = 'IFIR_RATE'
#     cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
#     num_cols = ['VOLUME','CUM_FAILED_QTY','TIME_STEP','LOCAL_TREND']

#     # ✅ Only add lags if NOT ablation 1
#     if abl != 1:
#         num_cols += ['lag1','lag2','lag3']

#     for c in num_cols:
#         if c not in df: df[c] = 0

#     enc = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
#     X = enc.drop(columns=[target], errors='ignore')
#     y = enc[target]
#     return X, y, X.columns.tolist()

# # ------------------------------------------------------------------------------
# # ✅ ONE GLOBAL TRAINING — NO REPEAT
# # ------------------------------------------------------------------------------
# def train_global_model(X, y, df_raw):
#     print("[INFO] Building training indices...")
#     cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
#     groups = df_raw.groupby(cat_cols).groups
#     train_idx = []

#     for key, idx in groups.items():
#         sub = df_raw.loc[idx].sort_values('TIME_STEP')
#         split = min(round(tr*len(sub)), len(sub)-1)
#         train_idx.extend(sub.index[:split])

#     X_train = X.loc[train_idx]
#     y_train = y.loc[train_idx]

#     print(f"[INFO] Training {mdl.upper()} (once)")
#     if mdl == 'xgb':
#         cons = {f:1 if f in ['VOLUME','CUM_FAILED_QTY','TIME_STEP'] else 0 for f in X_train.columns}
#         model = xgb.XGBRegressor(objective='reg:squarederror', monotone_constraints=cons, random_state=42,** params)
#     elif mdl == 'lgb':
#         model = lgb.LGBMRegressor(random_state=42, verbose=-1, force_col_wise=True,** params)
#     else:
#         model = CatBoostRegressor(random_state=42, verbose=0, **params)

#     model.fit(X_train, y_train)
#     print("[INFO] Training complete — model reused for all forecasts")
#     return model

# # ------------------------------------------------------------------------------
# # ✅ Fixed: No lag access in Ablation 1
# # ------------------------------------------------------------------------------
# def prepare_batch_features(df, feature_names):
#     cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
#     enc = pd.get_dummies(df[cat_cols], columns=cat_cols, drop_first=True)
#     enc = enc.reindex(columns=feature_names, fill_value=0)

#     num_cols = ['VOLUME','CUM_FAILED_QTY','TIME_STEP','LOCAL_TREND']
#     if abl != 1:
#         num_cols += ['lag1','lag2','lag3']

#     for c in num_cols:
#         if c in feature_names and c in df:
#             enc[c] = df[c].values
#     return enc

# # ------------------------------------------------------------------------------
# # ✅ Fixed: No lag noise in Ablation 1/2
# # ------------------------------------------------------------------------------
# def walk_forward(X_tr, y_tr, X_fut, model):
#     last = y_tr.iloc[-1]
#     bias = y_tr.mean() - model.predict(X_tr).mean()

#     use_lags = abl != 1
#     l1 = X_tr['lag1'].iloc[-1] if use_lags else 0
#     l2 = X_tr['lag2'].iloc[-1] if use_lags else 0
#     l3 = X_tr['lag3'].iloc[-1] if use_lags else 0

#     preds, trends = [], []

#     for _, row in X_fut.iterrows():
#         f = row.copy()

#         # ✅ Only apply noise if NOT ablation 2 AND lags exist
#         if use_lags and abl != 2:
#             if not trends:
#                 noise = inf_cfg['base_noise']
#             else:
#                 noise = min(inf_cfg['max_noise'], max(inf_cfg['min_noise'], np.std(trends)*2.5))
#             f['lag1'] = l1 * (1 + np.random.uniform(-0.5*noise, 2*noise))
#             f['lag2'] = l2 * (1 + np.random.uniform(-0.5*noise, 1.7*noise))
#             f['lag3'] = l3 * (1 + np.random.uniform(-0.5*noise, 1.4*noise))

#         pred = model.predict(f.values.reshape(1,-1))[0] + max(0, bias)
#         pred = max(pred, last * inf_cfg['initial_growth']) if not preds else max(pred, preds[-1] * inf_cfg['min_decay'])
#         preds.append(pred)

#         if len(preds) > 1:
#             trends.append(preds[-1] - preds[-2])
#             if len(trends) > 5:
#                 trends.pop(0)

#         if use_lags:
#             l3, l2, l1 = l2, l1, pred

#     return np.array(preds)

# # ------------------------------------------------------------------------------
# # Forecasting Loop
# # ------------------------------------------------------------------------------
# def forecast_all(df, model, feats):
#     cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
#     batches = df[cat_cols].drop_duplicates().values.tolist()
#     out = []

#     for b in tqdm(batches, desc="Forecasting"):
#         bu, s, g, y, m = b
#         sub = df[(df.BU==bu)&(df.SEGMENT2==s)&(df.GEO==g)&(df.YEAR==y)&(df.MONTH==m)].sort_values('TIME_STEP')
#         if sub.empty: continue

#         split = min(round(tr*len(sub)), len(sub)-1)
#         train_df, test_df = sub.iloc[:split], sub.iloc[split:]

#         Xtr = prepare_batch_features(train_df, feats)
#         Xfut = prepare_batch_features(test_df, feats)

#         pred = walk_forward(Xtr, train_df.IFIR_RATE, Xfut, model)
#         test_df['PREDICTED_IFIR_RATE'] = pred
#         train_df['PREDICTED_IFIR_RATE'] = np.nan
#         out.append(pd.concat([train_df, test_df]))

#     return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

# # ------------------------------------------------------------------------------
# # Save Output
# # ------------------------------------------------------------------------------
# def save_output(res):
#     cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
#     batches = res[cat_cols].drop_duplicates().values.tolist()

#     for b in tqdm(batches, desc="Saving plots"):
#         name = f"{mdl}_{b[0]}_{b[1]}_{b[2]}_{b[3]}_{b[4]}".replace('/','_').replace(' ','_')
#         sub = res[(res.BU==b[0])&(res.SEGMENT2==b[1])&(res.GEO==b[2])&(res.YEAR==b[3])&(res.MONTH==b[4])].sort_values('TIME_STEP')
#         if sub.empty: continue

#         fig, (ax1, ax2) = plt.subplots(2,1,figsize=(14,10),height_ratios=[2,1])
#         ax1.plot(sub.TIME_STEP, sub.IFIR_RATE, 'b.-', label='Actual')
#         p = sub[sub.PREDICTED_IFIR_RATE.notna()]
#         if not p.empty:
#             ax1.plot(p.TIME_STEP, p.PREDICTED_IFIR_RATE, 'm.-', label='Predicted')
#         ax1.legend()
#         ax1.grid(alpha=0.3)

#         valid = sub.dropna(subset=['IFIR_RATE','PREDICTED_IFIR_RATE'])
#         if len(valid)>=2:
#             rpe = ((valid.PREDICTED_IFIR_RATE-valid.IFIR_RATE)/valid.IFIR_RATE)*100
#             ax2.plot(valid.TIME_STEP, rpe, 'b.-')
#         ax2.axhline(0, c='k', alpha=0.3)

#         plt.tight_layout()
#         plt.savefig(os.path.join(plot_path, f"{name}.png"), dpi=200)
#         plt.close()

#     res.to_csv(csv_full, index=False)

# # ------------------------------------------------------------------------------
# # Main
# # ------------------------------------------------------------------------------
# def main():
#     print("="*50)
#     print(f"Ablation {abl} | {mdl.upper()} | tr={tr}")
#     print("="*50)

#     df = load_and_explore_data(config.TRAINING_DATA)
#     df = preprocess_data(df)
#     df = add_lag_features(df)
#     X, y, feats = prepare_model_data(df)

#     # ✅ One training
#     model = train_global_model(X, y, df)

#     # Forecast
#     res = forecast_all(df, model, feats)
#     save_output(res)

#     print(f"\n✅ DONE")
#     print(f"CSV: {csv_full}")
#     print(f"Plots: {plot_path}")

# if __name__ == "__main__":
#     main()


















import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from tqdm import tqdm
import config
import json
import warnings
import argparse
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings('ignore')
plt.style.use('default')

# ------------------------------------------------------------------------------
# Arguments
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('-mdl', required=True, choices=['xgb','lgb','cat'])
parser.add_argument('-ablate', required=True, type=int, choices=[1,2])
parser.add_argument('-tr', type=float, default=0.8)
args = parser.parse_args()

mdl = args.mdl
abl = args.ablate
tr = args.tr
tr_str = str(tr).replace('.','_')

# ------------------------------------------------------------------------------
# Output Folders
# ------------------------------------------------------------------------------
base_root = f'ablation_{abl}'
plot_path = os.path.join(base_root, 'plots', f'{mdl}_{tr_str}')
csv_full = os.path.join(base_root, f'ablation_{abl}_{mdl}_{tr_str}.csv')
os.makedirs(plot_path, exist_ok=True)

# ------------------------------------------------------------------------------
# Load Tuned Params
# ------------------------------------------------------------------------------
if mdl == 'xgb':
    with open(config.MODELS/"best_tuned_params.json") as f:
        tune_dict = json.load(f)
    params = tune_dict["xgb_hyperparameters"]
elif mdl == 'lgb':
    with open(config.MODELS/"best_tuned_params_lgb.json") as f:
        tune_dict = json.load(f)
    params = tune_dict["lgb_hyperparameters"]
else:
    with open(config.MODELS/"best_tuned_params_cat.json") as f:
        tune_dict = json.load(f)
    params = tune_dict["cat_hyperparameters"]
inf_cfg = tune_dict["inference_parameters"]

# ------------------------------------------------------------------------------
# Data Functions
# ------------------------------------------------------------------------------
def load_and_explore_data(file_path):
    df = pd.read_csv(file_path, keep_default_na=False, na_values=['<NA>'])
    req_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH','IFIR_DAY','IFIR_RATE']
    miss = [c for c in req_cols if c not in df.columns]
    if miss: raise ValueError(f"Missing: {miss}")
    if 'FLAG_PREDICT_MONTH' in df.columns:
        df = df.drop(columns=['FLAG_PREDICT_MONTH'])
    return df

def preprocess_data(df):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    for c in cat_cols:
        df[c] = df[c].astype('category')
    df = df.sort_values(cat_cols+['IFIR_DAY']).rename(columns={'IFIR_DAY':'TIME_STEP'})
    for c in ['VOLUME','CUM_FAILED_QTY']:
        df[c] = df.groupby(cat_cols, group_keys=False)[c].ffill().fillna(df[c].median())
    df['LOCAL_TREND'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].diff().fillna(0)
    return df

# ---------------------------
# ✅ Ablation 1: NO LAGS
# ---------------------------
def add_lag_features(df):
    if abl == 1:
        return df
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    df = df.sort_values(cat_cols+['TIME_STEP'])
    for lag in [1,2,3]:
        df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].shift(lag)
        df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)[f'lag{lag}'].bfill()
    return df

def prepare_model_data(df):
    target = 'IFIR_RATE'
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    num_cols = ['VOLUME','CUM_FAILED_QTY','TIME_STEP','LOCAL_TREND']

    # ✅ Only add lags if NOT ablation 1
    if abl != 1:
        num_cols += ['lag1','lag2','lag3']

    for c in num_cols:
        if c not in df: df[c] = 0

    enc = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    X = enc.drop(columns=[target], errors='ignore')
    y = enc[target]
    return X, y, X.columns.tolist()

# ------------------------------------------------------------------------------
# ✅ ONE GLOBAL TRAINING — NO REPEAT
# ------------------------------------------------------------------------------
def train_global_model(X, y, df_raw):
    print("[INFO] Building training indices...")
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    groups = df_raw.groupby(cat_cols).groups
    train_idx = []

    for key, idx in groups.items():
        sub = df_raw.loc[idx].sort_values('TIME_STEP')
        split = min(round(tr*len(sub)), len(sub)-1)
        train_idx.extend(sub.index[:split])

    X_train = X.loc[train_idx]
    y_train = y.loc[train_idx]

    print(f"[INFO] Training {mdl.upper()} (once)")
    if mdl == 'xgb':
        cons = {f:1 if f in ['VOLUME','CUM_FAILED_QTY','TIME_STEP'] else 0 for f in X_train.columns}
        model = xgb.XGBRegressor(objective='reg:squarederror', monotone_constraints=cons, random_state=42, **params)
    elif mdl == 'lgb':
        model = lgb.LGBMRegressor(random_state=42, verbose=-1, force_col_wise=True, **params)
    else:
        model = CatBoostRegressor(random_state=42, verbose=0, **params)

    model.fit(X_train, y_train)
    print("[INFO] Training complete — model reused for all forecasts")
    return model

# ------------------------------------------------------------------------------
# ✅ Fixed: No lag access in Ablation 1
# ------------------------------------------------------------------------------
def prepare_batch_features(df, feature_names):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    enc = pd.get_dummies(df[cat_cols], columns=cat_cols, drop_first=True)
    enc = enc.reindex(columns=feature_names, fill_value=0)

    num_cols = ['VOLUME','CUM_FAILED_QTY','TIME_STEP','LOCAL_TREND']
    if abl != 1:
        num_cols += ['lag1','lag2','lag3']

    for c in num_cols:
        if c in feature_names and c in df:
            enc[c] = df[c].values
    return enc

# ------------------------------------------------------------------------------
# ✅ Fixed: No lag noise in Ablation 1/2
# ------------------------------------------------------------------------------
def walk_forward(X_tr, y_tr, X_fut, model):
    last = y_tr.iloc[-1]
    bias = y_tr.mean() - model.predict(X_tr).mean()

    use_lags = abl != 1
    l1 = X_tr['lag1'].iloc[-1] if use_lags else 0
    l2 = X_tr['lag2'].iloc[-1] if use_lags else 0
    l3 = X_tr['lag3'].iloc[-1] if use_lags else 0

    preds, trends = [], []

    for _, row in X_fut.iterrows():
        f = row.copy()

        # ✅ Only apply noise if NOT ablation 2 AND lags exist
        if use_lags and abl != 2:
            if not trends:
                noise = inf_cfg['base_noise']
            else:
                noise = min(inf_cfg['max_noise'], max(inf_cfg['min_noise'], np.std(trends)*2.5))
            f['lag1'] = l1 * (1 + np.random.uniform(-0.5*noise, 2*noise))
            f['lag2'] = l2 * (1 + np.random.uniform(-0.5*noise, 1.7*noise))
            f['lag3'] = l3 * (1 + np.random.uniform(-0.5*noise, 1.4*noise))

        pred = model.predict(f.values.reshape(1,-1))[0] + max(0, bias)
        pred = max(pred, last * inf_cfg['initial_growth']) if not preds else max(pred, preds[-1] * inf_cfg['min_decay'])
        preds.append(pred)

        if len(preds) > 1:
            trends.append(preds[-1] - preds[-2])
            if len(trends) > 5:
                trends.pop(0)

        if use_lags:
            l3, l2, l1 = l2, l1, pred

    return np.array(preds)

# ------------------------------------------------------------------------------
# Forecasting Loop
# ------------------------------------------------------------------------------
def forecast_all(df, model, feats):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    batches = df[cat_cols].drop_duplicates().values.tolist()
    out = []

    for b in tqdm(batches, desc="Forecasting"):
        bu, s, g, y, m = b
        sub = df[(df.BU==bu)&(df.SEGMENT2==s)&(df.GEO==g)&(df.YEAR==y)&(df.MONTH==m)].sort_values('TIME_STEP')
        if sub.empty: continue

        split = min(round(tr*len(sub)), len(sub)-1)
        train_df, test_df = sub.iloc[:split], sub.iloc[split:]

        Xtr = prepare_batch_features(train_df, feats)
        Xfut = prepare_batch_features(test_df, feats)

        pred = walk_forward(Xtr, train_df.IFIR_RATE, Xfut, model)
        test_df['PREDICTED_IFIR_RATE'] = pred
        train_df['PREDICTED_IFIR_RATE'] = np.nan
        out.append(pd.concat([train_df, test_df]))

    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

# ------------------------------------------------------------------------------
# Metrics Calculation
# ------------------------------------------------------------------------------
def calculate_metrics(y_true, y_pred):
    mask = (y_true.notna()) & (y_pred.notna())
    yt = y_true[mask].values
    yp = y_pred[mask].values

    mae = mean_absolute_error(yt, yp)
    mse = mean_squared_error(yt, yp)
    rmse = np.sqrt(mse)
    r2 = r2_score(yt, yp)

    eps = 1e-6
    yt_clipped = np.clip(np.abs(yt), eps, None)
    mape = np.mean(np.abs((yt - yp) / yt_clipped)) * 100
    smape = np.mean(2 * np.abs(yp - yt) / (np.abs(yt) + np.abs(yp) + eps)) * 100
    arpe = np.mean(((yp - yt) / yt_clipped) * 100)

    dy = yt[1:] - yt[:-1]
    dp = yp[1:] - yp[:-1]
    dir_acc = np.mean((dy * dp) >= 0) * 100

    res = yt - yp
    dw = durbin_watson(res)
    lb_p = acorr_ljungbox(res, lags=10, return_df=True)['lb_pvalue'].iloc[-1]
    adf_p = adfuller(res)[1]

    return {
        'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2,
        'MAPE_%': mape, 'SMAPE_%': smape, 'ARPE_%': arpe,
        'Directional_Acc_%': dir_acc,
        'Durbin_Watson': dw, 'Ljung_Box_p': lb_p, 'ADF_p': adf_p
    }

def save_output(res):
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 12,
        'figure.titlesize': 13
    })

    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    batches = res[cat_cols].drop_duplicates().values.tolist()

    for b in tqdm(batches, desc="Saving plots"):
        # ✅ FIX: convert all to string
        b_str = [str(x) for x in b]
        name = f"{mdl}_{b[0]}_{b[1]}_{b[2]}_{b[3]}_{b[4]}".replace('/','_').replace(' ','_')
        sub = res[(res.BU==b[0])&(res.SEGMENT2==b[1])&(res.GEO==b[2])&(res.YEAR==b[3])&(res.MONTH==b[4])].sort_values('TIME_STEP')
        if sub.empty: continue

        fig, ax1 = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
        # ✅ FIX: use b_str (all strings)
        fig.suptitle(f"{mdl.upper()} Ablation {abl} | {'-'.join(b_str)}", fontweight='bold')

        train = sub[sub.PREDICTED_IFIR_RATE.isna()]
        test = sub[sub.PREDICTED_IFIR_RATE.notna()]

        if not train.empty:
            ax1.plot(train.TIME_STEP, train.IFIR_RATE, 'bo-', label='Train', ms=6, lw=2)
            ax1.axvline(train.TIME_STEP.max(), c='gray', ls='--', lw=1.5, label='Train End')

        if not test.empty:
            ax1.plot(test.TIME_STEP, test.IFIR_RATE, 'gs-', label='Actual', ms=6, lw=2)
            ax1.plot(test.TIME_STEP, test.PREDICTED_IFIR_RATE, 'm.-', label='Predicted', ms=8, lw=2.5)

        ax1.grid(alpha=0.3)
        ax1.legend(loc='best', framealpha=0.95, shadow=True, fontsize=12)

        test_df = sub[sub.PREDICTED_IFIR_RATE.notna()].dropna(subset=['IFIR_RATE','PREDICTED_IFIR_RATE'])
        metrics_text = "No test data"
        if len(test_df) >= 2:
            yt = test_df.IFIR_RATE
            yp = test_df.PREDICTED_IFIR_RATE
            mae = mean_absolute_error(yt, yp)
            r2 = r2_score(yt, yp)
            metrics_text = f"MAE: {mae:.4f}\nR²: {r2:.4f}"

        ax1.text(0.98, 0.02, metrics_text, transform=ax1.transAxes,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.98),
                ha='right', va='bottom', fontsize=12)

        plt.savefig(os.path.join(plot_path, f"{name}.png"), dpi=300, bbox_inches='tight')
        plt.close()

    res.to_csv(csv_full, index=False)

# ------------------------------------------------------------------------------
# Print Metrics
# ------------------------------------------------------------------------------
def print_overall_metrics(res):
    test_df = res[res['PREDICTED_IFIR_RATE'].notna()]
    if test_df.empty:
        print("\nNo TEST data found")
        return

    met = calculate_metrics(test_df['IFIR_RATE'], test_df['PREDICTED_IFIR_RATE'])
    print("\n" + "="*80)
    print(f"             OVERALL TEST METRICS - {mdl.upper()} | Ablation {abl}")
    print("="*80)
    print(f"MAE                  : {met['MAE']:.6f}")
    print(f"MSE                  : {met['MSE']:.6f}")
    print(f"RMSE                 : {met['RMSE']:.6f}")
    print(f"R²                   : {met['R2']:.4f}")
    print(f"MAPE (%)             : {met['MAPE_%']:.2f}")
    print(f"SMAPE (%)            : {met['SMAPE_%']:.2f}")
    print(f"ARPE (%)             : {met['ARPE_%']:.2f}")
    print(f"Directional Acc (%)  : {met['Directional_Acc_%']:.2f}")
    print(f"Durbin_Watson        : {met['Durbin_Watson']:.3f}")
    print(f"Ljung-Box p-value    : {met['Ljung_Box_p']:.4f}")
    print(f"ADF p-value          : {met['ADF_p']:.4f}")
    print("="*80)

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------
def main():
    print("="*50)
    print(f"Ablation {abl} | {mdl.upper()} | tr={tr}")
    print("="*50)

    df = load_and_explore_data(config.TRAINING_DATA)
    df = preprocess_data(df)
    df = add_lag_features(df)
    X, y, feats = prepare_model_data(df)

    model = train_global_model(X, y, df)
    res = forecast_all(df, model, feats)
    save_output(res)
    print_overall_metrics(res)

    print(f"\n✅ DONE")
    print(f"CSV: {csv_full}")
    print(f"Plots: {plot_path}")

if __name__ == "__main__":
    main()