import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score
import lightgbm as lgb
from tqdm import tqdm
import config
import json
import warnings

warnings.filterwarnings('ignore')
plt.style.use('default')

with open(config.MODELS / "best_tuned_params_lgb.json") as f:
    TUNED = json.load(f)
LGB_PARAMS = TUNED["lgb_hyperparameters"]
INF = TUNED["inference_parameters"]

def load_and_explore_data(file_path):
    df = pd.read_csv(file_path, keep_default_na=False, na_values=['<NA>'])
    required = ['BU','SEGMENT2','GEO','YEAR','MONTH','IFIR_DAY','IFIR_RATE']
    missing = [c for c in required if c not in df.columns]
    if missing: raise ValueError(f"Missing columns: {missing}")
    if 'FLAG_PREDICT_MONTH' in df: df = df.drop(columns=['FLAG_PREDICT_MONTH'])
    return df

def preprocess_data(df):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    for c in cat_cols: df[c] = df[c].astype('category')
    df = df.sort_values(cat_cols + ['IFIR_DAY']).rename(columns={'IFIR_DAY':'TIME_STEP'})
    for c in ['VOLUME','CUM_FAILED_QTY']:
        df[c] = df.groupby(cat_cols, group_keys=False)[c].ffill().fillna(df[c].median())
    df['LOCAL_TREND'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].diff().fillna(0)
    return df

def add_lag_features(df):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    df = df.sort_values(cat_cols + ['TIME_STEP'])
    for lag in [1,2,3]:
        df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].shift(lag)
        df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)[f'lag{lag}'].bfill()
    return df

def prepare_model_data(df):
    target = 'IFIR_RATE'
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    num_cols = ['VOLUME','CUM_FAILED_QTY','TIME_STEP','LOCAL_TREND','lag1','lag2','lag3']
    for c in num_cols:
        if c not in df: df[c] = 0
    enc = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    X = enc.drop(columns=[target], errors='ignore')
    y = enc[target]
    return X, y, enc, X.columns.tolist()

def train_lightgbm_model(X, y, df_enc, df, features, train_ratio=0.8):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    batches = df.groupby(cat_cols).groups
    train_idx, test_idx = [], []
    batch_train_len = {}

    for batch, idx in batches.items():
        bd = df_enc.loc[idx].sort_values('TIME_STEP')
        total = len(bd)
        split = min(round(train_ratio * total), total - 1)
        batch_train_len[batch] = split
        train_idx.extend(bd.index[:split])
        test_idx.extend(bd.index[split:])

    X_train, y_train = X.loc[train_idx], y.loc[train_idx]

    model = lgb.LGBMRegressor(
        objective='regression',
        random_state=42,
        verbose=-1,
        force_col_wise=True,
        **LGB_PARAMS
    )
    model.fit(X_train, y_train)
    imp = pd.DataFrame({'Feature':X_train.columns, 'Importance':model.feature_importances_})
    return model, X_train, None, y_train, None, imp, batch_train_len, df[cat_cols]

def walk_forward_prediction(X_train, y_train, X_future, model):
    last_val = y_train.iloc[-1]
    train_bias = y_train.mean() - model.predict(X_train).mean()
    l1 = X_train.loc[X_train.index[-1], 'lag1'] if 'lag1' in X_train else last_val
    l2 = X_train.loc[X_train.index[-1], 'lag2'] if 'lag2' in X_train else l1
    l3 = X_train.loc[X_train.index[-1], 'lag3'] if 'lag3' in X_train else l2

    preds, trends = [], []
    for _, row in X_future.iterrows():
        f = row.copy()
        if not trends:
            noise = INF['base_noise']
        else:
            noise = min(INF['max_noise'], max(INF['min_noise'], np.std(trends) * 2.5))

        f['lag1'] = l1 * (1 + np.random.uniform(-noise*0.5, noise*2.0))
        f['lag2'] = l2 * (1 + np.random.uniform(-noise*0.5, noise*1.7))
        f['lag3'] = l3 * (1 + np.random.uniform(-noise*0.5, noise*1.4))

        pred = model.predict(f.values.reshape(1,-1))[0] + max(0, train_bias)
        if not preds:
            pred = max(pred, last_val * INF['initial_growth'])
        else:
            pred = max(pred, preds[-1] * INF['min_decay'])

        preds.append(pred)
        if len(preds) > 1:
            trends.append(preds[-1] - preds[-2])
            if len(trends) > 5: trends.pop(0)
        l3, l2, l1 = l2, l1, pred
    return np.array(preds)

def prepare_batch_features(batch_data, encoded_features):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    enc = pd.get_dummies(batch_data[cat_cols], columns=cat_cols, drop_first=True)
    enc = enc.reindex(columns=encoded_features, fill_value=0)
    num_cols = ['VOLUME','CUM_FAILED_QTY','TIME_STEP','LOCAL_TREND','lag1','lag2','lag3']
    for c in num_cols:
        if c in encoded_features and c in batch_data:
            enc[c] = batch_data[c].values
    return enc

def generate_continuous_forecasts(df, model, enc_features, batch_len, batch_info, train_ratio=0.8, max_step=120):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    batches = df[cat_cols].drop_duplicates().values.tolist()
    all_res = []

    for batch in tqdm(batches, desc="Forecasting Batches"):
        bu, seg, geo, yr, mo = batch
        bd = df[(df.BU==bu)&(df.SEGMENT2==seg)&(df.GEO==geo)&(df.YEAR==yr)&(df.MONTH==mo)].sort_values('TIME_STEP')
        if bd.empty: continue

        max_actual = bd.TIME_STEP.max()
        total = len(bd)
        train_l = min(round(train_ratio*total), total-1)
        train = bd[bd.TIME_STEP <= train_l].copy()
        test = bd[bd.TIME_STEP > train_l].copy()

        fc_steps = list(range(max_actual+1, max_step+1))
        fc_df = pd.DataFrame()
        if fc_steps:
            fc_df = pd.DataFrame({
                'BU':bu,'SEGMENT2':seg,'GEO':geo,'YEAR':yr,'MONTH':mo,
                'TIME_STEP':fc_steps,'IFIR_RATE':np.nan
            })
            for c in ['VOLUME','CUM_FAILED_QTY','LOCAL_TREND']:
                if c in bd: fc_df[c] = bd[c].iloc[-1]

        future = pd.concat([test, fc_df], ignore_index=True)
        X_tr = prepare_batch_features(train, enc_features)
        X_fut = prepare_batch_features(future, enc_features)
        preds = walk_forward_prediction(X_tr, train.IFIR_RATE, X_fut, model)
        future['PREDICTED_IFIR_RATE'] = preds

        train['DATA_TYPE'] = 'TRAIN'
        train['PREDICTED_IFIR_RATE'] = np.nan
        future['DATA_TYPE'] = 'FORECAST'
        if train_ratio < 1 and not test.empty:
            future.loc[future.TIME_STEP <= max_actual, 'DATA_TYPE'] = 'TEST'

        for c in ['MAE','MSE','RELATIVE_PERCENTAGE_ERROR']:
            train[c] = np.nan
            future[c] = np.nan

        if train_ratio < 1:
            mask = future.DATA_TYPE == 'TEST'
            eps = 1e-9
            future.loc[mask, 'MAE'] = (future.PREDICTED_IFIR_RATE - future.IFIR_RATE).abs()
            future.loc[mask, 'MSE'] = (future.PREDICTED_IFIR_RATE - future.IFIR_RATE) **2
            future.loc[mask, 'RELATIVE_PERCENTAGE_ERROR'] = ((future.PREDICTED_IFIR_RATE - future.IFIR_RATE) / (future.IFIR_RATE + eps)) * 100

        comb = pd.concat([train, future], ignore_index=True)
        if not comb.empty: all_res.append(comb)

    return pd.concat(all_res, ignore_index=True) if all_res else pd.DataFrame()

def get_safe_filename(batch_str):
    bu, seg, geo, yr, mo = batch_str
    return f"LGB_{bu}_{seg}_{geo}_{yr}_{mo}".replace('/','_').replace('\\','_').replace(' ','_')

def visualize_continuous_forecasts(res, train_ratio, plot_dir):
    plot_dir.mkdir(exist_ok=True)
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    batches = res[cat_cols].drop_duplicates().values.tolist()

    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 12,     
        'figure.titlesize': 13
    })

    for batch in tqdm(batches, desc="Generating Plots"):
        s = [str(x) for x in batch]
        df = res[(res.BU==batch[0])&(res.SEGMENT2==batch[1])&(res.GEO==batch[2])&(res.YEAR==batch[3])&(res.MONTH==batch[4])].sort_values('TIME_STEP')
        if df.empty or (train_ratio==1 and not (df.DATA_TYPE=='FORECAST').any()): continue

        fig, ax1 = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
        fig.suptitle(f"LGB Forecast | {'-'.join(s)}", fontweight='bold')

        train = df[df.DATA_TYPE=='TRAIN']
        test = df[df.DATA_TYPE=='TEST'] if train_ratio < 1 else pd.DataFrame()
        pred = df[df.PREDICTED_IFIR_RATE.notna()]

        if not train.empty:
            ax1.plot(train.TIME_STEP, train.IFIR_RATE, 'bo-', label='Train', ms=6, lw=2)
            ax1.axvline(train.TIME_STEP.max(), c='gray', ls='--', lw=1.5, label='Train End')

        if not test.empty:
            ax1.plot(test.TIME_STEP, test.IFIR_RATE, 'gs-', label='Actual Test', ms=6, lw=2)

        if not pred.empty:
            ax1.plot(pred.TIME_STEP, pred.PREDICTED_IFIR_RATE, 'm.-', label='Pred/Forecast', ms=8, lw=2.5)

        ax1.grid(alpha=0.3)
        
        ax1.legend(loc='best', framealpha=0.95, shadow=True, fontsize=12)

        metrics = "No test data"
        if train_ratio < 1 and not test.empty:
            test_df = test.dropna(subset=['IFIR_RATE','PREDICTED_IFIR_RATE'])
            if len(test_df)>=2:
                yt, yp = test_df.IFIR_RATE, test_df.PREDICTED_IFIR_RATE
                mae = mean_absolute_error(yt, yp)
                r2 = r2_score(yt, yp)
                avg_rpe = (((yp - yt) / yt) * 100).mean()
                metrics = f"MAE: {mae:.6f}\nR²: {r2:.2%}\nAvg RPE: {avg_rpe:.2f}%"

        ax1.text(0.98, 0.02, metrics, transform=ax1.transAxes,
                bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.98),
                ha='right', va='bottom', fontsize=12)  # BIG FONT

        fname = get_safe_filename(s) + ".png"
        plt.savefig(plot_dir/fname, dpi=300, bbox_inches='tight')
        plt.close()

def main(train_ratio=0.8, max_step=120):
    print("="*50)
    print("LightGBM Forecasting Pipeline")
    print("✅ Final ACM Plot Version")
    print("="*50)

    ratio_str = str(train_ratio).replace('.','_')
    PLOT_DIR = config.VISUALIZATIONS / f"LGB_ratio_{ratio_str}"
    CSV_OUT = config.RESULTS / f"LGB_forecasts_ratio_{ratio_str}.csv"
    PLOT_DIR.mkdir(exist_ok=True)

    df = load_and_explore_data(config.TRAINING_DATA)
    df = preprocess_data(df)
    df = add_lag_features(df)
    X, y, enc, feats = prepare_model_data(df)
    model, Xtr, _, ytr, _, imp, blen, binfo = train_lightgbm_model(X,y,enc,df,feats,train_ratio)

    # Feature Importance
    plt.rcParams.update({'font.size': 10})
    plt.figure(figsize=(10,6))
    imp.sort_values('Importance').tail(15).set_index('Feature').plot(kind='barh', color='skyblue')
    plt.title('LightGBM Feature Importance', fontweight='bold')
    plt.tight_layout()
    plt.savefig(PLOT_DIR/"LGB_feature_importance.png", dpi=300)
    plt.close()

    res = generate_continuous_forecasts(df,model,feats,blen,binfo,train_ratio,max_step)
    if not res.empty:
        res.to_csv(CSV_OUT, index=False)
        visualize_continuous_forecasts(res, train_ratio, PLOT_DIR)

    print("\n✅ Pipeline Completed")
    return model, res

if __name__ == "__main__":
    #model, res = main(train_ratio=0.8)
    model, res = main(train_ratio=0.05)