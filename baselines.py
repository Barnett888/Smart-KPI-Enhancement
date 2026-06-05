import argparse
import json
import logging
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping
import pytorch_forecasting as pf
from pytorch_forecasting import DeepAR, TemporalFusionTransformer, TiDEModel, TimeSeriesDataSet
from pytorch_forecasting.metrics import MultivariateNormalDistributionLoss, QuantileLoss, MAE
from pytorch_forecasting.data.encoders import GroupNormalizer
import optuna
from tqdm import tqdm
from sklearn.metrics import mean_absolute_error, r2_score

import config
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

torch.set_float32_matmul_precision('medium')
warnings.filterwarnings("ignore")
logging.getLogger("lightning").setLevel(logging.ERROR)
pl.seed_everything(42)

CAT = ["BU", "SEGMENT2", "GEO", "YEAR", "MONTH"]
TAR = "IFIR_RATE"
H = 30
ENC = 90
BATCH = 1

def load_data():
    df = pd.read_csv(config.TRAINING_DATA, keep_default_na=False, na_values=["<NA>"])
    df = df.replace(r'^\s+|\s+$', '', regex=True).replace(r'[^\x00-\x7F]', '', regex=True)
    for c in CAT:
        df[c] = df[c].astype(str)
    df['IFIR_DAY'] = pd.to_datetime(df['IFIR_DAY'], format='mixed', errors='coerce')
    df = df.dropna(subset=['IFIR_DAY']).sort_values('IFIR_DAY').reset_index(drop=True)
    u = sorted(df['IFIR_DAY'].unique())
    df['NEW_TIME_INDEX'] = df['IFIR_DAY'].map({d:i for i,d in enumerate(u)})
    df['TIME_STEP'] = df['NEW_TIME_INDEX']
    cut = pd.to_datetime('2024-12-31')
    df['DATASET'] = df['IFIR_DAY'].apply(lambda x: 'TRAIN' if x <= cut else 'VALIDATION')
    return df

def make_datasets(df, model_type="deepar"):
    train_df = df[df.DATASET == "TRAIN"]
    add_relative = False if model_type == "tide" else True

    params = dict(
        time_idx='NEW_TIME_INDEX', target=TAR, group_ids=CAT,
        static_categoricals=CAT, static_reals=["VOLUME", "CUM_FAILED_QTY"],
        time_varying_unknown_reals=[TAR], max_encoder_length=ENC, max_prediction_length=H,
        target_normalizer=GroupNormalizer(groups=CAT), add_relative_time_idx=add_relative,
        add_target_scales=True, add_encoder_length=True, allow_missing_timesteps=True
    )
    train = TimeSeriesDataSet(train_df, **params)
    val = TimeSeriesDataSet.from_dataset(train, df, predict=True)
    return train, val

def tune_deepar(train, val):
    best_loss = None
    pbar = tqdm(total=3, desc="Tuning DeepAR", dynamic_ncols=True)
    def obj(t):
        nonlocal best_loss
        m = DeepAR.from_dataset(
            train, learning_rate=t.suggest_float('lr', 1e-4, 1e-2, log=True),
            hidden_size=16, rnn_layers=1
        )
        trainer = pl.Trainer(max_epochs=3, enable_progress_bar=False, accelerator='gpu', devices=1, logger=False)
        trainer.fit(m, train.to_dataloader(batch_size=BATCH, train=True), val.to_dataloader(batch_size=BATCH, train=False))
        loss = trainer.callback_metrics['val_loss'].item()
        if best_loss is None or loss < best_loss: best_loss = loss
        pbar.update(1)
        return loss
    study = optuna.create_study(direction='minimize')
    study.optimize(obj, n_trials=3, show_progress_bar=False)
    pbar.close()
    res = study.best_params | {"hidden_size":16, "rnn_layers":1}
    with open(config.MODELS/'best_deepar.json','w') as f: json.dump(res,f)
    return res

def tune_tft(train, val):
    best_loss = None
    pbar = tqdm(total=3, desc="Tuning TFT", dynamic_ncols=True)
    def obj(t):
        nonlocal best_loss
        m = TemporalFusionTransformer.from_dataset(
            train, learning_rate=t.suggest_float('lr',1e-4,1e-2,log=True),
            hidden_size=16, attention_head_size=1
        )
        trainer = pl.Trainer(max_epochs=3, enable_progress_bar=False, accelerator='gpu', devices=1, logger=False)
        trainer.fit(m, train.to_dataloader(batch_size=BATCH, train=True), val.to_dataloader(batch_size=BATCH, train=False))
        loss = trainer.callback_metrics['val_loss'].item()
        if best_loss is None or loss < best_loss: best_loss = loss
        pbar.update(1)
        return loss
    study = optuna.create_study(direction='minimize')
    study.optimize(obj, n_trials=3, show_progress_bar=False)
    pbar.close()
    res = study.best_params | {"hidden_size":16, "attention_head_size":1}
    with open(config.MODELS/'best_tft.json','w') as f: json.dump(res,f)
    return res

def tune_tide(train, val):
    best_loss = None
    pbar = tqdm(total=3, desc="Tuning TiDE", dynamic_ncols=True)
    def obj(t):
        nonlocal best_loss
        m = TiDEModel.from_dataset(
            train,
            learning_rate=t.suggest_float('lr', 1e-4, 1e-2, log=True),
            hidden_size=16,
            loss=MAE()
        )
        trainer = pl.Trainer(max_epochs=3, enable_progress_bar=False, accelerator='gpu', devices=1, logger=False)
        trainer.fit(m, train.to_dataloader(batch_size=BATCH, train=True), val.to_dataloader(batch_size=BATCH, train=False))
        loss = trainer.callback_metrics['val_loss'].item()
        if best_loss is None or loss < best_loss: best_loss = loss
        pbar.update(1)
        return loss
    study = optuna.create_study(direction='minimize')
    study.optimize(obj, n_trials=3, show_progress_bar=False)
    pbar.close()
    res = study.best_params | {"hidden_size":16}
    with open(config.MODELS/'best_tide.json','w') as f: json.dump(res,f)
    return res

def train_model(model_type, train, val, params):
    params["learning_rate"] = params.pop("lr")

    if model_type == "deepar":
        model = DeepAR.from_dataset(train, **params, loss=MultivariateNormalDistributionLoss())
    elif model_type == "tft":
        model = TemporalFusionTransformer.from_dataset(train,**params, loss=QuantileLoss())
    elif model_type == "tide":
        model = TiDEModel.from_dataset(train,**params, loss=MAE())
    else:
        raise ValueError("Invalid model")

    pbar = tqdm(total=1, desc=f"Training {model_type.upper()}", dynamic_ncols=True)
    trainer = pl.Trainer(max_epochs=5, accelerator='gpu', devices=1, enable_progress_bar=False,
                         logger=False, callbacks=[EarlyStopping(monitor='val_loss', patience=3)])
    trainer.fit(model, train.to_dataloader(batch_size=BATCH, train=True), val.to_dataloader(batch_size=BATCH, train=False))
    pbar.update(1)
    pbar.close()
    return model

def predict_and_save(mdl, model, df, tr):
    _, val_ds = make_datasets(df, model_type=mdl)
    val_loader = val_ds.to_dataloader(batch_size=BATCH, train=False)

    pbar = tqdm(total=1, desc="Forecasting", dynamic_ncols=True)
    pred = model.predict(val_loader, return_y=True, return_index=True)
    pbar.update(1)
    pbar.close()

    y_hat = pred.output.numpy().reshape(-1)
    out = []
    groups = df[CAT].drop_duplicates()

    pbar_build = tqdm(total=len(groups), desc="Building results", dynamic_ncols=True)
    for _, key in groups.iterrows():
        bu, seg2, geo, yr, mo = key
        mask = (df.BU == bu) & (df.SEGMENT2 == seg2) & (df.GEO == geo) & (df.YEAR == yr) & (df.MONTH == mo)
        g = df[mask].sort_values('TIME_STEP').copy()
        n = len(g)
        tl = max(1, min(round(tr * n), n - H))
        test_length = min(H, n - tl)

        g['DATA_TYPE'] = 'TRAIN'
        g.loc[tl:, 'DATA_TYPE'] = 'TEST'
        g['PREDICTED_IFIR_RATE'] = np.nan

        if test_length > 0 and len(y_hat) >= test_length:
            g.iloc[tl:tl+test_length, g.columns.get_loc('PREDICTED_IFIR_RATE')] = y_hat[:test_length]
            y_hat = y_hat[test_length:]
        
        out.append(g)
        pbar_build.update(1)
    pbar_build.close()

    res = pd.concat(out, ignore_index=True)
    eps = 1e-9
    res['RELATIVE_PERCENTAGE_ERROR'] = ((res.PREDICTED_IFIR_RATE - res.IFIR_RATE) / (res.IFIR_RATE + eps)) * 100
    r = str(tr).replace('.', '_')
    csv_path = config.RESULTS / f'{mdl.upper()}_forecasts_ratio_{r}.csv'
    res.to_csv(csv_path, index=False)
    return res

def get_safe_filename(parts):
    return "_".join(str(x) for x in parts).replace("/","_").replace("\\","_")

def plot_all(res, mdl, tr, plot_dir):
    plot_dir.mkdir(exist_ok=True)
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    batches = res[cat_cols].drop_duplicates().values.tolist()

    for batch in tqdm(batches, desc="Plotting"):
        s = [str(x) for x in batch]
        current_df = res[(res.BU==batch[0])&(res.SEGMENT2==batch[1])&(res.GEO==batch[2])&(res.YEAR==batch[3])&(res.MONTH==batch[4])].sort_values('TIME_STEP')
        if current_df.empty:
            continue

        fig, (ax1, ax2) = plt.subplots(2,1,figsize=(14,10),gridspec_kw={'height_ratios':[2,1]})
        fig.suptitle(f"{mdl.upper()} Forecast | {'-'.join(s)}", fontsize=16)

        train = current_df[current_df.DATA_TYPE=='TRAIN']
        if not train.empty:
            ax1.plot(train.TIME_STEP, train.IFIR_RATE, 'bo-', label='Train', ms=4)
            ax1.axvline(train.TIME_STEP.max(), c='gray', ls=':', label='Train End')

        test = current_df[current_df.DATA_TYPE=='TEST']
        if not test.empty:
            ax1.plot(test.TIME_STEP, test.IFIR_RATE, 'gs-', label='Actual Test', ms=4)

        pred = current_df[current_df.PREDICTED_IFIR_RATE.notna()]
        if not pred.empty:
            ax1.plot(pred.TIME_STEP, pred.PREDICTED_IFIR_RATE, 'm.-', label='Pred/Forecast', ms=6)

        ax1.set_ylabel('IFIR Rate')
        ax1.grid(alpha=0.3)
        ax1.legend()

        metrics = "No test data"
        test_df = current_df[current_df.DATA_TYPE=='TEST'].dropna(subset=['IFIR_RATE','PREDICTED_IFIR_RATE'])
        if len(test_df)>=2:
            yt, yp = test_df.IFIR_RATE, test_df.PREDICTED_IFIR_RATE
            rpe = ((yp - yt) / yt) * 100
            avg_rpe = rpe.mean()
            mae = mean_absolute_error(yt, yp)
            r2 = r2_score(yt, yp)
            ax2.plot(test_df.TIME_STEP, rpe, 'b.-', label='Relative % Error', lw=2)
            ax2.axhline(avg_rpe, c='red', ls='--', label=f'Avg RPE: {avg_rpe:.2f}%')
            ax2.axhline(0, c='k', ls='-', alpha=0.3)
            metrics = f"MAE: {mae:.6f}\nR²: {r2:.2%}\nAvg RPE: {avg_rpe:.2f}%"

        ax2.set_xlabel('Time Stamp')
        ax2.set_ylabel('Relative % Error')
        ax2.grid(alpha=0.3)
        ax2.legend()
        ax1.text(0.98, 0.02, metrics, transform=ax1.transAxes, bbox=dict(facecolor='white',alpha=0.9), ha='right')

        fname = get_safe_filename(s) + ".png"
        plt.tight_layout()
        plt.savefig(plot_dir / fname, dpi=300, bbox_inches='tight')
        plt.close()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('-mdl', required=True, choices=['deepar','tft','tide'])
    p.add_argument('-tr', type=float, default=0.8)
    a = p.parse_args()

    df = load_data()
    train_ds, val_ds = make_datasets(df, model_type=a.mdl)

    if a.mdl == 'deepar':
        params = tune_deepar(train_ds, val_ds)
    elif a.mdl == 'tft':
        params = tune_tft(train_ds, val_ds)
    elif a.mdl == 'tide':
        params = tune_tide(train_ds, val_ds)

    model = train_model(a.mdl, train_ds, val_ds, params)
    res = predict_and_save(mdl=a.mdl, model=model, df=df, tr=a.tr)

    plot_dir = config.VISUALIZATIONS / f'{a.mdl.upper()}_ratio_{str(a.tr).replace(".", "_")}'
    plot_all(res, a.mdl, a.tr, plot_dir)

if __name__ == '__main__':
    main()