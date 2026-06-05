import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
import config
import warnings
warnings.filterwarnings('ignore')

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

def main():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('-mdl', required=True, choices=['xgb', 'lgb', 'catb', 'deepar', 'tft', 'tide'])
    parser.add_argument('-tr', type=float, default=0.8)
    args = parser.parse_args()

    ratio_str = str(args.tr).replace('.', '_')
    
    name_map = {
        'xgb': 'XGBoost',
        'lgb': 'LGB',
        'catb': 'CAT',
        'deepar': 'DEEPAR',
        'tft': 'TFT',
        'tide': 'TIDE'
    }
    prefix = name_map[args.mdl]
    csv_path = config.RESULTS / f"{prefix}_forecasts_ratio_{ratio_str}.csv"

    if not csv_path.exists():
        print(f"File not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    test_df = df[df['DATA_TYPE'] == 'TEST']

    if test_df.empty:
        print("No TEST data (train_ratio=1.0)")
        return

    met = calculate_metrics(test_df['IFIR_RATE'], test_df['PREDICTED_IFIR_RATE'])

    print("=" * 80)
    print(f"             OVERALL TEST METRICS - {prefix.upper()}")
    print("=" * 80)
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
    print("=" * 80)

if __name__ == '__main__':
    main()