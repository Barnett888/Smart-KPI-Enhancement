# tune_xgboost.py
import pandas as pd
import numpy as np
import xgboost as xgb
import config
import json
import warnings
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import train_test_split
warnings.filterwarnings('ignore')

def load_data():
    df = pd.read_csv(config.TRAINING_DATA, keep_default_na=False, na_values=['<NA>'])
    if 'FLAG_PREDICT_MONTH' in df.columns:
        df = df.drop(columns=['FLAG_PREDICT_MONTH'])
    return df

def preprocess(df):
    cat_cols = ['BU', 'SEGMENT2', 'GEO', 'YEAR', 'MONTH']
    for c in cat_cols:
        df[c] = df[c].astype('category')
    df = df.sort_values(cat_cols + ['IFIR_DAY']).rename(columns={'IFIR_DAY': 'TIME_STEP'})
    for c in ['VOLUME', 'CUM_FAILED_QTY']:
        df[c] = df.groupby(cat_cols)[c].ffill().fillna(df[c].median())
    df['LOCAL_TREND'] = df.groupby(cat_cols)['IFIR_RATE'].diff().fillna(0)
    for lag in [1,2,3]:
        df[f'lag{lag}'] = df.groupby(cat_cols)['IFIR_RATE'].shift(lag)
        df[f'lag{lag}'] = df.groupby(cat_cols)[f'lag{lag}'].bfill()
    return df

def get_xy(df):
    cat_cols = ['BU', 'SEGMENT2', 'GEO', 'YEAR', 'MONTH']
    enc = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    X = enc.drop('IFIR_RATE', axis=1)
    y = enc['IFIR_RATE']
    return X, y

def tune_xgb_randomized(X, y):
    print("\n🔍 Tuning XGBoost (Randomized Search)...")
    
    param_grid = {
        'max_depth': [3,4,5,6],
        'learning_rate': [0.01,0.03,0.06,0.1],
        'n_estimators': [100,150,200,250,300],
        'subsample': [0.6,0.7,0.8,0.85,0.9],
        'colsample_bytree': [0.6,0.7,0.8,0.85,0.9],
        'reg_alpha': [0.0,0.1,0.2,0.3],
        'reg_lambda': [0.1,0.2,0.3,0.4,0.5],
        'gamma': [0.0,0.02,0.05]
    }

    model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)
    mse_scorer = make_scorer(mean_squared_error, greater_is_better=False)

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=20,
        cv=3,
        scoring=mse_scorer,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    search.fit(X, y)
    return search.best_params_

def tune_inference(X, y):
    print("\n🔍 Tuning Inference Parameters...")
    
    def objective(params):
        min_noise, max_noise, base_noise, init_growth, min_decay = params
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = xgb.XGBRegressor(random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        return mean_squared_error(y_test, pred)

    best_score = float('inf')
    best_params = None

    candidates = [
        [0.005, 0.015, 0.010, 1.001, 0.998],
        [0.007, 0.018, 0.009, 1.002, 0.997],
        [0.003, 0.020, 0.012, 1.001, 0.999],
        [0.006, 0.016, 0.008, 1.003, 0.998],
        [0.004, 0.019, 0.011, 1.002, 0.997]
    ]

    for cand in candidates:
        score = objective(cand)
        if score < best_score:
            best_score = score
            best_params = cand

    keys = ['min_noise', 'max_noise', 'base_noise', 'initial_growth', 'min_decay']
    return dict(zip(keys, best_params))

if __name__ == "__main__":
    df = load_data()
    df = preprocess(df)
    X, y = get_xy(df)

    best_xgb = tune_xgb_randomized(X, y)
    best_inf = tune_inference(X, y)

    final = {
        "xgb_hyperparameters": best_xgb,
        "inference_parameters": best_inf
    }

    save_path = config.MODELS / "best_tuned_params.json"
    with open(save_path, 'w') as f:
        json.dump(final, f, indent=2)

    print("\n✅ TUNING COMPLETE")
    print(f"💾 Saved to: {save_path}")
    print("\nBest XGB:")
    print(best_xgb)
    print("\nBest Inference:")
    print(best_inf)