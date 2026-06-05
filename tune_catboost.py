import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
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
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    for c in cat_cols:
        df[c] = df[c].astype('category')
    df = df.sort_values(cat_cols + ['IFIR_DAY']).rename(columns={'IFIR_DAY':'TIME_STEP'})
    for c in ['VOLUME','CUM_FAILED_QTY']:
        df[c] = df.groupby(cat_cols, group_keys=False)[c].ffill().fillna(df[c].median())
    df['LOCAL_TREND'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].diff().fillna(0)
    for lag in [1,2,3]:
        df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)['IFIR_RATE'].shift(lag)
        df[f'lag{lag}'] = df.groupby(cat_cols, group_keys=False)[f'lag{lag}'].bfill()
    return df

def get_xy(df):
    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    num_cols = ['VOLUME','CUM_FAILED_QTY','TIME_STEP','LOCAL_TREND','lag1','lag2','lag3']
    for c in num_cols:
        if c not in df:
            df[c] = 0
    enc = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)
    X = enc.drop('IFIR_RATE', axis=1)
    y = enc['IFIR_RATE']
    return X, y

def tune_cat_randomized(X, y):
    print("\nTuning CatBoost...")
    param_grid = {
        'max_depth': [3,4,5,6],
        'learning_rate': [0.01,0.03,0.06,0.1],
        'n_estimators': [100,150,200],
        'subsample': [0.7,0.8,0.85,0.9],
        'colsample_bylevel': [0.7,0.8,0.85,0.9],
        'l2_leaf_reg': [0.1,0.5,1.0,3.0],
        'random_strength': [0.0,0.5,1.0]
    }
    model = CatBoostRegressor(
        objective='RMSE',
        random_state=42,
        verbose=0
    )
    mse_scorer = make_scorer(mean_squared_error, greater_is_better=False)
    search = RandomizedSearchCV(
        estimator=model, param_distributions=param_grid, n_iter=15, cv=2,
        scoring=mse_scorer, n_jobs=1, random_state=42, verbose=1
    )
    search.fit(X, y)
    return search.best_params_

def tune_inference(X, y):
    def objective(params):
        min_noise, max_noise, base_noise, init_growth, min_decay = params
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = CatBoostRegressor(random_state=42, verbose=0)
        model.fit(X_train, y_train)
        return mean_squared_error(y_test, model.predict(X_test))
    best, best_par = float('inf'), None
    candidates = [[0.005,0.015,0.010,1.001,0.998],[0.007,0.018,0.009,1.002,0.997]]
    for cand in candidates:
        score = objective(cand)
        if score < best:
            best, best_par = score, cand
    return dict(zip(['min_noise','max_noise','base_noise','initial_growth','min_decay'], best_par))

if __name__ == "__main__":
    df = load_data()
    df = preprocess(df)
    X, y = get_xy(df)
    best_cat = tune_cat_randomized(X, y)
    best_inf = tune_inference(X, y)
    final = {"cat_hyperparameters": best_cat, "inference_parameters": best_inf}
    path = config.MODELS / "best_tuned_params_cat.json"
    with open(path, 'w') as f:
        json.dump(final, f, indent=2)
    print("\n✅ Tuning done")