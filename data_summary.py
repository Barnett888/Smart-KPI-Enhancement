import argparse
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--file', required=True)
    parser.add_argument('-tr', '--train_ratio', type=float, default=1.0)
    args = parser.parse_args()

    os.makedirs('plots', exist_ok=True)
    df = load_and_explore_data(args.file)
    df = preprocess_data(df)

    plot_vars = ['BU', 'SEGMENT2', 'GEO', 'YEAR', 'MONTH', 'TIME_STEP']
    var_labels = ['BU', 'SEGMENT2', 'GEO', 'YEAR', 'MONTH', 'IFIR_Day']
    unique_counts = [df[c].nunique() for c in plot_vars]

    plt.rcParams.update({'font.size': 8})
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E', '#577590']

    fig, ax = plt.subplots(figsize=(3.0, 2.2))
    bars = ax.bar(var_labels, unique_counts, color=colors, edgecolor='black', linewidth=0.7)

    for bar, val in zip(bars, unique_counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.15,
                f'{val}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_ylim(0, 135)
    plt.xticks(rotation=90, fontsize=8)
    ax.tick_params(axis='y', labelsize=8)
    ax.grid(axis='y', linestyle='--', alpha=0.3)
    plt.tight_layout(pad=0.2)
    plt.savefig('plots/categorical_unique_counts.png', dpi=300, bbox_inches='tight')
    plt.close()

    cat_cols = ['BU','SEGMENT2','GEO','YEAR','MONTH']
    bu, seg, geo, yr, mo = [df[c].nunique() for c in cat_cols]
    total_ts = df.groupby(cat_cols, observed=True).ngroups
    total_points = len(df)
    t_min, t_max = df['TIME_STEP'].min(), df['TIME_STEP'].max()

    train_total = test_total = 0
    tr = args.train_ratio
    for _, g in df.groupby(cat_cols, observed=True):
        n = len(g.sort_values('TIME_STEP'))
        if tr >= 1.0:
            tl, tel = n, 0
        else:
            tl = min(round(tr*n), n-1)
            tel = n - tl
        train_total += tl
        test_total += tel

    print("=" * 75)
    print("              DATA SUMMARY - ACADEMIC GRADE REPORT")
    print("=" * 75)
    print(f"BU                : {bu}")
    print(f"SEGMENT2          : {seg}")
    print(f"GEO               : {geo}")
    print(f"YEAR              : {yr}")
    print(f"MONTH             : {mo}")
    print(f"IFIR_Day Range    : {t_min} ~ {t_max}")
    print(f"Theoretical Combos: {bu * seg * geo * yr * mo}")
    print(f"Actual Time Series: {total_ts}")
    print(f"Total Data Points : {total_points}")
    print(f"Train Ratio       : {tr:.1%}")
    print(f"Training Points   : {train_total}")
    print(f"Testing Points    : {test_total}")
    print("=" * 75)
    print("Plot saved to: plots/categorical_unique_counts.png")

if __name__ == '__main__':
    main()