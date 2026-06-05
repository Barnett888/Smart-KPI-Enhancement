import warnings
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import config

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.style.use('default')
warnings.filterwarnings("ignore")

PLOT_DIR = config.ROOT / "plots" / "historical"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
INPUT_PATH = config.TRAINING_DATA
CAT_COLS = ["BU", "SEGMENT2", "GEO", "YEAR", "MONTH"]
TIME_COL = "IFIR_DAY"
TARGET_COL = "IFIR_RATE"

COLOR_MAP = {
    '0': '#1f77b4', '1': '#ff7f0e', '2': '#2ca02c', '3': '#d62728',
    '4': '#9467bd', '5': '#8c564b', '6': '#e377c2', '7': '#7f7f7f'
}

def load_data():
    df = pd.read_csv(INPUT_PATH, keep_default_na=False, na_values=["<NA>"])
    df = df.replace(r"^\s+|\s+$", "", regex=True).replace(r"[^\x00-\x7F]", "", regex=True)
    for c in CAT_COLS:
        df[c] = df[c].astype(str)
    df = df.dropna(subset=[TIME_COL, TARGET_COL]).copy()
    df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce")
    df = df.dropna(subset=[TIME_COL]).sort_values(TIME_COL).reset_index(drop=True)
    return df

def plot():
    df = load_data()
    groups = df[CAT_COLS].drop_duplicates()
    for _, key in tqdm(groups.iterrows(), total=len(groups), desc="Plotting"):
        bu, seg2, geo, yr, mo = key
        m = (df.BU == bu) & (df.SEGMENT2 == seg2) & (df.GEO == geo) & (df.YEAR == yr) & (df.MONTH == mo)
        s = df[m].sort_values(TIME_COL)
        c = COLOR_MAP.get(bu, '#1f77b4')
        
        fig, ax = plt.subplots(figsize=(3.5, 2.2), dpi=150)
        ax.scatter(s[TIME_COL], s[TARGET_COL], color=c, alpha=0.85, s=12)
        ax.set_title(f"{bu} | {seg2} | {geo} | {yr} | {mo}", fontsize=9, pad=4)
        ax.tick_params(axis='both', labelsize=8)
        ax.grid(False)
        ax.set_facecolor('white')
        
        fname = f"HIST_{bu}_{seg2}_{geo}_{yr}_{mo}.png".replace("/", "_").replace("\\", "_")
        plt.tight_layout(pad=0.3)
        plt.savefig(PLOT_DIR / fname, dpi=300, bbox_inches="tight", transparent=True, facecolor='white')
        plt.close()

if __name__ == "__main__":
    plot()