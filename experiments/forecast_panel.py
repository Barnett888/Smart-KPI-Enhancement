"""Shared product-batch panel, forecast calendar and training cutoffs."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PCSD_BU_RAW_DATA.csv"
OUTPUT = ROOT / "forecasts" / "fixed_origin"
KEY = ["YEAR", "MONTH", "BU", "SEGMENT2", "GEO"]
ORIGINS = (21, 51, 82, 110)
COMPARISON_AGES = (30, 60, 90)
END = 120
DEFAULT_SEEDS = (17, 42, 73)
SEED = 42
WINDOW = 14
BLOCK = 7
TREE_MODELS = ("LightGBM", "XGBoost", "CatBoost")
NEURAL_MODELS = ("DeepAR", "TFT", "TiDE")
INCREMENT_MODELS = ("AgeProfile", "PooledAgeProfile", "PrefixPace")


def load_panel():
    raw = pd.read_csv(DATA, keep_default_na=False)
    raw = raw.sort_values(KEY + ["IFIR_DAY"]).reset_index(drop=True)
    groups = raw.groupby(KEY, sort=True)
    if not np.array_equal(groups.cumcount(), raw.IFIR_DAY):
        raise ValueError("Each batch must have consecutive ages starting at day zero.")
    if (groups.VOLUME.nunique() != 1).any() or (raw.VOLUME <= 0).any():
        raise ValueError("Expected positive constant batch volumes.")
    if raw.IFIR_DAY.max() != END or not np.isfinite(raw.IFIR_RATE).all():
        raise ValueError("Unexpected final age or invalid rate.")
    if raw.IFIR_RATE.lt(0).any() or groups.IFIR_RATE.diff().lt(0).any():
        raise ValueError(
            "Expected nonnegative, non-decreasing cumulative IFIR within each batch."
        )
    raw["batch"] = groups.ngroup()
    meta = raw.drop_duplicates("batch").set_index("batch")[KEY + ["VOLUME"]]
    dates = pd.to_datetime({"year": raw.YEAR, "month": raw.MONTH, "day": 1})
    raw["report_date"] = (
        dates + pd.offsets.MonthEnd(0) + pd.to_timedelta(raw.IFIR_DAY, unit="D")
    )
    return raw, meta


def training_cutoff(raw, year):
    if year == raw.YEAR.min():
        return raw.report_date.min() + pd.Timedelta(days=min(ORIGINS))
    return pd.Timestamp(year=int(year), month=1, day=1) - pd.Timedelta(days=1)


def year_end_cases(cohort, year):
    """One issue day per delivered batch still under monitoring on December 31."""
    snapshot = pd.Timestamp(year=int(year), month=12, day=31)
    rows = cohort.loc[cohort.report_date.eq(snapshot) & cohort.IFIR_DAY.lt(END)]
    cases = rows[["batch", "IFIR_DAY"]].rename(columns={"IFIR_DAY": "origin"})
    cases = cases.sort_values("batch").reset_index(drop=True)
    if cases.empty or cases.batch.duplicated().any():
        raise ValueError("Expected one available observation per open year-end batch")
    cases["scenario"] = cases.index
    return cases
