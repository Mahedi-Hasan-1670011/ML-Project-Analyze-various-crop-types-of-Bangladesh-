"""Shared preprocessing, splitting and plotting helpers for the SPAS (Bangladesh crop) project."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "SPAS-Dataset-BD.csv"
PROCESSED = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
MODELS = ROOT / "models"
for d in (PROCESSED, TABLES, FIGS, MODELS):
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
CLIMATE = ["Avg Temp", "Avg Humidity", "Max Temp", "Min Temp",
           "Max Relative Humidity", "Min Relative Humidity"]
CAL = ["Transplant", "Growth", "Harvest"]


def _norm(s):
    s = re.sub(r"\s+", " ", str(s).strip().lower())
    return s


def load_clean(log=None):
    """Load raw CSV and clean it. Returns the cleaned dataframe."""
    say = log or (lambda *a: None)
    df = pd.read_csv(RAW)
    say(f"raw shape {df.shape}")
    df.columns = [c.strip() for c in df.columns]
    # 1. AP Ratio is Production/Area (leaks the regression target) and contains #DIV/0! -> drop
    df = df.drop(columns=["AP Ratio"])
    # 2. Spreadsheet error row ('#REF!' crop name) -> drop
    n = len(df)
    df = df[df["Crop Name"].str.strip() != "#REF!"]
    say(f"dropped {n - len(df)} row with '#REF!' crop name")
    # 3. Whitespace / text normalisation
    for c in ["District", "Crop Name", "Season"] + CAL:
        df[c] = df[c].astype("string").str.strip()
    for c in CAL:
        df[c] = df[c].map(lambda x: _norm(x) if pd.notna(x) else x)
    # unify month abbreviations in Transplant (e.g. 'aug' -> 'august')
    full = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june",
            "jul": "july", "aug": "august", "sep": "september", "oct": "october",
            "nov": "november", "dec": "december"}
    df["Transplant"] = df["Transplant"].map(lambda x: full.get(x, x))
    # 4. Missing Season -> mode of the same crop (season is a crop-level attribute)
    miss = df["Season"].isna().sum()
    df["Season"] = df.groupby("Crop Name")["Season"].transform(lambda s: s.fillna(s.mode().iloc[0]))
    say(f"imputed {miss} missing Season value(s) with the crop's mode")
    # 5. Duplicates
    n = len(df)
    df = df.drop_duplicates()
    say(f"dropped {n - len(df)} duplicate rows")
    # 6. Zero area / zero production = crop not cultivated in that district -> drop
    n = len(df)
    df = df[(df["Area"] > 0) & (df["Production"] > 0)]
    say(f"dropped {n - len(df)} rows with Area==0 or Production==0 (no cultivation)")
    df = df.reset_index(drop=True)
    df["log_Area"] = np.log1p(df["Area"])
    df["log_Production"] = np.log1p(df["Production"])
    say(f"clean shape {df.shape}")
    return df


def make_preprocessor(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


def split(X, y, stratify=None):
    """80% train / 20% test."""
    return train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=stratify)


# Feature sets per task --------------------------------------------------------------
CLF_NUM = ["log_Area"] + CLIMATE
CLF_CAT = ["Season", "Crop Name", "District"]
REG_NUM = ["log_Area"] + CLIMATE
REG_CAT = ["District", "Crop Name", "Season"]
CLU_COLS = ["log_Area", "log_Production", "log_Yield"] + CLIMATE

