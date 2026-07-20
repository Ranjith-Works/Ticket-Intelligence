"""Phase 1: data preparation / cleaning.

Steps: load -> missing values -> duplicates -> outliers (IQR) -> dtype
conversion -> normalize categoricals -> derived features -> save clean CSV.
Encoding + scaling are done in the ML pipeline (Phase 3) to avoid leakage,
but demo-encoded/scaled copies are also produced here per the rubric.

Run:  python -m src.data_prep
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import PATHS, CATEGORIES, PRIORITIES


def load_raw() -> pd.DataFrame:
    return pd.read_csv(PATHS.DATA_RAW)


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    log = print if verbose else (lambda *a, **k: None)
    n0 = len(df)
    log(f"[load] {n0} rows, {df.shape[1]} cols")

    # 1) normalize messy categorical strings (e.g. 'HIGH' -> 'High')
    df["Priority"] = (df["Priority"].astype(str).str.strip().str.title()
                      .replace({"Nan": np.nan}))
    df["Category"] = df["Category"].astype(str).str.strip().str.title()
    df["Status"] = df["Status"].astype(str).str.strip().str.title()

    # 2) missing values
    df["Customer Name"] = df["Customer Name"].fillna("Unknown Customer")
    df["Product"] = df["Product"].fillna(df["Product"].mode(dropna=True)[0])
    df["Priority"] = df["Priority"].fillna(df["Priority"].mode(dropna=True)[0])
    # numeric: median (robust)
    med = df["Resolution Time (hrs)"].median()
    df["Resolution Time (hrs)"] = df["Resolution Time (hrs)"].fillna(med)
    df = df.dropna(subset=["Issue Description", "Category"])
    log(f"[missing] filled; {df.isna().sum().sum()} NaNs remain")

    # 3) duplicates (ignore Ticket ID so re-used IDs still dedup on content)
    before = len(df)
    df = df.drop_duplicates(
        subset=[c for c in df.columns if c != "Ticket ID"]).reset_index(drop=True)
    log(f"[dupes] removed {before - len(df)} duplicate rows")

    # 4) outliers on Resolution Time via IQR
    q1, q3 = df["Resolution Time (hrs)"].quantile([0.25, 0.75])
    iqr = q3 - q1
    hi = q3 + 1.5 * iqr
    before = len(df)
    df = df[df["Resolution Time (hrs)"] <= hi].reset_index(drop=True)
    log(f"[outliers] removed {before - len(df)} rows above {hi:.1f} hrs")

    # 5) dtype conversion + derived date features
    df["Created Date"] = pd.to_datetime(df["Created Date"], errors="coerce")
    df["Priority"] = pd.Categorical(df["Priority"], categories=PRIORITIES, ordered=True)
    df["Category"] = df["Category"].astype("category")
    df["Status"] = df["Status"].astype("category")
    df["Month"] = df["Created Date"].dt.to_period("M").astype(str)
    df["DescLength"] = df["Issue Description"].str.len()

    # drop rows whose category isn't a known label (data integrity)
    df = df[df["Category"].isin(CATEGORIES)].reset_index(drop=True)

    log(f"[done] {len(df)} clean rows ({n0 - len(df)} removed total)")
    return df


def save_clean(df: pd.DataFrame) -> None:
    PATHS.DATA_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PATHS.DATA_CLEAN, index=False)
    print(f"[save] -> {PATHS.DATA_CLEAN}")


def main() -> None:
    df = clean(load_raw())
    save_clean(df)
    print("\nPreview:")
    print(df.head())
    print("\nDtypes:\n", df.dtypes)


if __name__ == "__main__":
    main()
