"""
Clean ONS PIPR (Price Index of Private Rents) data.

Input : data/raw/ons_pipr/2026/pipr_monthly_statistics_2026.xlsx  (sheet "Table 1")
Output: data/processed/pipr_clean.csv

What this does (Phase 2, Step 4):
- Loads the monthly rent index/price table
- Keeps only the most recent month (this is a time series; for a cross-sectional
  rent prediction model we want current rent per Local Authority, not history)
- Keeps only Local-Authority-level rows
- Renames columns to the shared data_contract.md naming (median_rent = target variable)
"""

import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/ons_pipr/2026/pipr_monthly_statistics_2026.xlsx")
OUT_PATH = Path("data/processed/pipr_clean.csv")

LA_PREFIXES = ("E06", "E07", "E08", "E09", "W06", "S12")


def clean_pipr(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_excel(raw_path, sheet_name="Table 1", header=2)

    df = df.rename(columns={
        "Area code": "local_authority_code",
        "Area name": "local_authority_name",
        "Region or country name": "region",
        "Rental price": "median_rent",
    })

    # Keep only Local Authority level geography
    df = df[df["local_authority_code"].astype(str).str.startswith(LA_PREFIXES)]

    # Keep only the latest month available (this file is a monthly time series)
    latest_period = df["Time period"].max()
    df = df[df["Time period"] == latest_period]
    print(f"[PIPR] Using latest available period: {latest_period.date()}")

    df = df[["local_authority_code", "local_authority_name", "region", "median_rent"]]

    df["median_rent"] = pd.to_numeric(df["median_rent"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["median_rent"])
    dropped = before - len(df)
    if dropped:
        print(f"[PIPR] Dropped {dropped} local authorities with suppressed/missing rent data")

    df["local_authority_name"] = df["local_authority_name"].str.strip()
    df["region"] = df["region"].str.strip()
    df = df.drop_duplicates(subset="local_authority_code").reset_index(drop=True)

    return df


if __name__ == "__main__":
    clean_df = clean_pipr()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUT_PATH, index=False)
    print(f"[PIPR] Saved {len(clean_df)} local authorities -> {OUT_PATH}")
