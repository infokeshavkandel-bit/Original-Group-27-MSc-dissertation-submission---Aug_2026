"""
Clean ONS ASHE (Annual Survey of Hours and Earnings) data.

Input : data/raw/ons_ashe/annual_gross_pay_2025.xlsx  (sheet "All")
Output: data/processed/ashe_clean.csv

What this does (Phase 2, Step 4):
- Loads the "All employees" gross annual pay sheet
- Keeps only Local-Authority-level rows (drops UK/country/region/county rows)
- Renames columns to the shared data_contract.md naming
- Handles missing values (rows with suppressed/no data are dropped, not guessed)
"""

import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/ons_ashe/annual_gross_pay_2025.xlsx")
OUT_PATH = Path("data/processed/ashe_clean.csv")

# ONS area-code prefixes that correspond to Local Authority level geography.
# E06 = English unitary authority, E07 = non-metropolitan district,
# E08 = metropolitan district, E09 = London borough,
# W06 = Welsh unitary authority, S12 = Scottish council area.
LA_PREFIXES = ("E06", "E07", "E08", "E09", "W06", "S12")


def clean_ashe(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_excel(raw_path, sheet_name="All", header=4)

    df = df.rename(columns={
        "Description": "local_authority_name",
        "Code": "local_authority_code",
        "Median": "median_annual_earnings",
        "Mean": "mean_annual_earnings",
    })

    # Keep only the columns we actually need downstream
    df = df[["local_authority_code", "local_authority_name",
              "median_annual_earnings", "mean_annual_earnings"]]

    # Filter to Local Authority level only (drops UK/country/region/county rows)
    df = df[df["local_authority_code"].astype(str).str.startswith(LA_PREFIXES)]

    # ONS marks suppressed/unreliable cells as ":" or blank strings — coerce to NaN
    for col in ["median_annual_earnings", "mean_annual_earnings"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["median_annual_earnings"])
    dropped = before - len(df)
    if dropped:
        print(f"[ASHE] Dropped {dropped} local authorities with suppressed/missing earnings data")

    df["local_authority_name"] = df["local_authority_name"].str.strip()
    df = df.drop_duplicates(subset="local_authority_code").reset_index(drop=True)

    return df


if __name__ == "__main__":
    clean_df = clean_ashe()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUT_PATH, index=False)
    print(f"[ASHE] Saved {len(clean_df)} local authorities -> {OUT_PATH}")
