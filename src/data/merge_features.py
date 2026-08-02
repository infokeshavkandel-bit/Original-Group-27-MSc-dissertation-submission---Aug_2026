"""
Phase 2, Step 5 — merge all cleaned per-source tables into one analytical
feature store keyed on Local Authority, per data_contract.md.

Input : data/processed/pipr_clean.csv    (base table + target variable: median_rent)
        data/processed/ashe_clean.csv    (earnings, joins on local_authority_code)
        data/processed/crime_clean.csv   (crime index, joins on local_authority_name
                                           since it doesn't have official LA codes yet)
Output: data/processed/feature_store.csv

Run clean_ashe.py, clean_pipr.py and clean_police.py first.
"""

import re
from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("data/processed")
OUT_PATH = PROCESSED_DIR / "feature_store.csv"


def _normalise_name(name: str) -> str:
    """Lowercase + strip punctuation so LA names match across sources
    (e.g. 'Kingston upon Hull, City of' vs 'Kingston upon Hull')."""
    name = str(name).lower()
    name = re.sub(r",?\s*(city|county|borough) of\b", "", name)
    name = re.sub(r"[^a-z0-9]+", " ", name)
    return name.strip()


def merge_features() -> pd.DataFrame:
    pipr = pd.read_csv(PROCESSED_DIR / "pipr_clean.csv")
    ashe = pd.read_csv(PROCESSED_DIR / "ashe_clean.csv")
    crime = pd.read_csv(PROCESSED_DIR / "crime_clean.csv")

    # PIPR is the base table: it has the target variable (median_rent) and the
    # official local_authority_code/name/region required by the data contract.
    df = pipr.copy()

    # Join ASHE on the official LA code (both sources use ONS codes)
    df = df.merge(
        ashe[["local_authority_code", "median_annual_earnings", "mean_annual_earnings"]],
        on="local_authority_code",
        how="left",
    )

    # Join crime on normalised LA name (police data doesn't carry an official code yet)
    df["_name_key"] = df["local_authority_name"].apply(_normalise_name)
    crime["_name_key"] = crime["local_authority_name"].apply(_normalise_name)
    df = df.merge(
        crime[["_name_key", "crime_count", "crime_density_index"]],
        on="_name_key",
        how="left",
    )
    df = df.drop(columns="_name_key")

    # Report join coverage so gaps are visible before modelling
    for col, label in [
        ("median_annual_earnings", "ASHE earnings"),
        ("crime_density_index", "Police crime index"),
    ]:
        missing = df[col].isna().sum()
        print(f"[Merge] {label}: {len(df) - missing}/{len(df)} local authorities matched"
              f" ({missing} missing — will need imputing or a better join key)")

    return df


if __name__ == "__main__":
    merged = merge_features()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_PATH, index=False)
    print(f"[Merge] Saved feature store with {len(merged)} rows, {merged.shape[1]} columns -> {OUT_PATH}")
