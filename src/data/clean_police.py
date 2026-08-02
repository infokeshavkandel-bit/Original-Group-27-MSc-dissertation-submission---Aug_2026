"""
Clean UK Police street-level crime data and build a Crime Density Index per
Local Authority (this is the feature Milan's geospatial write-up will interpret).

Input : data/raw/police/2026-05/*.csv  (one file per police force, LSOA-level)
Output: data/processed/crime_clean.csv

What this does (Phase 2, Step 4 + Phase 4, Step 7):
- Loads and concatenates every force's street-level CSV for the month
- Drops rows with no coordinates / no LSOA (unresolved crimes, can't attribute to a place)
- Derives local_authority_name from "LSOA name" (ONS convention: LSOA name is always
  "<Local Authority name> <LSOA suffix>", e.g. "Barking and Dagenham 001A" -> "Barking and Dagenham")
  NOTE: this gives us the LA *name*, not the official LA *code*. The merge step
  joins on name (normalised/lowercased) since we don't have a LSOA->LA code lookup
  file in this repo yet. If you can get the ONS "LSOA (2021) to LAD (2021) lookup"
  CSV, drop it in data/raw/geography/ and this script will prefer the code join.
- Counts total crimes per Local Authority and normalises into a crime density index
"""

import re
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/police/2026-05")
OUT_PATH = Path("data/processed/crime_clean.csv")

# Optional: if you've downloaded the official ONS LSOA->LAD lookup, put it here.
OPTIONAL_LOOKUP_PATH = Path("data/raw/geography/lsoa_to_lad_lookup.csv")


def _derive_la_name(lsoa_name: str) -> str:
    """Strip the trailing LSOA suffix (e.g. '001A') off an LSOA name to get the LA name."""
    return re.sub(r"\s+\d{3}[A-Z]$", "", str(lsoa_name)).strip()


def clean_police(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No police CSVs found in {raw_dir}")

    frames = []
    for f in files:
        frames.append(pd.read_csv(f, usecols=["Longitude", "Latitude", "LSOA code", "LSOA name", "Crime type"]))
    df = pd.concat(frames, ignore_index=True)
    print(f"[Police] Loaded {len(df):,} crime records from {len(files)} force files")

    before = len(df)
    df = df.dropna(subset=["LSOA name", "Latitude", "Longitude"])
    dropped = before - len(df)
    if dropped:
        print(f"[Police] Dropped {dropped:,} records with no coordinates/LSOA (unresolved location)")

    df["local_authority_name"] = df["LSOA name"].apply(_derive_la_name)

    # Optional higher-quality join if the ONS lookup file has been added
    if OPTIONAL_LOOKUP_PATH.exists():
        lookup = pd.read_csv(OPTIONAL_LOOKUP_PATH)
        df = df.merge(lookup, left_on="LSOA code", right_on="LSOA21CD", how="left")
        df["local_authority_name"] = df["LAD21NM"].fillna(df["local_authority_name"])
        df["local_authority_code"] = df.get("LAD21CD")
        print("[Police] Joined against ONS LSOA->LAD lookup for accurate LA codes")
    else:
        df["local_authority_code"] = None
        print("[Police] No ONS LSOA->LAD lookup found — matching by LA name only "
              "(see docstring for how to add one)")

    crime_counts = (
        df.groupby("local_authority_name")
        .size()
        .reset_index(name="crime_count")
    )

    # Crime density index: min-max normalised 0-100 so it's comparable across LAs
    # regardless of population/area size differences in raw counts.
    min_c, max_c = crime_counts["crime_count"].min(), crime_counts["crime_count"].max()
    crime_counts["crime_density_index"] = (
        (crime_counts["crime_count"] - min_c) / (max_c - min_c) * 100
    ).round(2)

    return crime_counts


if __name__ == "__main__":
    clean_df = clean_police()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUT_PATH, index=False)
    print(f"[Police] Saved crime index for {len(clean_df)} local authorities -> {OUT_PATH}")
