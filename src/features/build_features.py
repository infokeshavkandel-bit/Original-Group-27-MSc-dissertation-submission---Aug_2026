"""
Phase 4, Step 7 — build the final modelling feature set from the Phase 2/3
feature store.

Input : data/processed/feature_store.csv
Output: data/processed/model_features.csv

What this does now (with the data we actually have):
- income_band: buckets median_annual_earnings into Low/Medium/High/Very High
  quartile bands (a common affordability-analysis feature, and easier for
  non-technical teammates to interpret than a raw £ figure)
- region_encoded: one-hot encoded region dummies, ready for modelling
- crime_density_index: already built in Phase 2, carried through unchanged
- imputes the small number of missing earnings/crime values with the
  regional median (documented + counted, not silently guessed)

What this does NOT yet do (blocked on missing raw data):
- property_type / bedroom features -> needs HM Land Registry Price Paid data,
  which is not yet in data/raw/. See add_land_registry_features() below —
  it's stubbed out and will raise clearly if called before that data exists.
- transport_proximity_score -> needs data/processed/osm_clean.csv from
  download_osm.py, which needs to be run on a machine with internet access
  to overpass-api.de. See add_transport_proximity() below — same pattern,
  clearly stubbed rather than faked.

Run clean_ashe.py, clean_pipr.py, clean_police.py and merge_features.py first.
"""

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("data/processed")
IN_PATH = PROCESSED_DIR / "feature_store.csv"
OUT_PATH = PROCESSED_DIR / "model_features.csv"

LAND_REGISTRY_PATH = Path("data/raw/land_registry/pp_2025.csv")
OSM_CLEAN_PATH = PROCESSED_DIR / "osm_clean.csv"


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill the small number of missing earnings/crime values with the
    region's median rather than dropping those local authorities entirely."""
    for col in ["median_annual_earnings", "mean_annual_earnings",
                "crime_count", "crime_density_index"]:
        missing = df[col].isna().sum()
        if missing:
            df[col] = df.groupby("region")[col].transform(
                lambda s: s.fillna(s.median())
            )
            print(f"[FeatureEng] Imputed {missing} missing '{col}' values with regional median")
    return df


def add_income_band(df: pd.DataFrame) -> pd.DataFrame:
    """Bucket earnings into quartile-based affordability bands."""
    df["income_band"] = pd.qcut(
        df["median_annual_earnings"],
        q=4,
        labels=["Low", "Medium", "High", "Very High"],
    )
    return df


def add_region_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode region for modelling; keeps the original region column too
    (useful for grouping/plots) alongside the encoded columns."""
    dummies = pd.get_dummies(df["region"], prefix="region", dtype=int)
    return pd.concat([df, dummies], axis=1)


def add_land_registry_features(df: pd.DataFrame) -> pd.DataFrame:
    """Placeholder for property_type / bedroom / sale-price features.

    NOT YET IMPLEMENTED — HM Land Registry Price Paid data isn't in
    data/raw/land_registry/ yet. Once it's downloaded, this function should:
      1. Load pp_2025.csv (columns: price, date, postcode, property_type,
         ... district, county)
      2. Map postcode/district to local_authority_code
      3. Aggregate to LA level: avg_sale_price, pct_detached, pct_flat, etc.
      4. Merge onto df on local_authority_code
    Left as a clear stub rather than faking these columns with placeholder data.
    """
    if not LAND_REGISTRY_PATH.exists():
        print(f"[FeatureEng] Skipping Land Registry features — {LAND_REGISTRY_PATH} not found yet")
        return df
    raise NotImplementedError("Land Registry file found but processing logic not yet written")


def add_transport_proximity(df: pd.DataFrame) -> pd.DataFrame:
    """Placeholder for the transport/amenity proximity score.

    NOT YET IMPLEMENTED — needs data/processed/osm_clean.csv, produced by
    running src/data/download_osm.py from a machine with internet access
    (Overpass API isn't reachable from every environment). Once that file
    exists, this should compute, per Local Authority centroid, something like
    nearest-station distance or count of amenities within N km, then merge in.
    """
    if not OSM_CLEAN_PATH.exists():
        print(f"[FeatureEng] Skipping transport proximity feature — {OSM_CLEAN_PATH} not found yet")
        return df
    raise NotImplementedError("OSM data found but proximity-score logic not yet written")


def build_model_features(in_path: Path = IN_PATH) -> pd.DataFrame:
    df = pd.read_csv(in_path)

    df = impute_missing(df)
    df = add_income_band(df)
    df = add_region_dummies(df)
    df = add_land_registry_features(df)
    df = add_transport_proximity(df)

    return df


if __name__ == "__main__":
    features = build_model_features()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(OUT_PATH, index=False)
    print(f"[FeatureEng] Saved {len(features)} rows, {features.shape[1]} columns -> {OUT_PATH}")
    print(f"[FeatureEng] Columns: {list(features.columns)}")
