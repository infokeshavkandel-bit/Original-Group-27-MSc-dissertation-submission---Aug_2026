"""
Fetch OpenStreetMap amenity/transport data via the Overpass API and save it.

Output: data/raw/osm/osm_amenities.json (raw response)
        data/processed/osm_clean.csv    (points with lat/lon + type, ready for
                                          proximity-score feature engineering)

NOTE: this needs internet access to overpass-api.de, which is not in the
sandboxed network's allowed domain list here — run this script from your own
machine/venv, not inside this tool's execution environment.
"""

import json
from pathlib import Path

import pandas as pd
import requests

RAW_OUT_PATH = Path("data/raw/osm/osm_amenities.json")
CLEAN_OUT_PATH = Path("data/processed/osm_clean.csv")

QUERY = """
[out:json][timeout:180];
area["ISO3166-2"~"^GB-"]->.searchArea;
(
  node["amenity"="school"](area.searchArea);
  node["amenity"="hospital"](area.searchArea);
  node["shop"="supermarket"](area.searchArea);
  node["railway"="station"](area.searchArea);
  node["highway"="bus_stop"](area.searchArea);
);
out body;
"""


def fetch_osm() -> dict:
    response = requests.post(
        "https://overpass-api.de/api/interpreter",
        data=QUERY,
        timeout=200,
    )
    response.raise_for_status()
    return response.json()


def to_dataframe(data: dict) -> pd.DataFrame:
    """Flatten the Overpass JSON response into a tidy point dataframe."""
    rows = []
    for el in data.get("elements", []):
        if el.get("type") != "node":
            continue
        tags = el.get("tags", {})
        amenity_type = (
            tags.get("amenity") or tags.get("shop") or tags.get("railway") or tags.get("highway")
        )
        rows.append({
            "osm_id": el.get("id"),
            "latitude": el.get("lat"),
            "longitude": el.get("lon"),
            "amenity_type": amenity_type,
        })
    return pd.DataFrame(rows).dropna(subset=["latitude", "longitude"])


if __name__ == "__main__":
    print("[OSM] Querying Overpass API (this can take 1-3 minutes for GB-wide data)...")
    data = fetch_osm()

    RAW_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_OUT_PATH, "w") as f:
        json.dump(data, f)
    print(f"[OSM] Saved raw response -> {RAW_OUT_PATH}")

    df = to_dataframe(data)
    CLEAN_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_OUT_PATH, index=False)
    print(f"[OSM] Saved {len(df):,} amenity/transport points -> {CLEAN_OUT_PATH}")