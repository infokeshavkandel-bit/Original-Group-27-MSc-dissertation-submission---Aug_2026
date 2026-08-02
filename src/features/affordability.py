"""
Phase 8, Step 12 — Affordability engine.

Input : data/processed/model_features.csv
Output: data/processed/affordability.csv
        outputs/affordability_by_region.png
        outputs/affordability_map_data.csv   (lightweight table for the Streamlit map in Phase 9)

What this does:
- Computes the rent-to-income ratio per Local Authority:
      (median_rent * 12) / median_annual_earnings * 100
  i.e. what % of gross annual income the *median* rent would consume.
- Flags any LA above the standard 30% affordability threshold used by ONS/DWP
  and UK housing policy research as "unaffordable".
- Validates the overall pattern against publicly published ONS commentary
  on private rental affordability (see note below — this is a sanity check,
  not a row-by-row reconciliation, since ONS doesn't publish this exact ratio
  in one downloadable table).
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

IN_PATH = Path("data/processed/model_features.csv")
OUT_PATH = Path("data/processed/affordability.csv")
MAP_DATA_PATH = Path("outputs/affordability_map_data.csv")
CHART_PATH = Path("outputs/affordability_by_region.png")

AFFORDABILITY_THRESHOLD = 30.0  # % of gross income


def compute_affordability(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rent_to_income_pct"] = (
        df["median_rent"] * 12 / df["median_annual_earnings"] * 100
    ).round(1)
    df["affordability_flag"] = df["rent_to_income_pct"].apply(
        lambda pct: "Unaffordable" if pct > AFFORDABILITY_THRESHOLD else "Affordable"
    )
    return df


def validate_against_published_figures(df: pd.DataFrame):
    """
    Sanity-check note (not an automated reconciliation):

    ONS's own Private rental affordability commentary (published alongside
    PIPR release notes) has repeatedly found that London and the South East
    show the highest rent-to-income burden in England, with many London
    boroughs exceeding 30-40% of income on median private rent, while the
    North East and other northern regions typically sit well under 30%.

    This function checks our computed ratios follow that same regional
    pattern as a plausibility check on the affordability engine, since ONS
    does not publish a single ready-made "rent-to-income %" column to join
    against directly.
    """
    region_avg = df.groupby("region")["rent_to_income_pct"].mean().sort_values(ascending=False)
    print("\n[Validation] Average rent-to-income % by region (sanity check vs ONS commentary):")
    print(region_avg.round(1).to_string())

    top_region = region_avg.index[0]
    if top_region in ("London", "South East"):
        print(f"[Validation] PASS — highest-burden region is {top_region}, "
              f"consistent with ONS's published affordability commentary.")
    else:
        print(f"[Validation] CHECK — highest-burden region came out as {top_region}, "
              f"which doesn't match the usual London/South East pattern seen in ONS "
              f"commentary. Worth double-checking the earnings/rent join before relying "
              f"on this for the report.")


def plot_affordability(df: pd.DataFrame):
    order = df.groupby("region")["rent_to_income_pct"].mean().sort_values(ascending=False).index

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="rent_to_income_pct", y="region", order=order,
                hue="region", legend=False,
                estimator="mean", errorbar=None, palette="rocket")
    plt.axvline(AFFORDABILITY_THRESHOLD, color="black", linestyle="--",
                label=f"{AFFORDABILITY_THRESHOLD:.0f}% affordability threshold")
    plt.title("Average Rent-to-Income Ratio by Region")
    plt.xlabel("Rent as % of Gross Annual Income")
    plt.ylabel("Region")
    plt.legend()
    plt.tight_layout()
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(CHART_PATH, dpi=150)
    plt.close()


if __name__ == "__main__":
    df = pd.read_csv(IN_PATH)
    afford_df = compute_affordability(df)

    n_unaffordable = (afford_df["affordability_flag"] == "Unaffordable").sum()
    print(f"[Affordability] {n_unaffordable}/{len(afford_df)} local authorities "
          f"({n_unaffordable/len(afford_df)*100:.0f}%) exceed the {AFFORDABILITY_THRESHOLD:.0f}% threshold")
    print(f"[Affordability] Rent-to-income ratio range: "
          f"{afford_df['rent_to_income_pct'].min():.1f}% - {afford_df['rent_to_income_pct'].max():.1f}% "
          f"(median: {afford_df['rent_to_income_pct'].median():.1f}%)")

    validate_against_published_figures(afford_df)

    plot_affordability(afford_df)
    print(f"[Affordability] Saved chart -> {CHART_PATH}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    afford_df.to_csv(OUT_PATH, index=False)
    print(f"[Affordability] Saved full table -> {OUT_PATH}")

    # Small extract for the Streamlit dashboard map (Phase 9)
    map_cols = ["local_authority_code", "local_authority_name", "region",
                "median_rent", "median_annual_earnings",
                "rent_to_income_pct", "affordability_flag"]
    afford_df[map_cols].to_csv(MAP_DATA_PATH, index=False)
    print(f"[Affordability] Saved dashboard-ready extract -> {MAP_DATA_PATH}")

    print("\n[Affordability] Top 5 least affordable local authorities:")
    print(afford_df.nlargest(5, "rent_to_income_pct")[
        ["local_authority_name", "region", "median_rent", "median_annual_earnings", "rent_to_income_pct"]
    ].to_string(index=False))

    print("\n[Affordability] Top 5 most affordable local authorities:")
    print(afford_df.nsmallest(5, "rent_to_income_pct")[
        ["local_authority_name", "region", "median_rent", "median_annual_earnings", "rent_to_income_pct"]
    ].to_string(index=False))
