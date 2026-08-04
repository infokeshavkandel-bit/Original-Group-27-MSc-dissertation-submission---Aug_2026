"""
Phase 9, Step 13 — Streamlit dashboard combining all four modules' outputs.

Run it with:  streamlit run app/app.py

What it shows for a searched Local Authority:
- Predicted rent (from the Phase 5/6 model) vs. actual PIPR rent
- Affordability rating (Phase 8: rent-to-income %, above/below 30% threshold)
- SHAP explanation in plain English (Phase 7)
- Regional comparison chart

HONEST LIMITATION (flag this in your dashboard/report, don't hide it):
This dashboard does NOT yet include a map or a forecast. Both were listed in
the original plan but need data we don't have yet:
  - Map: needs Local Authority centroid lat/lon, which none of our current
    sources provide (PIPR/ASHE have no coordinates; police data has crime-level
    coordinates, not LA centroids). Would need an ONS LA boundary/centroid file.
  - Forecast: no time-series model has been built yet — PIPR *is* a monthly
    time series so this is buildable, but it's a separate modelling task not
    yet started. Marked as a placeholder tab so the team knows it's coming,
    not accidentally forgotten.
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

MODEL_PATH = Path("models/best_model.joblib")
FEATURES_PATH = Path("data/processed/model_features.csv")
AFFORDABILITY_PATH = Path("data/processed/affordability.csv")
SHAP_EXPLANATIONS_PATH = Path("outputs/shap_explanations.csv")

st.set_page_config(page_title="RentWise UK", layout="wide")


@st.cache_data
def load_data():
    features = pd.read_csv(FEATURES_PATH)
    affordability = pd.read_csv(AFFORDABILITY_PATH)
    shap_explanations = pd.read_csv(SHAP_EXPLANATIONS_PATH)

    merged = affordability.merge(
        shap_explanations[["local_authority_name", "predicted_rent", "explanation"]],
        on="local_authority_name", how="left",
    )
    return merged


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def main():
    st.title("🏠 RentWise UK — Rental Price & Affordability Explorer")
    st.caption(
        "AI-powered rental price prediction and affordability analysis for "
        "316 Local Authorities across England, Wales and Scotland."
    )

    df = load_data()

    st.sidebar.header("Search")
    search_options = sorted(df["local_authority_name"].unique())
    selected_la = st.sidebar.selectbox("Local Authority", search_options)

    region_filter = st.sidebar.multiselect(
        "Filter by region (for the comparison chart)",
        sorted(df["region"].unique()),
        default=None,
    )

    row = df[df["local_authority_name"] == selected_la].iloc[0]

    st.header(f"{row['local_authority_name']} ({row['region']})")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Actual Median Rent", f"£{row['median_rent']:,.0f}/mo")
    col2.metric("Predicted Rent", f"£{row['predicted_rent']:,.0f}/mo",
                delta=f"£{row['predicted_rent'] - row['median_rent']:,.0f} vs actual")
    col3.metric("Rent-to-Income Ratio", f"{row['rent_to_income_pct']:.1f}%")
    col4.metric(
        "Affordability",
        row["affordability_flag"],
        delta=f"{row['rent_to_income_pct'] - 30:.1f}pp vs 30% threshold",
        delta_color="inverse",
    )

    st.subheader("Why did the model predict this?")
    st.info(row["explanation"])

    st.subheader("How this compares to other areas")
    chart_df = df if not region_filter else df[df["region"].isin(region_filter)]
    chart_df = chart_df.sort_values("median_rent", ascending=False).head(30)

    fig, ax = plt.subplots(figsize=(10, max(4, len(chart_df) * 0.25)))
    colors = ["#d62728" if name == selected_la else "#1f77b4" for name in chart_df["local_authority_name"]]
    ax.barh(chart_df["local_authority_name"], chart_df["median_rent"], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Median Rent (£/month)")
    ax.set_title("Top 30 by rent" + (f" — filtered to {', '.join(region_filter)}" if region_filter else ""))
    st.pyplot(fig)

    with st.expander("📊 Full data table"):
        st.dataframe(
            df[["local_authority_name", "region", "median_rent", "predicted_rent",
                "median_annual_earnings", "rent_to_income_pct", "affordability_flag"]]
            .sort_values("median_rent", ascending=False),
            width="stretch",
        )

    st.divider()
    tab_map, tab_forecast = st.tabs(["🗺️ Map (coming soon)", "📈 Forecast (coming soon)"])
    with tab_map:
        st.warning(
            "Map view isn't built yet — needs Local Authority centroid coordinates, "
            "which aren't in any of our current data sources. Needs an ONS LA "
            "boundary/centroid lookup file added to data/raw/geography/."
        )
    with tab_forecast:
        st.warning(
            "Forecasting isn't built yet — PIPR is a monthly time series so this is "
            "feasible, but no forecasting model has been trained. Separate task, not "
            "yet started."
        )


if __name__ == "__main__":
    main()
