"""
Phase 7, Step 11 — SHAP explainability for the chosen rental-price model.

Input : models/best_model.joblib          (from train_model.py)
        data/processed/model_features.csv
Output: outputs/shap_summary.png          (global feature importance)
        outputs/shap_waterfall_example.png (one worked per-prediction explanation)
        outputs/shap_explanations.csv      (plain-English sentence per local authority)

This produces:
  - Global feature importance: which features matter most across all 316 LAs
  - Per-prediction explanations: for any single LA, why the model predicted
    what it did, translated into a plain-English sentence a non-technical
    reader (or your viva examiner) can follow without knowing what SHAP is.

NOTE: the current best model is Ridge (see Phase 5/6 results — it beat RF and
XGBoost on this small dataset). SHAP's LinearExplainer is used accordingly.
If you retrain and a tree model wins after Land Registry/OSM features are
added, swap LinearExplainer for shap.TreeExplainer — same downstream code
works either way since both return a shap.Explanation object.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

MODEL_PATH = Path("models/best_model.joblib")
DATA_PATH = Path("data/processed/model_features.csv")

SUMMARY_PNG = Path("outputs/shap_summary.png")
WATERFALL_PNG = Path("outputs/shap_waterfall_example.png")
EXPLANATIONS_CSV = Path("outputs/shap_explanations.csv")

TARGET = "median_rent"
DROP_COLS = ["local_authority_code", "local_authority_name", "region", "income_band", TARGET]


def load_features():
    df = pd.read_csv(DATA_PATH)
    band_order = {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
    df["income_band_encoded"] = df["income_band"].map(band_order)
    X = df.drop(columns=DROP_COLS)
    return X, df


def build_explainer(model, X):
    model_type = type(model).__name__
    if model_type == "Ridge":
        masker = shap.maskers.Independent(X, max_samples=len(X))
        explainer = shap.LinearExplainer(model, masker)
    else:
        # Tree-based models (RandomForest, XGBoost)
        explainer = shap.TreeExplainer(model)
    return explainer


def plain_english_explanation(row_features: pd.Series, shap_row: np.ndarray, feature_names, base_value, prediction) -> str:
    """Turn a single local authority's SHAP values into a one-sentence explanation."""
    contributions = pd.Series(shap_row, index=feature_names).sort_values(key=abs, ascending=False)
    top_feature = contributions.index[0]
    top_value = contributions.iloc[0]
    direction = "pushed the predicted rent up" if top_value > 0 else "pushed the predicted rent down"

    readable_names = {
        "median_annual_earnings": "local earnings",
        "mean_annual_earnings": "average local earnings",
        "crime_density_index": "the local crime level",
        "crime_count": "the number of recorded crimes",
        "income_band_encoded": "the area's income band",
    }
    feature_label = readable_names.get(top_feature, top_feature.replace("_", " "))

    return (
        f"The model predicted a rent of £{prediction:.0f} (baseline expectation "
        f"£{base_value:.0f}). The strongest factor was {feature_label}, which "
        f"{direction} by about £{abs(top_value):.0f}."
    )


if __name__ == "__main__":
    model = joblib.load(MODEL_PATH)
    X, full_df = load_features()

    print(f"[SHAP] Explaining model: {type(model).__name__}")
    explainer = build_explainer(model, X)
    shap_values = explainer(X)

    # --- Global feature importance ---
    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    SUMMARY_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(SUMMARY_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved global feature importance -> {SUMMARY_PNG}")

    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    importance = pd.Series(mean_abs_shap, index=X.columns).sort_values(ascending=False)
    print("\n[SHAP] Global feature importance (mean |SHAP value|, £ impact on rent):")
    print(importance.to_string())

    # --- One worked per-prediction example (highest-rent LA, usually the most interesting case) ---
    example_idx = full_df[TARGET].idxmax()
    example_name = full_df.loc[example_idx, "local_authority_name"]
    print(f"\n[SHAP] Worked example: {example_name}")

    plt.figure()
    shap.plots.waterfall(shap_values[example_idx], show=False)
    plt.tight_layout()
    plt.savefig(WATERFALL_PNG, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SHAP] Saved waterfall plot for {example_name} -> {WATERFALL_PNG}")

    # --- Plain-English explanation for every local authority ---
    explanations = []
    preds = model.predict(X)
    base_value = shap_values.base_values[0] if np.ndim(shap_values.base_values) else shap_values.base_values
    for i in range(len(X)):
        sentence = plain_english_explanation(
            X.iloc[i], shap_values.values[i], X.columns, base_value, preds[i]
        )
        explanations.append({
            "local_authority_name": full_df.loc[i, "local_authority_name"],
            "actual_rent": full_df.loc[i, TARGET],
            "predicted_rent": round(preds[i], 0),
            "explanation": sentence,
        })

    explanations_df = pd.DataFrame(explanations)
    EXPLANATIONS_CSV.parent.mkdir(parents=True, exist_ok=True)
    explanations_df.to_csv(EXPLANATIONS_CSV, index=False)
    print(f"\n[SHAP] Saved {len(explanations_df)} plain-English explanations -> {EXPLANATIONS_CSV}")

    print("\n[SHAP] Sample explanations:")
    for row in explanations_df.sample(min(3, len(explanations_df)), random_state=42).itertuples():
        print(f"  {row.local_authority_name}: {row.explanation}")
