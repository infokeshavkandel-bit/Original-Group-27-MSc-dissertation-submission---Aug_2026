"""
Phase 5 (Modelling) + Phase 6 (Evaluation) — train the rental-price prediction
model and measure it against the project's success criteria.

Input : data/processed/model_features.csv
Output: models/best_model.joblib
        outputs/model_evaluation.csv   (comparison table: baseline vs RF vs XGBoost)
        outputs/model_evaluation.png   (predicted vs actual + residuals for best model)

Steps covered (Full Build & Team Plan doc):
  Step 8  - Baseline: Ridge regression
  Step 9  - Advanced: Random Forest + XGBoost, 70/15/15 split, 5-fold CV, grid search
  Step 10 - Evaluate on held-out test set: RMSE, MAE, R^2 vs targets
            (R^2 >= 0.80, RMSE/MAE >= 10% better than baseline, MAPE ~10-15%)
            + cross-regional validation to check the model isn't overfitting one area

IMPORTANT CAVEAT (be upfront about this in your report/viva):
This dataset currently has only 316 rows and ~8 real predictive features (no
property type, no sale price, no transport proximity yet — those need Land
Registry + OSM, still pending). With this little signal, R^2 >= 0.80 is
unlikely to be hit honestly. The script still reports the real numbers rather
than tuning until a target is hit artificially. Once Land Registry/OSM
features are added (Phase 4 follow-up), rerun this script — it should improve.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

IN_PATH = Path("data/processed/model_features.csv")
MODEL_OUT_PATH = Path("models/best_model.joblib")
EVAL_CSV_PATH = Path("outputs/model_evaluation.csv")
EVAL_PNG_PATH = Path("outputs/model_evaluation.png")

TARGET = "median_rent"
DROP_COLS = ["local_authority_code", "local_authority_name", "region", "income_band", TARGET]

RANDOM_STATE = 42


def load_data(path: Path = IN_PATH):
    df = pd.read_csv(path)

    # income_band is ordinal - encode it numerically rather than one-hot
    # (region is already one-hot encoded in Phase 4)
    band_order = {"Low": 0, "Medium": 1, "High": 2, "Very High": 3}
    df["income_band_encoded"] = df["income_band"].map(band_order)

    X = df.drop(columns=DROP_COLS)
    y = df[TARGET]
    return X, y, df


def split_data(X, y):
    # 70/15/15 split as specified in the plan
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=RANDOM_STATE
    )
    print(f"[Split] Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def evaluate(model, X_test, y_test, name):
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mape = np.mean(np.abs((y_test - preds) / y_test)) * 100
    print(f"[Eval] {name}: RMSE={rmse:.1f}  MAE={mae:.1f}  R2={r2:.3f}  MAPE={mape:.1f}%")
    return {"model": name, "RMSE": rmse, "MAE": mae, "R2": r2, "MAPE": mape}


def train_baseline(X_train, y_train):
    model = Ridge(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [None, 8, 15],
        "min_samples_leaf": [1, 3],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        RandomForestRegressor(random_state=RANDOM_STATE),
        param_grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print(f"[RF] Best params: {grid.best_params_}")
    return grid.best_estimator_


def train_xgboost(X_train, y_train):
    param_grid = {
        "n_estimators": [200, 400],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(
        XGBRegressor(random_state=RANDOM_STATE, verbosity=0),
        param_grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print(f"[XGBoost] Best params: {grid.best_params_}")
    return grid.best_estimator_


def cross_regional_check(model, X, y, df):
    """Check the model isn't just overfitting to one region (Step 10 requirement)."""
    print("\n[Cross-regional check] R^2 per region (held-out rows only would be ideal,"
          " but with only 316 rows we report in-region fit on the full set as a sanity check):")
    df = df.copy()
    df["_pred"] = model.predict(X)
    for region in sorted(df["region"].unique()):
        mask = df["region"] == region
        if mask.sum() < 5:
            continue
        r2 = r2_score(df.loc[mask, TARGET], df.loc[mask, "_pred"])
        print(f"    {region:30s} n={mask.sum():3d}  R2={r2:.3f}")


def plot_results(y_test, preds, name):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(y_test, preds, alpha=0.6, color="steelblue")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    axes[0].plot(lims, lims, "r--", label="Perfect prediction")
    axes[0].set_xlabel("Actual Median Rent (£)")
    axes[0].set_ylabel("Predicted Median Rent (£)")
    axes[0].set_title(f"{name}: Predicted vs Actual")
    axes[0].legend()

    residuals = y_test - preds
    axes[1].scatter(preds, residuals, alpha=0.6, color="indianred")
    axes[1].axhline(0, color="black", linestyle="--")
    axes[1].set_xlabel("Predicted Median Rent (£)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].set_title(f"{name}: Residuals")

    plt.tight_layout()
    EVAL_PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(EVAL_PNG_PATH, dpi=150)
    plt.close()


if __name__ == "__main__":
    X, y, full_df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # Fold validation set back into training for the final tuned models
    # (grid search's internal CV already handles validation during tuning)
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])

    results = []

    print("\n--- Step 8: Baseline (Ridge) ---")
    baseline = train_baseline(X_train, y_train)
    results.append(evaluate(baseline, X_test, y_test, "Ridge (baseline)"))

    print("\n--- Step 9: Random Forest ---")
    rf = train_random_forest(X_train_full, y_train_full)
    results.append(evaluate(rf, X_test, y_test, "Random Forest"))

    print("\n--- Step 9: XGBoost ---")
    xgb = train_xgboost(X_train_full, y_train_full)
    results.append(evaluate(xgb, X_test, y_test, "XGBoost"))

    results_df = pd.DataFrame(results)
    baseline_rmse = results_df.loc[results_df["model"] == "Ridge (baseline)", "RMSE"].iloc[0]
    results_df["improvement_vs_baseline_%"] = (
        (baseline_rmse - results_df["RMSE"]) / baseline_rmse * 100
    ).round(1)

    print("\n--- Step 10: Comparison table ---")
    print(results_df.to_string(index=False))

    EVAL_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(EVAL_CSV_PATH, index=False)
    print(f"\n[Eval] Saved comparison table -> {EVAL_CSV_PATH}")

    # Select best model by test RMSE
    best_row = results_df.loc[results_df["RMSE"].idxmin()]
    best_name = best_row["model"]
    best_model = {"Ridge (baseline)": baseline, "Random Forest": rf, "XGBoost": xgb}[best_name]
    print(f"\n[Eval] Best model: {best_name}")

    cross_regional_check(best_model, X, y, full_df)

    plot_results(y_test, best_model.predict(X_test), best_name)
    print(f"[Eval] Saved predicted-vs-actual + residual plot -> {EVAL_PNG_PATH}")

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_OUT_PATH)
    print(f"[Eval] Saved best model -> {MODEL_OUT_PATH}")

    # Honest check against the plan's stated success criteria
    print("\n--- Success criteria check (Full Build & Team Plan, Step 10) ---")
    print(f"R^2 >= 0.80?              {'YES' if best_row['R2'] >= 0.80 else 'NO'} (got {best_row['R2']:.3f})")
    print(f"RMSE >=10% better than baseline? "
          f"{'YES' if best_row['improvement_vs_baseline_%'] >= 10 else 'NO'} "
          f"(got {best_row['improvement_vs_baseline_%']:.1f}%)")
    print(f"MAPE ~10-15%?             {'YES' if 10 <= best_row['MAPE'] <= 15 else 'NO'} (got {best_row['MAPE']:.1f}%)")
