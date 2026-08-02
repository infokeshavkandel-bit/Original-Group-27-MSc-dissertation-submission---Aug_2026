# RentWise UK

RentWise UK is an AI-powered rental price prediction and affordability analysis system
developed for the MSc IT with Data Analytics dissertation project (UWS).

**Live app:** _add your Streamlit Community Cloud URL here after deploying (see below)_

## Project Structure

```
app/            Streamlit dashboard (app.py)
data/
  raw/          Original downloaded datasets (not all tracked in git — see .gitignore)
  processed/    Cleaned/merged tables used by the model and dashboard
docs/           Data dictionary and other documentation
models/         Trained model (best_model.joblib)
notebooks/      EDA notebook
outputs/        Charts, evaluation tables, SHAP explanations
src/
  data/         Cleaning scripts (clean_ashe.py, clean_pipr.py, clean_police.py,
                merge_features.py, download_osm.py)
  features/     Feature engineering + affordability engine
  models/       Model training (train_model.py) and explainability (explain_model.py)
tests/          Reserved for unit tests
```

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · SHAP · Streamlit · Plotly · Folium · Seaborn

## Current Implementation Status

| Phase | Status |
|---|---|
| 0 — Project setup | ✅ Done |
| 1 — Data acquisition | ⚠️ ONS ASHE, ONS PIPR, UK Police data downloaded. **HM Land Registry Price Paid data and OpenStreetMap data are not yet in this repo** |
| 2 — Cleaning & integration | ✅ Done (`src/data/`) |
| 3 — Exploratory Data Analysis | ✅ Done (`notebooks/01_eda.ipynb`) |
| 4 — Feature engineering | ⚠️ Income bands + region encoding done. Property type, bedrooms, and transport-proximity features are blocked on Land Registry/OSM data (see `src/features/build_features.py` for stubs) |
| 5 — Modelling | ✅ Done — Ridge (baseline), Random Forest, XGBoost trained and compared |
| 6 — Evaluation | ✅ Done — best model selected on held-out test set (`outputs/model_evaluation.csv`) |
| 7 — Explainability (SHAP) | ✅ Done (`src/models/explain_model.py`) |
| 8 — Affordability engine | ✅ Done — rent-to-income ratio + 30% threshold flag (`src/features/affordability.py`) |
| 9 — Dashboard | ✅ Done (`app/app.py`) — map and forecast tabs are visible placeholders, not yet built |
| 10 — Deploy + finalize repo | ⬜ In progress |

**Known limitation to state clearly in the report and viva:** the current model (316 Local
Authorities, ~8 real features) is built without Land Registry sale-price data or OSM
transport/amenity data. Both are genuinely useful features called for in the original plan
but were never sourced. The pipeline is written to slot them in cleanly once available —
see the stub functions in `src/features/build_features.py`.

## Running locally

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# Rebuild all processed data + model from raw sources (optional — processed
# CSVs are already committed to the repo, so this step isn't required to run
# the dashboard, only if you want to regenerate everything from scratch)
python src/data/clean_ashe.py
python src/data/clean_pipr.py
python src/data/clean_police.py
python src/data/merge_features.py
python src/features/build_features.py
python src/models/train_model.py
python src/models/explain_model.py
python src/features/affordability.py

# Run the dashboard
streamlit run app/app.py
```

## Deploying to Streamlit Community Cloud

1. Push this repo to GitHub (public repo required for the free tier).
2. Confirm `data/processed/model_features.csv`, `data/processed/affordability.csv`,
   `outputs/shap_explanations.csv` and `models/best_model.joblib` are actually committed
   (run `git status` after `git add .` and check they're not silently skipped —
   this repo's `.gitignore` used to exclude these by mistake; it's now fixed, but
   double-check your own local commit history if you branched before this fix).
3. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub.
4. Click **New app**, select this repository, branch `main`, and set the main file
   path to `app/app.py`.
5. Deploy. Streamlit Cloud will install everything in `requirements.txt` automatically.
6. Once live, copy the app URL back into this README and into your dissertation report.

## Data Sources

See `docs/data_dictionary.md` for full details on each dataset, its source, and status.
