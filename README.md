# 🌊 Bihar Flood Sentinel – flood forecasting with Random Forest (Streamlit)

Forecasts river-flood occurrence and peak level **1, 2 and 3 days ahead** (plus a 7-day early warning)
for Bihar river-gauge stations, using **Random Forest** models.

## Run
```bash
pip install -r requirements.txt
python train_model.py        # trains the Random Forest models (one time, a few minutes)
streamlit run app.py
```
The cleaned data is already in `artifacts/`, so no raw CSV is needed for training.

## Rebuild the cleaned data from the raw CSV (optional)
```bash
python prepare_data.py path/to/Bihar_Unified_Rainfall_WaterLevel_Dataset.csv [official_levels.csv]
python train_model.py
```

## Files
| File | Purpose |
|---|---|
| `app.py` / `style.css` | Streamlit dashboard (unchanged UI) |
| `flood_core.py` | Cleaning, features, and the Random Forest model definitions |
| `train_model.py` | Trains + evaluates the Random Forest models (chronological split) |
| `prepare_data.py` | Raw CSV → cleaned daily features + rainfall tables |
| `artifacts/` | Cleaned data (models/metrics are written here by `train_model.py`) |

## Models
* **Classifier** – `RandomForestClassifier` (class-balanced) → flood yes/no at +1, +2, +3 days and "any flood in next 7 days".
* **Regressor** – `RandomForestRegressor` → expected change in water level.
* Split: train ≤ 2023, validation 2024 (alert threshold tuning), test 2025 → 2026. Final models are refit on all data.

Not an official warning system.

## Using official danger levels (recommended)
Fill `official_levels_TEMPLATE.csv`, save it as `official_levels.csv`, then run `prepare_data.py` and `train_model.py`.
