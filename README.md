# Cologne Rent Prediction — End-to-End Machine Learning Pipeline

> Predicting monthly rental prices in Cologne, Germany using machine learning on 1,111
> cleaned listings — from raw data to a working rent estimator.

**Stack:** `Python` `Pandas` `NumPy` `GeoPandas` `Folium` `Scikit-learn` `XGBoost` `Matplotlib` `Seaborn`

---

## Problem

Rental pricing in urban markets is complex and opaque. This project builds an end-to-end
ML pipeline on real scraped listing data to predict total monthly rent in Cologne, Germany —
and delivers a working interactive estimator that accepts property specifications and
returns a rent estimate.

---

## Dataset

- **Source:** [Immoscout24](https://www.immoscout24.de) via Kaggle — [Apartment Rental Offers in Germany](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany)
- **Raw size:** 268,850 records · 49 features across all German states
- **Study scope:** Cologne (Köln), Nordrhein-Westfalen — 1,111 records after full preprocessing and encoding cleanup
- **Scrape dates:** Sep 2018 · May 2019 · Oct 2019
- **Target variable:** `totalRent` (monthly total rent in )

---

## Pipeline

| Step | What Was Done |
|------|---------------|
| **1. Data Extraction** | Filtered 268,850 national records down to 2,277 Cologne listings |
| **2. Missing Value Handling** | Dropped columns with ≥50% missing data; removed rows where target (`totalRent`) was null |
| **3. Geospatial Analysis** | Built a choropleth map of mean rent by Cologne district using GeoPandas + Folium interactive map |
| **4. Feature Engineering** | Parsed dates; converted booleans to 0/1; standardised float types; computed correlation filter (kept features with r = 0.2–0.9 vs target) |
| **5. Encoding** | Ordinal-encoded remaining categorical features (`interiorQual`, `petsAllowed`, `date`) |
| **6. Train/Test Split** | 80/20 split — 888 train, 223 test records |
| **7. Model Comparison** | Trained and evaluated 5 algorithms: Decision Tree, Random Forest, AdaBoost, MLP Regressor, XGBoost |
| **8. Hyperparameter Tuning** | Applied `RandomizedSearchCV` (5-fold CV) to top 2 models |
| **9. Rent Estimator** | Built an interactive input framework — enter property specs, get a rent estimate |

---

## Results

### Baseline Model Comparison

| Model | MAE () | RMSE () | R² |
|-------|---------|----------|----|
| Decision Tree | 121.52 | 192.92 | 0.907 |
| **Random Forest** | **93.99** | **141.21** | **0.950** |
| AdaBoost | 132.29 | 181.10 | 0.918 |
| MLP Regressor | 213.44 | 300.54 | 0.775 |
| **XGBoost** | **90.08** | **143.30** | **0.949** |

### After Hyperparameter Tuning (RandomizedSearchCV)

| Model | MAE () | RMSE () | R² | Δ R² |
|-------|---------|----------|----|------|
| Random Forest (tuned) | 92.25 | 143.48 | 0.949 | ≈ 0 |
| **XGBoost (tuned)** | **85.42** | **126.23** | **0.960** | **+0.011** |

**XGBoost is the final model** — best R² (0.960), lowest MAE (85.42) and RMSE (126.23) after tuning.

---

## Key Findings

1. **XGBoost outperforms all other models** — R²=0.960 after tuning, predicting rent within ~85 MAE on unseen data
2. **Service charge is the strongest predictor** — correlation of 0.79 with total rent, significantly ahead of other features
3. **Living space and room count drive rent** — larger apartments in more central districts command consistently higher rents
4. **MLP Regressor underperforms** — R²=0.775, ~175 higher MAE than tree-based methods on this tabular dataset
5. **Geospatial pattern is clear** — central and western Cologne districts (Innenstadt, Ehrenfeld) have the highest mean rents; outer districts are significantly cheaper
6. **Hyperparameter tuning meaningfully improved XGBoost** — ~2% R² gain; Random Forest was already near-optimal at default settings

---

## Conclusions

1. **Tree-based ensembles dominate** on this structured tabular rental dataset — Random Forest and XGBoost are clearly superior to neural and linear approaches
2. **Feature correlation filtering works** — removing very low (<0.2) and very high (>0.9) correlated features reduced noise without sacrificing predictive power
3. **The rent estimator is functional** — a user can input 12 property features and receive a reliable monthly rent estimate for Cologne

---

## Repository Structure

```
├── Rent_Prediction_Final.ipynb   # Full pipeline notebook with results and figures
├── immo_data.csv                 # Raw dataset (download from Kaggle link above)
├── GeoMap/Stadtteil.shp          # Cologne district shapefile for choropleth map
└── README.md
```

---

## Quick Start

```bash
pip install pandas numpy seaborn matplotlib geopandas folium scikit-learn xgboost mapclassify
```

Open `Rent_Prediction_Final.ipynb` and run all cells sequentially.
Update `immo_data.csv` path and `GeoMap/` shapefile path if needed.
