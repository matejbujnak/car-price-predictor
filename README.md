# Car Price Predictor

Machine learning pipeline that predicts used car prices from listings scraped off [autobazar.eu](https://www.autobazar.eu) (Slovak/Czech car marketplace).

Built as an end-to-end portfolio project: data collection → EDA → feature engineering → model training → hyperparameter tuning → evaluation.

## Results

Trained on ~21,000 multi-make listings. Best model (tuned LightGBM):

| Metric | Value |
|--------|-------|
| R² | ~0.95 |
| MAE | ~900 € |
| Within ±20% | ~85% |

## Tech stack

Python · pandas · scikit-learn · XGBoost · LightGBM · CatBoost · matplotlib · seaborn

## Pipeline

1. **EDA** — price distribution, price vs year / mileage / fuel / body type, correlation heatmap
2. **Cleaning** — deduplication, outlier removal, fuel/transmission/body type normalization
3. **Feature engineering** — `car_age`, `log_mileage`, `mileage_per_year`, `power_per_cc`, `log_power`
4. **Modeling** — log-price target, sklearn Pipeline with median imputation + StandardScaler + OneHotEncoder, 5-fold CV across Ridge / Random Forest / XGBoost / LightGBM
5. **Tuning** — RandomizedSearchCV (100 iterations) on best model
6. **CatBoost** — native categorical feature handling, early stopping at 3000 iterations
7. **Ensemble** — log-space blend of tuned LightGBM + CatBoost
8. **Evaluation** — MAE, RMSE, MAPE, R², cumulative error plot, actual vs predicted, feature importance

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# Full pipeline — trains all models, saves figures to figures/
python car_price_predictor.py
```

Figures are saved to `figures/`, trained model to `models/lgb_tuned.joblib`.

Data (`data/listings.csv`) is not included in this repo — use [car-listing-collector](https://github.com/peterstachura/car-listing-collector) to collect it.

## Project structure

```
car_price_predictor.py    # Full pipeline as a runnable script
notebooks/
  car_price_predictor.ipynb  # Same pipeline as interactive notebook
requirements.txt
```
