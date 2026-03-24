# Retail Demand Forecasting with Gradient Boosting

This project develops a machine learning approach for **daily retail demand forecasting**, using structured transactional, calendar, and pricing data from the M5 dataset. The objective is to build a model that captures short-term demand dynamics and improves over simple seasonal baselines.

The focus is on extracting predictive signal from recent demand patterns, calendar effects, and price information using a robust tabular modeling approach.

---

## Overview

Accurate demand forecasting is central to inventory planning, pricing, and supply chain decisions. In this setting, demand exhibits strong temporal structure:

- short-term autocorrelation (recent demand levels matter)
- weekly seasonality (day-of-week effects)
- event-driven variation (holidays, promotions)
- price sensitivity

This project models these effects using engineered features and a gradient boosting model, evaluated under realistic rolling validation.

---

## Approach

The task is addressed through a structured pipeline:

1. **Data preparation**  
   Raw sales, calendar, and price data are combined into a unified time-indexed panel, with one series per `(store, item)` pair.

2. **Feature engineering**  
   Predictive features are constructed from:
   - lagged demand (e.g., 1-day, 7-day, 28-day)
   - rolling statistics (moving averages and variability)
   - calendar signals (weekday, events)
   - price history and short-term changes  

   All features are built with strict temporal alignment to avoid information leakage.

3. **Modeling and evaluation**  
   A gradient-boosted tree model (XGBoost) is trained and evaluated using rolling 28-day validation windows.  
   Performance is compared against a seasonal naive baseline.

4. **Analysis**  
   Model behavior is examined through:
   - fold-level performance
   - feature importance
   - forecast vs. actual comparisons
   - error distribution

---

## Results

The model is evaluated on rolling validation windows and compared to a seasonal naive baseline.

**Aggregate validation performance:**

- XGBoost MAE: `6.351`  
- XGBoost RMSE: `9.505`  
- XGBoost WAPE: `0.314`  

- Seasonal naive MAE: `8.580`  
- Seasonal naive RMSE: `13.344`  
- Seasonal naive WAPE: `0.424`  

The model achieves a consistent improvement over the baseline across all metrics, indicating that learned features capture meaningful predictive structure beyond simple repetition.

---

## Model Performance

### Validation performance across folds

![Fold metrics](results/figures/fold_metrics.png)

Performance is stable across validation windows, suggesting that the model generalizes well over time.

---

### Feature importance

![Feature importance](results/figures/feature_importance_top15.png)

Key drivers of prediction:

- recent demand levels (lags and rolling averages)
- weekly structure (day-of-week effects)
- price-related features with moderate influence

Demand history is the dominant signal, with calendar effects providing additional structure.

---

### Forecast behavior

![Forecast vs actual series 1](results/figures/forecast_vs_actual_series_1.png)

![Forecast vs actual series 2](results/figures/forecast_vs_actual_series_2.png)

The model tracks both level and weekly seasonality effectively, while smoothing some sharp fluctuations — a typical trade-off for tree-based models trained on lag features.

---

### Error distribution

![Error distribution](results/figures/error_distribution.png)

Most predictions are close to observed values, with larger errors concentrated in periods of abrupt demand changes.

---


## Reproducibility

### Dataset:
This project uses the Kaggle M5 Forecasting dataset. Download the dataset and place the files under: datasets/m5-forecasting-accuracy/

Required files:

- `sales_train_validation.csv`
- `calendar.csv`
- `sell_prices.csv`

### Environment

Required Python packages: pandas, numpy, pyarrow, pyyaml, xgboost, matplotlib 

### Running the pipeline
Once data and dependencies are available, the full pipeline can be reproduced by running:

```bash
python -m src.build_panel --config configs/base.yaml
python -m src.build_modeling_dataset --config configs/base.yaml
python -m src.train_gbm --config configs/base.yaml
```
The analysis notebook (notebooks/analysis.ipynb) contains the code used to produce the figures shown above.


## Notes
- The current setup focuses on a structured subset of the dataset for efficient experimentation
- The same pipeline can be extended to larger subsets or the full dataset
- Additional improvements could include hyperparameter tuning or alternative model classes