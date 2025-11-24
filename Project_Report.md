
# Project Report — Sales Forecasting Hybrid (Abstract + Methodology)

## Abstract
This project builds a hybrid sales forecasting system combining time-series forecasting (Prophet) and deep learning (LSTM) to predict short-term sales for e-commerce products with additional influence from a stock-index styled external feature. The dataset includes daily sales per store-product, promotions, price, ratings, and a synthetic stock_index representing market/consumer confidence.

## Methodology
1. Data preprocessing:
   - Aggregate or model per time series (store+product)
   - Handle promotions, price changes, and external regressors (stock_index)
2. Prophet:
   - Good at capturing seasonality and trend; include stock_index as regressors
3. LSTM:
   - Capture non-linear temporal dependencies; train on scaled aggregate or per series
4. Blending:
   - Weighted average or meta-learner combining Prophet and LSTM predictions
5. Evaluation:
   - Use MAE, RMSE, MAPE; backtest using rolling-origin evaluation

## Deliverables
- Predictions CSV for next N days (used in Power BI)
- Jupyter/Python code to reproduce training & predictions
- Power BI dashboard integrating actual vs predicted and scenario analysis

## Further Improvements
- Per-product hierarchical time-series forecasting (HTS)
- Uncertainty quantification (prediction intervals)
- Use Transformer-based time-series models for improved accuracy
