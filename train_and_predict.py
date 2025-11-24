
"""
train_and_predict.py

End-to-end script (notebook-style) for:
Combined E-commerce + Stock-style Time-Series Sales Forecasting
Hybrid approach: Prophet + LSTM ensemble/hybrid

Files in this package:
- ecom_stock_hybrid_dataset.csv    : the synthetic dataset (daily sales per store-product)
- predictions_sample.csv           : example output file with future predictions
- README.md                        : project instructions
- PowerBI_instructions.md          : how to use predictions in Power BI
- Project_Report.md                : abstract and evaluation
- ecom_stock_hybrid_project.zip    : this package

Notes:
- This script is a runnable guide. It trains Prophet per time-series (store+product),
  trains an LSTM on aggregated data, and shows how to combine (blend) predictions.
- For large data you may want to train per product or use more compute.
- Requires: pandas, numpy, prophet (or fbprophet), tensorflow (or keras), scikit-learn, matplotlib
  Install e.g.: pip install pandas numpy prophet tensorflow scikit-learn matplotlib

This script intentionally focuses on clarity and reproducibility for academic projects.
"""

import os
import pandas as pd
import numpy as np
from datetime import timedelta

# Paths
DATA_PATH = 'ecom_stock_hybrid_dataset.csv'
OUTPUT_PRED = 'predictions_output.csv'

# Load dataset
df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print("Loaded dataset rows:", len(df))

# Example: aggregate to daily total sales across all stores/products to train an LSTM and Prophet baseline
agg = df.groupby('date').agg({
    'sales':'sum',
    'stock_index':'mean'
}).reset_index().rename(columns={'sales':'total_sales'})

# Simple Prophet workflow (per aggregate time series)
try:
    from prophet import Prophet
except Exception as e:
    print("Prophet not installed or import failed. Install with: pip install prophet")
    Prophet = None

if Prophet:
    ps = agg[['date','total_sales']].rename(columns={'date':'ds','total_sales':'y'})
    m = Prophet(daily_seasonality=True, yearly_seasonality=True)
    m.fit(ps)
    future = m.make_future_dataframe(periods=90)
    forecast = m.predict(future)
    prophet_pred = forecast[['ds','yhat']].rename(columns={'ds':'date','yhat':'prophet_pred'})
    prophet_pred.to_csv('prophet_aggregate_forecast.csv', index=False)
    print("Prophet aggregate forecast saved to prophet_aggregate_forecast.csv")
else:
    print("Skipping Prophet part.")

# Simple LSTM pipeline (example)
try:
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense
    from tensorflow.keras.callbacks import EarlyStopping
except Exception as e:
    print("LSTM-related libraries not available. Install tensorflow and scikit-learn to run LSTM.")
    Sequential = None

if Sequential:
    series = agg[['date','total_sales']].set_index('date')
    series.index = pd.to_datetime(series.index)
    values = series['total_sales'].values.reshape(-1,1).astype('float32')
    scaler = MinMaxScaler(feature_range=(0,1))
    values_scaled = scaler.fit_transform(values)

    # create supervised dataset
    def create_dataset(dataset, look_back=14):
        X, Y = [], []
        for i in range(len(dataset)-look_back):
            X.append(dataset[i:(i+look_back),0])
            Y.append(dataset[i+look_back,0])
        return np.array(X), np.array(Y)

    look_back = 14
    X, Y = create_dataset(values_scaled, look_back)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # train/test split
    split = int(len(X)*0.85)
    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]

    model = Sequential()
    model.add(LSTM(64, input_shape=(look_back,1), return_sequences=False))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    model.fit(X_train, Y_train, epochs=50, batch_size=32, validation_data=(X_test,Y_test), callbacks=[es])

    # forecast next 90 days by rolling prediction
    last_window = values_scaled[-look_back:].reshape(1,look_back,1)
    preds_scaled = []
    window = last_window.copy()
    for i in range(90):
        p = model.predict(window)
        preds_scaled.append(p[0,0])
        # append and roll
        new_row = np.array(p).reshape(1,1,1)
        window = np.concatenate([window[:,1:,:], new_row], axis=1)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1,1)).flatten()
    lstm_future_dates = pd.date_range(series.index.max()+timedelta(days=1), periods=90, freq='D')
    lstm_df = pd.DataFrame({'date':lstm_future_dates, 'lstm_pred':preds})
    lstm_df.to_csv('lstm_aggregate_forecast.csv', index=False)
    print("LSTM aggregate forecast saved to lstm_aggregate_forecast.csv")
else:
    print("Skipping LSTM part.")

# --- Blending (Hybrid) Strategy ---
# If both Prophet and LSTM outputs exist, blend by weighted average or meta-learner
if os.path.exists('prophet_aggregate_forecast.csv') and os.path.exists('lstm_aggregate_forecast.csv'):
    p = pd.read_csv('prophet_aggregate_forecast.csv', parse_dates=['date']).set_index('date')
    l = pd.read_csv('lstm_aggregate_forecast.csv', parse_dates=['date']).set_index('date')
    merged = p.join(l, how='outer').dropna()
    merged['blend_pred'] = 0.4*merged['prophet_pred'] + 0.6*merged['lstm_pred']
    merged.reset_index().to_csv(OUTPUT_PRED, index=False)
    print(f"Blended predictions saved to {OUTPUT_PRED}")
else:
    print("Need both prophet and lstm outputs to blend. Provide either to proceed.")
