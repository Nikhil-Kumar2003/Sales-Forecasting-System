import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASE_DIR   = r"C:\Users\esther basina\OneDrive\Desktop\sales_forecasting_system"
DATA_PATH  = os.path.join(BASE_DIR, 'data', 'processed_data.csv')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
IMAGES_DIR = os.path.join(BASE_DIR, 'static', 'images')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

print("=" * 60)
print("  SALES FORECASTING SYSTEM — ARIMA TRAINING")
print("=" * 60)

print("\n[STEP 1] Loading processed dataset...")
df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])
print(f"  Rows    : {len(df):,}")
print(f"  Columns : {df.shape[1]}")

print("\n[STEP 2] Aggregating weekly total revenue...")
weekly = df.groupby('date')['total_revenue_inr'].sum().reset_index()
weekly.columns = ['date', 'revenue']
weekly = weekly.sort_values('date').reset_index(drop=True)
print(f"  Weekly data points : {len(weekly)}")
print(f"  Date range         : {weekly['date'].min().date()} to {weekly['date'].max().date()}")
print(f"  Min revenue        : Rs.{weekly['revenue'].min():,.0f}")
print(f"  Max revenue        : Rs.{weekly['revenue'].max():,.0f}")
print(f"  Mean revenue       : Rs.{weekly['revenue'].mean():,.0f}")

print("\n[STEP 3] Checking if data is stationary (ADF Test)...")
print("  What is stationarity?")
print("  A stationary series has constant mean and variance over time.")
print("  ARIMA requires stationary data.")

adf_result = adfuller(weekly['revenue'])
print(f"\n  ADF Statistic : {adf_result[0]:.4f}")
print(f"  p-value       : {adf_result[1]:.4f}")

if adf_result[1] < 0.05:
    print("  Result        : Data IS stationary (p < 0.05). Good!")
    print("  We will use d=0 in ARIMA.")
    d_value = 0
else:
    print("  Result        : Data is NOT stationary (p >= 0.05).")
    print("  We will difference the data using d=1 in ARIMA.")
    d_value = 1

print("\n[STEP 4] Plotting ACF and PACF to understand p and q...")
print("  ACF  = AutoCorrelation Function  → helps choose q")
print("  PACF = Partial AutoCorrelation   → helps choose p")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('ACF and PACF Plots for ARIMA Parameter Selection',
             fontsize=14, fontweight='bold')

plot_acf(weekly['revenue'], lags=30, ax=axes[0], color='#2563EB')
axes[0].set_title('AutoCorrelation Function (ACF)')
axes[0].set_xlabel('Lags (weeks)')

plot_pacf(weekly['revenue'], lags=30, ax=axes[1], color='#7C3AED')
axes[1].set_title('Partial AutoCorrelation Function (PACF)')
axes[1].set_xlabel('Lags (weeks)')

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '11_acf_pacf.png'), dpi=150)
plt.show()
print("  Saved: 11_acf_pacf.png")

print("\n[STEP 5] Splitting data into train and test sets...")
print("  We use 80% data for training and 20% for testing.")
print("  This is like studying 80% of a book and testing on the rest.")

split_index = int(len(weekly) * 0.80)
train_data  = weekly['revenue'][:split_index]
test_data   = weekly['revenue'][split_index:]
train_dates = weekly['date'][:split_index]
test_dates  = weekly['date'][split_index:]

print(f"  Training samples : {len(train_data)}")
print(f"  Testing samples  : {len(test_data)}")
print(f"  Train period     : {train_dates.iloc[0].date()} to {train_dates.iloc[-1].date()}")
print(f"  Test period      : {test_dates.iloc[0].date()} to {test_dates.iloc[-1].date()}")

print("\n[STEP 6] Training ARIMA(2, 1, 2) model...")
print("  p=2 means look at 2 previous time steps")
print("  d=1 means difference the series once to make it stationary")
print("  q=2 means use 2 lagged forecast errors")
print("  Please wait — this may take 1-2 minutes...")

arima_model = ARIMA(train_data, order=(2, 1, 2))
arima_result = arima_model.fit()

print("\n  ARIMA Model Summary:")
print(f"  AIC  : {arima_result.aic:.2f}  (lower is better)")
print(f"  BIC  : {arima_result.bic:.2f}  (lower is better)")

print("\n[STEP 7] Making predictions on test data...")
predictions_arima = arima_result.forecast(steps=len(test_data))
predictions_arima = np.array(predictions_arima)

predictions_arima = np.clip(predictions_arima, 0, None)

print(f"  Predicted {len(predictions_arima)} weekly revenue values")

print("\n[STEP 8] Evaluating ARIMA model performance...")

def mean_absolute_percentage_error(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

mae  = mean_absolute_error(test_data, predictions_arima)
rmse = np.sqrt(mean_squared_error(test_data, predictions_arima))
mape = mean_absolute_percentage_error(test_data, predictions_arima)
accuracy = max(0, 100 - mape)

print(f"\n  MAE      : Rs.{mae:,.0f}")
print(f"  RMSE     : Rs.{rmse:,.0f}")
print(f"  MAPE     : {mape:.2f}%")
print(f"  Accuracy : {accuracy:.2f}%")
print("\n  What do these mean?")
print(f"  MAE  = On average, predictions are off by Rs.{mae:,.0f}")
print(f"  RMSE = Penalises large errors more. Rs.{rmse:,.0f}")
print(f"  MAPE = Predictions are {mape:.1f}% away from actual on average")
print(f"  Accuracy = Model is {accuracy:.1f}% accurate")

print("\n[STEP 9] Plotting Actual vs Predicted revenue...")

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(train_dates, train_data, color='#2563EB',
        linewidth=1.5, label='Training Data', alpha=0.8)
ax.plot(test_dates, test_data, color='#059669',
        linewidth=2, label='Actual Revenue (Test)', alpha=0.9)
ax.plot(test_dates, predictions_arima, color='#DC2626',
        linewidth=2, label='ARIMA Forecast', linestyle='--', alpha=0.9)

ax.axvline(x=test_dates.iloc[0], color='gray',
           linestyle=':', linewidth=1.5, label='Train/Test Split')

ax.set_title('ARIMA Model — Actual vs Predicted Weekly Revenue',
             fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Date')
ax.set_ylabel('Revenue (INR)')
ax.legend(loc='upper left', fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '12_arima_forecast.png'), dpi=150)
plt.show()
print("  Saved: 12_arima_forecast.png")

print("\n[STEP 10] Plotting forecast error distribution...")

errors = test_data.values - predictions_arima

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('ARIMA Forecast Error Analysis', fontsize=14, fontweight='bold')

axes[0].plot(test_dates, errors, color='#DC2626', linewidth=1.5)
axes[0].axhline(y=0, color='black', linestyle='--', linewidth=1)
axes[0].fill_between(test_dates, errors, 0,
                     where=(errors > 0), alpha=0.2, color='#059669',
                     label='Over-prediction')
axes[0].fill_between(test_dates, errors, 0,
                     where=(errors < 0), alpha=0.2, color='#DC2626',
                     label='Under-prediction')
axes[0].set_title('Forecast Error Over Time')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Error (INR)')
axes[0].legend()
axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)

axes[1].hist(errors, bins=25, color='#7C3AED', edgecolor='white')
axes[1].axvline(x=0, color='black', linestyle='--', linewidth=1.5)
axes[1].set_title('Error Distribution (should be centred at 0)')
axes[1].set_xlabel('Forecast Error (INR)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '13_arima_errors.png'), dpi=150)
plt.show()
print("  Saved: 13_arima_errors.png")

print("\n[STEP 11] Generating 12-week future forecast...")

full_model  = ARIMA(weekly['revenue'], order=(2, 1, 2))
full_result = full_model.fit()

forecast_steps  = 12
future_forecast = full_result.forecast(steps=forecast_steps)
future_forecast = np.clip(future_forecast, 0, None)

last_date    = weekly['date'].max()
future_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1),
                              periods=forecast_steps, freq='W')

future_df = pd.DataFrame({
    'date'           : future_dates,
    'forecasted_revenue': future_forecast
})

print("\n  12-Week Future Forecast:")
print(f"  {'Week':<6} {'Date':<15} {'Forecasted Revenue':>20}")
print("  " + "-" * 43)
for i, row in future_df.iterrows():
    print(f"  {i+1:<6} {str(row['date'].date()):<15} Rs.{row['forecasted_revenue']:>15,.0f}")

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(weekly['date'], weekly['revenue'],
        color='#2563EB', linewidth=1.5, label='Historical Revenue', alpha=0.8)
ax.plot(future_dates, future_forecast,
        color='#DC2626', linewidth=2.5, marker='o', markersize=6,
        label='12-Week ARIMA Forecast', linestyle='--')
ax.fill_between(future_dates,
                future_forecast * 0.90,
                future_forecast * 1.10,
                alpha=0.15, color='#DC2626', label='±10% Confidence Band')
ax.axvline(x=last_date, color='gray', linestyle=':', linewidth=1.5,
           label='Forecast Start')
ax.set_title('ARIMA — 12-Week Future Revenue Forecast',
             fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Date')
ax.set_ylabel('Revenue (INR)')
ax.legend(loc='upper left', fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '14_arima_future_forecast.png'), dpi=150)
plt.show()
print("  Saved: 14_arima_future_forecast.png")

print("\n[STEP 12] Saving ARIMA model and results...")

arima_metrics = {
    'model_name' : 'ARIMA(2,1,2)',
    'mae'        : round(mae, 2),
    'rmse'       : round(rmse, 2),
    'mape'       : round(mape, 2),
    'accuracy'   : round(accuracy, 2),
    'aic'        : round(arima_result.aic, 2),
    'bic'        : round(arima_result.bic, 2),
    'train_size' : len(train_data),
    'test_size'  : len(test_data)
}

joblib.dump(full_result,   os.path.join(MODELS_DIR, 'arima_model.pkl'))
joblib.dump(arima_metrics, os.path.join(MODELS_DIR, 'arima_metrics.pkl'))
future_df.to_csv(os.path.join(BASE_DIR, 'data', 'arima_forecast.csv'), index=False)

print("  Saved: models/arima_model.pkl")
print("  Saved: models/arima_metrics.pkl")
print("  Saved: data/arima_forecast.csv")

print("\n" + "=" * 60)
print("  ARIMA TRAINING COMPLETE — SUMMARY")
print("=" * 60)
print(f"  Model          : ARIMA(2, 1, 2)")
print(f"  Training rows  : {len(train_data)}")
print(f"  Testing rows   : {len(test_data)}")
print(f"  MAE            : Rs.{mae:,.0f}")
print(f"  RMSE           : Rs.{rmse:,.0f}")
print(f"  MAPE           : {mape:.2f}%")
print(f"  Accuracy       : {accuracy:.2f}%")
print(f"  Future weeks   : 12")
print("=" * 60)
print("  ARIMA model trained and saved. Ready for XGBoost.")