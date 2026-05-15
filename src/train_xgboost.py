import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from xgboost import XGBRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

BASE_DIR    = r"C:\Users\esther basina\OneDrive\Desktop\sales_forecasting_system"
DATA_PATH   = os.path.join(BASE_DIR, 'data', 'processed_data.csv')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
IMAGES_DIR  = os.path.join(BASE_DIR, 'static', 'images')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

print("=" * 60)
print("  SALES FORECASTING SYSTEM — XGBOOST TRAINING")
print("=" * 60)

print("\n[STEP 1] Loading processed dataset...")
df = pd.read_csv(DATA_PATH)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)
print(f"  Rows    : {len(df):,}")
print(f"  Columns : {df.shape[1]}")

print("\n[STEP 2] Selecting features for XGBoost...")

feature_cols = [
    'units_sold',
    'unit_price_inr',
    'profit_margin_pct',
    'temperature_index',
    'competitor_price_index',
    'marketing_spend_k',
    'seasonal_factor',
    'is_holiday_season',
    'lag_1',
    'lag_2',
    'lag_3',
    'lag_4',
    'lag_8',
    'lag_12',
    'rolling_mean_4',
    'rolling_mean_8',
    'rolling_mean_12',
    'rolling_std_4',
    'rolling_max_4',
    'rolling_min_4',
    'revenue_per_unit',
    'profit_per_unit',
    'marketing_efficiency',
    'day_of_week_num',
    'week_of_year',
    'quarter',
    'year_num',
    'month_num2',
    'is_weekend',
    'is_quarter_end',
    'category_encoded',
    'region_encoded',
    'sales_channel_encoded',
    'promotion_type_encoded'
]

target_col = 'total_revenue_inr'

missing_cols = [col for col in feature_cols if col not in df.columns]
if missing_cols:
    print(f"  WARNING: Missing columns: {missing_cols}")
    feature_cols = [col for col in feature_cols if col in df.columns]

print(f"  Target column  : {target_col}")
print(f"  Feature count  : {len(feature_cols)}")
print(f"  Features used  :")
for i, col in enumerate(feature_cols, 1):
    print(f"    {i:2}. {col}")

print("\n[STEP 3] Preparing X and y...")
X = df[feature_cols].copy()
y = df[target_col].copy()

X = X.fillna(X.median())

print(f"  X shape : {X.shape}")
print(f"  y shape : {y.shape}")
print(f"  y min   : Rs.{y.min():,.0f}")
print(f"  y max   : Rs.{y.max():,.0f}")
print(f"  y mean  : Rs.{y.mean():,.0f}")

print("\n[STEP 4] Splitting into train and test sets...")
print("  Using time-based split — NOT random split.")
print("  Why? Because future cannot be used to predict past.")
print("  Train = first 80% of dates, Test = last 20% of dates")

split_index = int(len(df) * 0.80)
X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test  = y.iloc[split_index:]
dates_test = df['date'].iloc[split_index:]

print(f"  Training rows : {len(X_train):,}")
print(f"  Testing rows  : {len(X_test):,}")
print(f"  Train period  : {df['date'].iloc[0].date()} to {df['date'].iloc[split_index-1].date()}")
print(f"  Test period   : {df['date'].iloc[split_index].date()} to {df['date'].iloc[-1].date()}")

print("\n[STEP 5] Training XGBoost model...")
print("  XGBoost parameters explained:")
print("  n_estimators    = 300  → number of trees to build")
print("  max_depth       = 6    → how deep each tree grows")
print("  learning_rate   = 0.05 → how fast model learns (slower = more accurate)")
print("  subsample       = 0.8  → use 80% of data per tree (avoids overfitting)")
print("  colsample       = 0.8  → use 80% of features per tree")
print("  Please wait...")

xgb_model = XGBRegressor(
    n_estimators      = 300,
    max_depth         = 6,
    learning_rate     = 0.05,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    min_child_weight  = 3,
    reg_alpha         = 0.1,
    reg_lambda        = 1.0,
    random_state      = 42,
    n_jobs            = -1,
    verbosity         = 0
)

xgb_model.fit(
    X_train, y_train,
    eval_set              = [(X_train, y_train), (X_test, y_test)],
    verbose               = False
)

print("  XGBoost model trained successfully.")

print("\n[STEP 6] Making predictions...")
y_pred_train = xgb_model.predict(X_train)
y_pred_test  = xgb_model.predict(X_test)

y_pred_train = np.clip(y_pred_train, 0, None)
y_pred_test  = np.clip(y_pred_test,  0, None)

print(f"  Predicted {len(y_pred_test):,} test values")

print("\n[STEP 7] Evaluating XGBoost model performance...")

def mape_score(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask   = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

train_mae  = mean_absolute_error(y_train, y_pred_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
train_mape = mape_score(y_train, y_pred_train)

test_mae   = mean_absolute_error(y_test, y_pred_test)
test_rmse  = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mape  = mape_score(y_test, y_pred_test)
test_acc   = max(0, 100 - test_mape)

print(f"\n  {'Metric':<10} {'Train':>15} {'Test':>15}")
print(f"  {'-'*42}")
print(f"  {'MAE':<10} Rs.{train_mae:>12,.0f} Rs.{test_mae:>12,.0f}")
print(f"  {'RMSE':<10} Rs.{train_rmse:>12,.0f} Rs.{test_rmse:>12,.0f}")
print(f"  {'MAPE':<10} {train_mape:>14.2f}% {test_mape:>14.2f}%")
print(f"\n  Test Accuracy : {test_acc:.2f}%")

if train_mape < test_mape - 10:
    print("\n  WARNING: Model may be slightly overfitting.")
    print("  This is normal — train accuracy is always higher than test.")
else:
    print("\n  Model generalises well. No major overfitting detected.")

print("\n[STEP 8] Cross validation with TimeSeriesSplit...")
print("  TimeSeriesSplit = respects time order during validation")
print("  5 splits means we validate the model 5 different ways")

tscv   = TimeSeriesSplit(n_splits=5)
cv_xgb = XGBRegressor(
    n_estimators     = 300,
    max_depth        = 6,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    random_state     = 42,
    n_jobs           = -1,
    verbosity        = 0
)

cv_scores = cross_val_score(cv_xgb, X, y,
                             cv=tscv,
                             scoring='neg_mean_absolute_error',
                             n_jobs=-1)

cv_mae_scores = -cv_scores
print(f"\n  Cross Validation MAE scores per fold:")
for i, score in enumerate(cv_mae_scores, 1):
    print(f"    Fold {i}: Rs.{score:,.0f}")
print(f"\n  Mean CV MAE : Rs.{cv_mae_scores.mean():,.0f}")
print(f"  Std  CV MAE : Rs.{cv_mae_scores.std():,.0f}")

print("\n[STEP 9] Plotting Actual vs Predicted revenue...")

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(df['date'].iloc[:split_index], y_train,
        color='#2563EB', linewidth=1, label='Training Data', alpha=0.5)
ax.plot(dates_test, y_test.values,
        color='#059669', linewidth=2, label='Actual Revenue (Test)')
ax.plot(dates_test, y_pred_test,
        color='#DC2626', linewidth=2,
        linestyle='--', label='XGBoost Forecast', alpha=0.9)
ax.axvline(x=df['date'].iloc[split_index],
           color='gray', linestyle=':', linewidth=1.5, label='Train/Test Split')
ax.set_title('XGBoost Model — Actual vs Predicted Revenue',
             fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Date')
ax.set_ylabel('Revenue (INR)')
ax.legend(loc='upper left', fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '15_xgboost_forecast.png'), dpi=150)
plt.show()
print("  Saved: 15_xgboost_forecast.png")

print("\n[STEP 10] Plotting feature importance...")

importance_df = pd.DataFrame({
    'feature'   : feature_cols,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=True).tail(15)

fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(importance_df)))
bars = ax.barh(importance_df['feature'], importance_df['importance'],
               color=colors, edgecolor='white')
ax.set_title('XGBoost — Top 15 Feature Importances',
             fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Importance Score')
for bar, val in zip(bars, importance_df['importance']):
    ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '16_feature_importance.png'), dpi=150)
plt.show()
print("  Saved: 16_feature_importance.png")

print("\n[STEP 11] Plotting Actual vs Predicted scatter plot...")

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(y_test, y_pred_test,
           alpha=0.3, color='#2563EB', s=15, label='Predictions')
min_val = min(y_test.min(), y_pred_test.min())
max_val = max(y_test.max(), y_pred_test.max())
ax.plot([min_val, max_val], [min_val, max_val],
        color='#DC2626', linewidth=2, linestyle='--', label='Perfect Prediction')
ax.set_title('Actual vs Predicted — Scatter Plot\n(Closer to red line = better)',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Actual Revenue (INR)')
ax.set_ylabel('Predicted Revenue (INR)')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '17_scatter_actual_vs_predicted.png'), dpi=150)
plt.show()
print("  Saved: 17_scatter_actual_vs_predicted.png")

print("\n[STEP 12] Plotting error distribution...")

errors = y_test.values - y_pred_test

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('XGBoost Forecast Error Analysis', fontsize=14, fontweight='bold')

axes[0].plot(dates_test.values, errors, color='#DC2626', linewidth=1)
axes[0].axhline(y=0, color='black', linestyle='--', linewidth=1)
axes[0].fill_between(range(len(errors)), errors, 0,
                     where=(errors > 0), alpha=0.2, color='#059669')
axes[0].fill_between(range(len(errors)), errors, 0,
                     where=(errors < 0), alpha=0.2, color='#DC2626')
axes[0].set_title('Forecast Errors Over Time')
axes[0].set_xlabel('Test Sample Index')
axes[0].set_ylabel('Error (INR)')

axes[1].hist(errors, bins=40, color='#7C3AED', edgecolor='white', alpha=0.8)
axes[1].axvline(x=0, color='black', linestyle='--', linewidth=1.5)
axes[1].axvline(x=np.mean(errors), color='#DC2626',
                linestyle='--', linewidth=1.5,
                label=f'Mean error: Rs.{np.mean(errors):,.0f}')
axes[1].set_title('Error Distribution')
axes[1].set_xlabel('Error (INR)')
axes[1].set_ylabel('Frequency')
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '18_xgboost_errors.png'), dpi=150)
plt.show()
print("  Saved: 18_xgboost_errors.png")

print("\n[STEP 13] Saving XGBoost model and metrics...")

xgb_metrics = {
    'model_name'  : 'XGBoost',
    'train_mae'   : round(train_mae,  2),
    'train_rmse'  : round(train_rmse, 2),
    'train_mape'  : round(train_mape, 2),
    'test_mae'    : round(test_mae,   2),
    'test_rmse'   : round(test_rmse,  2),
    'test_mape'   : round(test_mape,  2),
    'accuracy'    : round(test_acc,   2),
    'cv_mae_mean' : round(cv_mae_scores.mean(), 2),
    'cv_mae_std'  : round(cv_mae_scores.std(),  2),
    'train_size'  : len(X_train),
    'test_size'   : len(X_test),
    'n_features'  : len(feature_cols),
    'feature_cols': feature_cols
}

joblib.dump(xgb_model,   os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
joblib.dump(xgb_metrics, os.path.join(MODELS_DIR, 'xgboost_metrics.pkl'))

print("  Saved: models/xgboost_model.pkl")
print("  Saved: models/xgboost_metrics.pkl")

print("\n" + "=" * 60)
print("  XGBOOST TRAINING COMPLETE — SUMMARY")
print("=" * 60)
print(f"  Model          : XGBoost Regressor")
print(f"  Trees built    : 300")
print(f"  Features used  : {len(feature_cols)}")
print(f"  Training rows  : {len(X_train):,}")
print(f"  Testing rows   : {len(X_test):,}")
print(f"  Test MAE       : Rs.{test_mae:,.0f}")
print(f"  Test RMSE      : Rs.{test_rmse:,.0f}")
print(f"  Test MAPE      : {test_mape:.2f}%")
print(f"  Accuracy       : {test_acc:.2f}%")
print(f"  CV MAE Mean    : Rs.{cv_mae_scores.mean():,.0f}")
print("=" * 60)
print("  XGBoost model saved. Ready for model comparison.")