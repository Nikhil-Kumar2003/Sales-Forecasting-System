import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

BASE_DIR   = r"C:\Users\esther basina\OneDrive\Desktop\sales_forecasting_system"
MODELS_DIR = os.path.join(BASE_DIR, 'models')
IMAGES_DIR = os.path.join(BASE_DIR, 'static', 'images')
DATA_DIR   = os.path.join(BASE_DIR, 'data')

os.makedirs(IMAGES_DIR, exist_ok=True)

print("=" * 60)
print("  SALES FORECASTING SYSTEM — MODEL EVALUATION")
print("=" * 60)

print("\n[STEP 1] Loading saved model metrics...")

arima_metrics = joblib.load(os.path.join(MODELS_DIR, 'arima_metrics.pkl'))
xgb_metrics   = joblib.load(os.path.join(MODELS_DIR, 'xgboost_metrics.pkl'))

print("  ARIMA metrics loaded successfully")
print("  XGBoost metrics loaded successfully")

print("\n[STEP 2] Side-by-side model comparison...")

print("\n" + "=" * 62)
print(f"  {'Metric':<20} {'ARIMA':>18} {'XGBoost':>18}")
print("  " + "-" * 58)
print(f"  {'MAE':<20} Rs.{arima_metrics['mae']:>14,.0f} Rs.{xgb_metrics['test_mae']:>14,.0f}")
print(f"  {'RMSE':<20} Rs.{arima_metrics['rmse']:>14,.0f} Rs.{xgb_metrics['test_rmse']:>14,.0f}")
print(f"  {'MAPE':<20} {arima_metrics['mape']:>17.2f}% {xgb_metrics['test_mape']:>17.2f}%")
print(f"  {'Accuracy':<20} {arima_metrics['accuracy']:>17.2f}% {xgb_metrics['accuracy']:>17.2f}%")
print(f"  {'Train Size':<20} {arima_metrics['train_size']:>18,} {xgb_metrics['train_size']:>18,}")
print(f"  {'Test Size':<20} {arima_metrics['test_size']:>18,} {xgb_metrics['test_size']:>18,}")
print("=" * 62)

if xgb_metrics['accuracy'] >= arima_metrics['accuracy']:
    best_model = 'XGBoost'
    best_acc   = xgb_metrics['accuracy']
    best_mape  = xgb_metrics['test_mape']
    best_mae   = xgb_metrics['test_mae']
else:
    best_model = 'ARIMA'
    best_acc   = arima_metrics['accuracy']
    best_mape  = arima_metrics['mape']
    best_mae   = arima_metrics['mae']

print(f"\n  WINNER : {best_model}")
print(f"  Best Accuracy : {best_acc:.2f}%")
print(f"  Best MAPE     : {best_mape:.2f}%")
print(f"  Best MAE      : Rs.{best_mae:,.0f}")

print("\n[STEP 3] Plotting accuracy comparison bar chart...")

models    = ['ARIMA(2,1,2)', 'XGBoost']
accuracy  = [arima_metrics['accuracy'], xgb_metrics['accuracy']]
mape_vals = [arima_metrics['mape'],     xgb_metrics['test_mape']]
mae_vals  = [arima_metrics['mae'],      xgb_metrics['test_mae']]
rmse_vals = [arima_metrics['rmse'],     xgb_metrics['test_rmse']]

colors      = ['#7C3AED', '#2563EB']
best_color  = ['#DC2626' if m == best_model else '#94A3B8'
               for m in ['ARIMA(2,1,2)', 'XGBoost']]

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Model Comparison — ARIMA vs XGBoost',
             fontsize=16, fontweight='bold', y=1.01)

bars0 = axes[0, 0].bar(models, accuracy, color=colors,
                        edgecolor='white', width=0.45)
for bar, val in zip(bars0, accuracy):
    axes[0, 0].text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.3,
                    f'{val:.2f}%', ha='center',
                    fontsize=12, fontweight='bold')
axes[0, 0].set_title('Accuracy (%) — Higher is Better',
                      fontsize=12, fontweight='bold')
axes[0, 0].set_ylabel('Accuracy (%)')
axes[0, 0].set_ylim(0, 110)
axes[0, 0].axhline(y=80, color='gray', linestyle='--',
                    linewidth=1, alpha=0.5, label='80% threshold')
axes[0, 0].legend(fontsize=9)

bars1 = axes[0, 1].bar(models, mape_vals, color=colors,
                        edgecolor='white', width=0.45)
for bar, val in zip(bars1, mape_vals):
    axes[0, 1].text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    f'{val:.2f}%', ha='center',
                    fontsize=12, fontweight='bold')
axes[0, 1].set_title('MAPE (%) — Lower is Better',
                      fontsize=12, fontweight='bold')
axes[0, 1].set_ylabel('MAPE (%)')

bars2 = axes[1, 0].bar(models, mae_vals, color=colors,
                        edgecolor='white', width=0.45)
for bar, val in zip(bars2, mae_vals):
    axes[1, 0].text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(mae_vals) * 0.01,
                    f'Rs.{val:,.0f}', ha='center',
                    fontsize=11, fontweight='bold')
axes[1, 0].set_title('MAE (INR) — Lower is Better',
                      fontsize=12, fontweight='bold')
axes[1, 0].set_ylabel('MAE (INR)')

bars3 = axes[1, 1].bar(models, rmse_vals, color=colors,
                        edgecolor='white', width=0.45)
for bar, val in zip(bars3, rmse_vals):
    axes[1, 1].text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(rmse_vals) * 0.01,
                    f'Rs.{val:,.0f}', ha='center',
                    fontsize=11, fontweight='bold')
axes[1, 1].set_title('RMSE (INR) — Lower is Better',
                      fontsize=12, fontweight='bold')
axes[1, 1].set_ylabel('RMSE (INR)')

for ax in axes.flat:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '19_model_comparison.png'), dpi=150)
plt.show()
print("  Saved: 19_model_comparison.png")

print("\n[STEP 4] Plotting radar chart for model comparison...")

categories  = ['Accuracy', 'Low MAPE', 'Low MAE', 'Low RMSE', 'Interpretability']
max_mape    = max(mape_vals)
max_mae     = max(mae_vals)
max_rmse    = max(rmse_vals)

arima_scores = [
    arima_metrics['accuracy'] / 100,
    1 - (arima_metrics['mape']  / max_mape),
    1 - (arima_metrics['mae']   / max_mae),
    1 - (arima_metrics['rmse']  / max_rmse),
    0.9
]

xgb_scores = [
    xgb_metrics['accuracy'] / 100,
    1 - (xgb_metrics['test_mape'] / max_mape),
    1 - (xgb_metrics['test_mae']  / max_mae),
    1 - (xgb_metrics['test_rmse'] / max_rmse),
    0.6
]

arima_scores += arima_scores[:1]
xgb_scores   += xgb_scores[:1]

N      = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8),
                        subplot_kw=dict(polar=True))

ax.plot(angles, arima_scores,
        color='#7C3AED', linewidth=2, linestyle='solid', label='ARIMA')
ax.fill(angles, arima_scores, color='#7C3AED', alpha=0.15)

ax.plot(angles, xgb_scores,
        color='#2563EB', linewidth=2, linestyle='solid', label='XGBoost')
ax.fill(angles, xgb_scores, color='#2563EB', alpha=0.15)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=11)
ax.set_ylim(0, 1)
ax.set_title('Model Comparison — Radar Chart',
             fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '20_radar_comparison.png'), dpi=150)
plt.show()
print("  Saved: 20_radar_comparison.png")

print("\n[STEP 5] Plotting combined forecast comparison...")

df          = pd.read_csv(os.path.join(DATA_DIR, 'processed_data.csv'))
df['date']  = pd.to_datetime(df['date'])
df          = df.sort_values('date').reset_index(drop=True)

weekly      = df.groupby('date')['total_revenue_inr'].sum().reset_index()
weekly.columns = ['date', 'revenue']

split_w     = int(len(weekly) * 0.80)
test_dates  = weekly['date'].iloc[split_w:]
test_actual = weekly['revenue'].iloc[split_w:]

arima_model  = joblib.load(os.path.join(MODELS_DIR, 'arima_model.pkl'))
arima_pred   = arima_model.forecast(steps=len(test_actual))
arima_pred   = np.clip(np.array(arima_pred), 0, None)

feature_cols = xgb_metrics['feature_cols']
X            = df[feature_cols].copy().fillna(df[feature_cols].median())
split_df     = int(len(df) * 0.80)
X_test       = X.iloc[split_df:]
y_test       = df['total_revenue_inr'].iloc[split_df:]

xgb_model    = joblib.load(os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
xgb_pred_raw = xgb_model.predict(X_test)
xgb_pred_raw = np.clip(xgb_pred_raw, 0, None)

xgb_weekly   = pd.DataFrame({
    'date'   : df['date'].iloc[split_df:].values,
    'revenue': xgb_pred_raw
})
xgb_weekly_agg = xgb_weekly.groupby('date')['revenue'].sum().reset_index()

n_test = len(test_actual)
if len(arima_pred) > n_test:
    arima_pred = arima_pred[:n_test]
elif len(arima_pred) < n_test:
    n_test     = len(arima_pred)
    test_dates  = test_dates.iloc[:n_test]
    test_actual = test_actual.iloc[:n_test]

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(weekly['date'].iloc[:split_w],
        weekly['revenue'].iloc[:split_w],
        color='#94A3B8', linewidth=1,
        label='Training Data', alpha=0.6)

ax.plot(test_dates, test_actual.values,
        color='#059669', linewidth=2.5,
        label='Actual Revenue', zorder=5)

ax.plot(test_dates, arima_pred,
        color='#7C3AED', linewidth=2,
        linestyle='--', label='ARIMA Forecast', alpha=0.85)

ax.plot(xgb_weekly_agg['date'], xgb_weekly_agg['revenue'],
        color='#2563EB', linewidth=2,
        linestyle='-.', label='XGBoost Forecast', alpha=0.85)

ax.axvline(x=weekly['date'].iloc[split_w],
           color='gray', linestyle=':', linewidth=1.5,
           label='Train/Test Split')

ax.set_title('Combined Forecast Comparison — ARIMA vs XGBoost vs Actual',
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Date')
ax.set_ylabel('Revenue (INR)')
ax.legend(loc='upper left', fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '21_combined_forecast.png'), dpi=150)
plt.show()
print("  Saved: 21_combined_forecast.png")

print("\n[STEP 6] Saving final evaluation report...")

eval_summary = {
    'best_model'     : best_model,
    'best_accuracy'  : best_acc,
    'best_mape'      : best_mape,
    'best_mae'       : best_mae,
    'arima_metrics'  : arima_metrics,
    'xgb_metrics'    : xgb_metrics
}

joblib.dump(eval_summary,
            os.path.join(MODELS_DIR, 'eval_summary.pkl'))
print("  Saved: models/eval_summary.pkl")

eval_df = pd.DataFrame({
    'Metric'   : ['MAE', 'RMSE', 'MAPE', 'Accuracy'],
    'ARIMA'    : [
        f"Rs.{arima_metrics['mae']:,.0f}",
        f"Rs.{arima_metrics['rmse']:,.0f}",
        f"{arima_metrics['mape']:.2f}%",
        f"{arima_metrics['accuracy']:.2f}%"
    ],
    'XGBoost'  : [
        f"Rs.{xgb_metrics['test_mae']:,.0f}",
        f"Rs.{xgb_metrics['test_rmse']:,.0f}",
        f"{xgb_metrics['test_mape']:.2f}%",
        f"{xgb_metrics['accuracy']:.2f}%"
    ],
    'Winner'   : [
        'XGBoost' if xgb_metrics['test_mae']   < arima_metrics['mae']      else 'ARIMA',
        'XGBoost' if xgb_metrics['test_rmse']  < arima_metrics['rmse']     else 'ARIMA',
        'XGBoost' if xgb_metrics['test_mape']  < arima_metrics['mape']     else 'ARIMA',
        'XGBoost' if xgb_metrics['accuracy']   > arima_metrics['accuracy'] else 'ARIMA'
    ]
})

eval_df.to_csv(os.path.join(DATA_DIR, 'model_evaluation.csv'), index=False)
print("  Saved: data/model_evaluation.csv")

print("\n" + "=" * 62)
print("  EVALUATION COMPLETE — FINAL REPORT")
print("=" * 62)
print(f"\n  {'Metric':<20} {'ARIMA':>18} {'XGBoost':>18}")
print("  " + "-" * 58)
print(f"  {'MAE':<20} Rs.{arima_metrics['mae']:>14,.0f} Rs.{xgb_metrics['test_mae']:>14,.0f}")
print(f"  {'RMSE':<20} Rs.{arima_metrics['rmse']:>14,.0f} Rs.{xgb_metrics['test_rmse']:>14,.0f}")
print(f"  {'MAPE':<20} {arima_metrics['mape']:>17.2f}% {xgb_metrics['test_mape']:>17.2f}%")
print(f"  {'Accuracy':<20} {arima_metrics['accuracy']:>17.2f}% {xgb_metrics['accuracy']:>17.2f}%")
print("  " + "-" * 58)
print(f"\n  BEST MODEL  : {best_model}")
print(f"  ACCURACY    : {best_acc:.2f}%")
print(f"  MAPE        : {best_mape:.2f}%")
print(f"\n  Charts saved:")
print(f"    19_model_comparison.png")
print(f"    20_radar_comparison.png")
print(f"    21_combined_forecast.png")
print(f"\n  Files saved:")
print(f"    models/eval_summary.pkl")
print(f"    data/model_evaluation.csv")
print("=" * 62)
print("  Ready to build the Flask web application.")