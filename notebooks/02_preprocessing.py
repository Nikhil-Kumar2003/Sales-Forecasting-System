import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR    = r"C:\Users\esther basina\OneDrive\Desktop\sales_forecasting_system"
DATA_PATH   = os.path.join(BASE_DIR, 'data', 'sales_forecasting_dataset.csv')
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
IMAGES_DIR  = os.path.join(BASE_DIR, 'static', 'images')
OUTPUT_PATH = os.path.join(BASE_DIR, 'data', 'processed_data.csv')

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

print("=" * 60)
print("  SALES FORECASTING SYSTEM — PREPROCESSING")
print("=" * 60)

print("\n[STEP 1] Loading raw dataset...")
df = pd.read_csv(DATA_PATH)
print(f"  Rows    : {df.shape[0]}")
print(f"  Columns : {df.shape[1]}")

print("\n[STEP 2] Converting date column...")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)
print(f"  Date range: {df['date'].min().date()} to {df['date'].max().date()}")

print("\n[STEP 3] Extracting date/time features...")
df['day_of_week_num'] = df['date'].dt.dayofweek
df['week_of_year']    = df['date'].dt.isocalendar().week.astype(int)
df['quarter']         = df['date'].dt.quarter
df['year_num']        = df['date'].dt.year
df['month_num2']      = df['date'].dt.month
df['is_weekend']      = df['day_of_week_num'].apply(lambda x: 1 if x >= 5 else 0)
df['is_quarter_end']  = df['month_num2'].apply(lambda x: 1 if x in [3, 6, 9, 12] else 0)
print("  Created: day_of_week_num, week_of_year, quarter, year_num,")
print("           month_num2, is_weekend, is_quarter_end")

print("\n[STEP 4] Handling missing values...")
missing_before = df.isnull().sum().sum()
df['income'] = df['total_revenue_inr'] if 'income' not in df.columns else df['income']
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
missing_after = df.isnull().sum().sum()
print(f"  Missing values before : {missing_before}")
print(f"  Missing values after  : {missing_after}")

print("\n[STEP 5] Encoding categorical columns...")
label_encoders = {}
categorical_cols = ['category', 'region', 'sales_channel', 'promotion_type']

for col in categorical_cols:
    le = LabelEncoder()
    df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"  {col}: {mapping}")

joblib.dump(label_encoders, os.path.join(MODELS_DIR, 'label_encoders.pkl'))
print("\n  Saved: models/label_encoders.pkl")

print("\n[STEP 6] Creating lag features...")
df = df.sort_values(['product_id', 'region', 'date']).reset_index(drop=True)

group_cols = ['product_id', 'region']

df['lag_1']  = df.groupby(group_cols)['total_revenue_inr'].shift(1)
df['lag_2']  = df.groupby(group_cols)['total_revenue_inr'].shift(2)
df['lag_3']  = df.groupby(group_cols)['total_revenue_inr'].shift(3)
df['lag_4']  = df.groupby(group_cols)['total_revenue_inr'].shift(4)
df['lag_8']  = df.groupby(group_cols)['total_revenue_inr'].shift(8)
df['lag_12'] = df.groupby(group_cols)['total_revenue_inr'].shift(12)

print("  Created lag features: lag_1, lag_2, lag_3, lag_4, lag_8, lag_12")

print("\n[STEP 7] Creating rolling average features...")
df['rolling_mean_4']  = df.groupby(group_cols)['total_revenue_inr'].transform(
    lambda x: x.shift(1).rolling(window=4, min_periods=1).mean()
)
df['rolling_mean_8']  = df.groupby(group_cols)['total_revenue_inr'].transform(
    lambda x: x.shift(1).rolling(window=8, min_periods=1).mean()
)
df['rolling_mean_12'] = df.groupby(group_cols)['total_revenue_inr'].transform(
    lambda x: x.shift(1).rolling(window=12, min_periods=1).mean()
)
df['rolling_std_4']   = df.groupby(group_cols)['total_revenue_inr'].transform(
    lambda x: x.shift(1).rolling(window=4, min_periods=1).std()
)
df['rolling_max_4']   = df.groupby(group_cols)['total_revenue_inr'].transform(
    lambda x: x.shift(1).rolling(window=4, min_periods=1).max()
)
df['rolling_min_4']   = df.groupby(group_cols)['total_revenue_inr'].transform(
    lambda x: x.shift(1).rolling(window=4, min_periods=1).min()
)

print("  Created rolling features: rolling_mean_4, rolling_mean_8,")
print("           rolling_mean_12, rolling_std_4, rolling_max_4, rolling_min_4")

print("\n[STEP 8] Creating additional engineered features...")
df['revenue_per_unit']      = df['total_revenue_inr'] / (df['units_sold'] + 1)
df['profit_per_unit']       = df['profit_inr'] / (df['units_sold'] + 1)
df['revenue_vs_rolling']    = df['total_revenue_inr'] / (df['rolling_mean_4'] + 1)
df['marketing_efficiency']  = df['total_revenue_inr'] / (df['marketing_spend_k'] + 1)
print("  Created: revenue_per_unit, profit_per_unit,")
print("           revenue_vs_rolling, marketing_efficiency")

print("\n[STEP 9] Dropping rows with NaN from lag features...")
rows_before = len(df)
df = df.dropna(subset=['lag_1', 'lag_2', 'lag_3']).reset_index(drop=True)
rows_after = len(df)
print(f"  Rows before : {rows_before}")
print(f"  Rows after  : {rows_after}")
print(f"  Rows dropped: {rows_before - rows_after}")

print("\n[STEP 10] Scaling numerical features...")
feature_cols = [
    'units_sold', 'unit_price_inr', 'profit_margin_pct',
    'temperature_index', 'competitor_price_index', 'marketing_spend_k',
    'seasonal_factor', 'lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_8', 'lag_12',
    'rolling_mean_4', 'rolling_mean_8', 'rolling_mean_12',
    'rolling_std_4', 'rolling_max_4', 'rolling_min_4',
    'revenue_per_unit', 'profit_per_unit', 'marketing_efficiency',
    'day_of_week_num', 'week_of_year', 'quarter', 'year_num', 'month_num2',
    'is_weekend', 'is_quarter_end', 'is_holiday_season',
    'category_encoded', 'region_encoded', 'sales_channel_encoded',
    'promotion_type_encoded'
]

scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])

joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
print("  Saved: models/scaler.pkl")
print(f"  Scaled {len(feature_cols)} feature columns")

print("\n[STEP 11] Saving processed dataset...")
df.to_csv(OUTPUT_PATH, index=False)
processed_scaled_path = os.path.join(BASE_DIR, 'data', 'processed_scaled_data.csv')
df_scaled.to_csv(processed_scaled_path, index=False)
print(f"  Saved: data/processed_data.csv         ({len(df):,} rows)")
print(f"  Saved: data/processed_scaled_data.csv  ({len(df_scaled):,} rows)")

print("\n[STEP 12] Plotting feature distributions...")

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Feature Distributions After Preprocessing', fontsize=16, fontweight='bold')

axes[0, 0].hist(df['total_revenue_inr'], bins=50, color='#2563EB', edgecolor='white')
axes[0, 0].set_title('Total Revenue Distribution')
axes[0, 0].set_xlabel('Revenue (INR)')

axes[0, 1].hist(df['units_sold'], bins=50, color='#7C3AED', edgecolor='white')
axes[0, 1].set_title('Units Sold Distribution')
axes[0, 1].set_xlabel('Units Sold')

axes[0, 2].hist(df['lag_1'], bins=50, color='#059669', edgecolor='white')
axes[0, 2].set_title('Lag 1 (Previous Week Revenue)')
axes[0, 2].set_xlabel('Revenue (INR)')

axes[1, 0].hist(df['rolling_mean_4'], bins=50, color='#D97706', edgecolor='white')
axes[1, 0].set_title('Rolling Mean (4 Weeks)')
axes[1, 0].set_xlabel('Revenue (INR)')

axes[1, 1].hist(df['profit_margin_pct'], bins=50, color='#DC2626', edgecolor='white')
axes[1, 1].set_title('Profit Margin Distribution')
axes[1, 1].set_xlabel('Profit Margin %')

axes[1, 2].hist(df['marketing_spend_k'], bins=50, color='#0891B2', edgecolor='white')
axes[1, 2].set_title('Marketing Spend Distribution')
axes[1, 2].set_xlabel('Marketing Spend (K)')

plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '09_feature_distributions.png'), dpi=150)
plt.show()
print("  Saved: 09_feature_distributions.png")

print("\n[STEP 13] Plotting lag feature correlation with target...")

lag_cols = ['lag_1', 'lag_2', 'lag_3', 'lag_4', 'lag_8', 'lag_12']
correlations = [df[col].corr(df['total_revenue_inr']) for col in lag_cols]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(lag_cols, correlations,
              color=['#2563EB', '#3B82F6', '#60A5FA', '#93C5FD', '#7C3AED', '#A78BFA'],
              edgecolor='white')
for bar, val in zip(bars, correlations):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
ax.set_title('Correlation of Lag Features with Target (Revenue)', fontsize=14, fontweight='bold')
ax.set_xlabel('Lag Feature')
ax.set_ylabel('Pearson Correlation')
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '10_lag_correlation.png'), dpi=150)
plt.show()
print("  Saved: 10_lag_correlation.png")

print("\n" + "=" * 60)
print("  PREPROCESSING COMPLETE — SUMMARY")
print("=" * 60)
print(f"  Final dataset rows     : {len(df):,}")
print(f"  Final dataset columns  : {df.shape[1]}")
print(f"  Feature columns scaled : {len(feature_cols)}")
print(f"  Files saved:")
print(f"    data/processed_data.csv")
print(f"    data/processed_scaled_data.csv")
print(f"    models/scaler.pkl")
print(f"    models/label_encoders.pkl")
print(f"    static/images/09_feature_distributions.png")
print(f"    static/images/10_lag_correlation.png")
print("=" * 60)
print("  Ready for model training.")