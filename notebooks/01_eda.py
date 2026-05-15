import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR   = r"C:\Users\esther basina\OneDrive\Desktop\sales_forecasting_system"
DATA_PATH  = os.path.join(BASE_DIR, 'data', 'sales_forecasting_dataset.csv')
IMAGES_DIR = os.path.join(BASE_DIR, 'static', 'images')

os.makedirs(IMAGES_DIR, exist_ok=True)

sns.set_theme(style='whitegrid')
plt.rcParams['figure.figsize'] = (12, 5)
plt.rcParams['font.size'] = 12

print("=" * 60)
print("  SALES FORECASTING SYSTEM — EDA")
print("=" * 60)

print(f"\n  Project root : {BASE_DIR}")
print(f"  Data file    : {DATA_PATH}")
print(f"  Images dir   : {IMAGES_DIR}")

df = pd.read_csv(DATA_PATH)

print(f"\n  Total rows    : {df.shape[0]}")
print(f"  Total columns : {df.shape[1]}")

print("\n  First 5 rows:")
print(df.head())

print("\n  Column names and data types:")
print(df.dtypes)

print("\n  Basic statistics:")
print(df.describe())

print("\n  Checking for missing values...")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0]

if missing_df.empty:
    print("  No missing values found. Dataset is clean.")
else:
    print(missing_df)

df['date'] = pd.to_datetime(df['date'])
print(f"\n  Date range: {df['date'].min()} to {df['date'].max()}")

weekly_revenue = df.groupby('date')['total_revenue_inr'].sum().reset_index()
weekly_revenue.columns = ['date', 'total_revenue']

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(weekly_revenue['date'], weekly_revenue['total_revenue'], color='#2563EB', linewidth=1.5)
ax.fill_between(weekly_revenue['date'], weekly_revenue['total_revenue'], alpha=0.08, color='#2563EB')
ax.set_title('Total Weekly Revenue Over Time (2021–2024)', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Date')
ax.set_ylabel('Total Revenue (INR)')
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '01_revenue_over_time.png'), dpi=150)
plt.show()
print("  Saved: 01_revenue_over_time.png")

category_revenue = df.groupby('category')['total_revenue_inr'].sum().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(category_revenue.index, category_revenue.values,
              color=['#2563EB', '#7C3AED', '#059669', '#D97706', '#DC2626'],
              edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, category_revenue.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + category_revenue.max() * 0.01,
            f'Rs.{val/1e6:.1f}M', ha='center', va='bottom', fontsize=10)
ax.set_title('Total Revenue by Product Category', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Category')
ax.set_ylabel('Total Revenue (INR)')
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '02_revenue_by_category.png'), dpi=150)
plt.show()
print("  Saved: 02_revenue_by_category.png")

region_revenue = df.groupby('region')['total_revenue_inr'].sum().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(8, 5))
colors_pie = ['#2563EB', '#7C3AED', '#059669', '#D97706', '#DC2626']
wedges, texts, autotexts = ax.pie(
    region_revenue.values,
    labels=region_revenue.index,
    autopct='%1.1f%%',
    colors=colors_pie,
    startangle=140,
    pctdistance=0.82
)
for text in autotexts:
    text.set_fontsize(10)
ax.set_title('Revenue Distribution by Region', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '03_revenue_by_region.png'), dpi=150)
plt.show()
print("  Saved: 03_revenue_by_region.png")

df['month_num'] = df['date'].dt.month
df['month_name'] = df['date'].dt.strftime('%b')

monthly_avg = df.groupby(['month_num', 'month_name'])['total_revenue_inr'].mean().reset_index()
monthly_avg = monthly_avg.sort_values('month_num')

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly_avg['month_name'], monthly_avg['total_revenue_inr'],
        marker='o', color='#7C3AED', linewidth=2, markersize=8)
ax.fill_between(range(len(monthly_avg)), monthly_avg['total_revenue_inr'], alpha=0.1, color='#7C3AED')
ax.set_xticks(range(len(monthly_avg)))
ax.set_xticklabels(monthly_avg['month_name'])
ax.set_title('Average Revenue by Month (Seasonality Pattern)', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Month')
ax.set_ylabel('Average Revenue (INR)')
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '04_monthly_seasonality.png'), dpi=150)
plt.show()
print("  Saved: 04_monthly_seasonality.png")

product_revenue = df.groupby('product_name')['total_revenue_inr'].sum().sort_values(ascending=True).tail(5)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(product_revenue.index, product_revenue.values, color='#059669', edgecolor='white')
for bar, val in zip(bars, product_revenue.values):
    ax.text(val + product_revenue.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f'Rs.{val/1e6:.1f}M', va='center', fontsize=10)
ax.set_title('Top 5 Products by Total Revenue', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Total Revenue (INR)')
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '05_top_products.png'), dpi=150)
plt.show()
print("  Saved: 05_top_products.png")

channel_revenue = df.groupby('sales_channel')['total_revenue_inr'].sum().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(channel_revenue.index, channel_revenue.values,
              color=['#2563EB', '#D97706', '#DC2626', '#059669'], edgecolor='white')
for i, (idx, val) in enumerate(channel_revenue.items()):
    ax.text(i, val + channel_revenue.max() * 0.01,
            f'Rs.{val/1e6:.1f}M', ha='center', fontsize=10)
ax.set_title('Total Revenue by Sales Channel', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Sales Channel')
ax.set_ylabel('Total Revenue (INR)')
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '06_revenue_by_channel.png'), dpi=150)
plt.show()
print("  Saved: 06_revenue_by_channel.png")

numeric_cols = ['units_sold', 'unit_price_inr', 'total_revenue_inr',
                'profit_inr', 'profit_margin_pct', 'marketing_spend_k',
                'seasonal_factor', 'competitor_price_index', 'temperature_index']

corr_matrix = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, square=True, linewidths=0.5, ax=ax, annot_kws={'size': 9})
ax.set_title('Correlation Heatmap — Numeric Features', fontsize=15, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '07_correlation_heatmap.png'), dpi=150)
plt.show()
print("  Saved: 07_correlation_heatmap.png")

yearly_revenue = df.groupby('year')['total_revenue_inr'].sum()

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(yearly_revenue.index.astype(str), yearly_revenue.values,
              color=['#2563EB', '#7C3AED', '#059669', '#D97706'],
              edgecolor='white', width=0.5)
for bar, val in zip(bars, yearly_revenue.values):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + yearly_revenue.max() * 0.01,
            f'Rs.{val/1e6:.0f}M', ha='center', fontsize=11, fontweight='bold')
ax.set_title('Year-over-Year Total Revenue (2021–2024)', fontsize=15, fontweight='bold', pad=15)
ax.set_xlabel('Year')
ax.set_ylabel('Total Revenue (INR)')
plt.tight_layout()
plt.savefig(os.path.join(IMAGES_DIR, '08_yearly_revenue.png'), dpi=150)
plt.show()
print("  Saved: 08_yearly_revenue.png")

print("\n" + "=" * 60)
print("  EDA COMPLETE — SUMMARY")
print("=" * 60)
print(f"  Total Records     : {len(df):,}")
print(f"  Date Range        : {df['date'].min().date()} to {df['date'].max().date()}")
print(f"  Total Revenue     : Rs.{df['total_revenue_inr'].sum()/1e6:.1f} Million")
print(f"  Total Profit      : Rs.{df['profit_inr'].sum()/1e6:.1f} Million")
print(f"  Avg Profit Margin : {df['profit_margin_pct'].mean():.1f}%")
print(f"  Best Month        : {monthly_avg.loc[monthly_avg['total_revenue_inr'].idxmax(), 'month_name']}")
print(f"  Top Category      : {category_revenue.idxmax()}")
print(f"  Top Region        : {region_revenue.idxmax()}")
print(f"  Top Channel       : {channel_revenue.idxmax()}")
print("=" * 60)
print("  All 8 charts saved to static/images/")
print("  EDA complete. Ready for preprocessing.")