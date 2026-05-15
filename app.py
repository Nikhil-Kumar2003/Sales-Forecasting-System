import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, render_template, request, jsonify
from datetime import datetime, timedelta

app = Flask(__name__)

BASE_DIR   = r"C:\Users\esther basina\OneDrive\Desktop\sales_forecasting_system"
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATA_DIR   = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(BASE_DIR, 'static', 'images')

def load_models():
    models = {}
    try:
        models['xgb']         = joblib.load(os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
        models['arima']       = joblib.load(os.path.join(MODELS_DIR, 'arima_model.pkl'))
        models['scaler']      = joblib.load(os.path.join(MODELS_DIR, 'scaler.pkl'))
        models['encoders']    = joblib.load(os.path.join(MODELS_DIR, 'label_encoders.pkl'))
        models['xgb_metrics'] = joblib.load(os.path.join(MODELS_DIR, 'xgboost_metrics.pkl'))
        models['arima_metrics']= joblib.load(os.path.join(MODELS_DIR, 'arima_metrics.pkl'))
        models['eval']        = joblib.load(os.path.join(MODELS_DIR, 'eval_summary.pkl'))
        print("  All models loaded successfully.")
    except Exception as e:
        print(f"  Error loading models: {e}")
    return models

MODELS = load_models()

CATEGORY_OPTIONS     = ['Electronics', 'Furniture', 'Footwear', 'Health', 'Appliances', 'Accessories']
REGION_OPTIONS       = ['North', 'South', 'East', 'West', 'Central']
CHANNEL_OPTIONS      = ['Online', 'Retail Store', 'Wholesale', 'Direct Sales']
PROMOTION_OPTIONS    = ['None', 'Discount 10%', 'Discount 20%', 'Buy 1 Get 1', 'Seasonal Sale']

@app.route('/')
def index():
    xgb_acc   = MODELS.get('xgb_metrics', {}).get('accuracy', 0)
    arima_acc = MODELS.get('arima_metrics', {}).get('accuracy', 0)
    best      = MODELS.get('eval', {}).get('best_model', 'XGBoost')
    return render_template('index.html',
                           xgb_accuracy=round(xgb_acc, 2),
                           arima_accuracy=round(arima_acc, 2),
                           best_model=best)

@app.route('/dashboard')
def dashboard():
    xgb_m   = MODELS.get('xgb_metrics', {})
    arima_m = MODELS.get('arima_metrics', {})

    metrics = {
        'xgb_accuracy'  : round(xgb_m.get('accuracy',   0), 2),
        'xgb_mae'       : round(xgb_m.get('test_mae',   0), 2),
        'xgb_rmse'      : round(xgb_m.get('test_rmse',  0), 2),
        'xgb_mape'      : round(xgb_m.get('test_mape',  0), 2),
        'arima_accuracy': round(arima_m.get('accuracy',  0), 2),
        'arima_mae'     : round(arima_m.get('mae',       0), 2),
        'arima_rmse'    : round(arima_m.get('rmse',      0), 2),
        'arima_mape'    : round(arima_m.get('mape',      0), 2),
        'best_model'    : MODELS.get('eval', {}).get('best_model', 'XGBoost'),
        'best_accuracy' : round(MODELS.get('eval', {}).get('best_accuracy', 0), 2),
    }

    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'sales_forecasting_dataset.csv'))
        metrics['total_records']  = f"{len(df):,}"
        metrics['total_revenue']  = f"Rs.{df['total_revenue_inr'].sum()/1e6:.1f}M"
        metrics['total_profit']   = f"Rs.{df['profit_inr'].sum()/1e6:.1f}M"
        metrics['avg_margin']     = f"{df['profit_margin_pct'].mean():.1f}%"
        metrics['top_category']   = df.groupby('category')['total_revenue_inr'].sum().idxmax()
        metrics['top_region']     = df.groupby('region')['total_revenue_inr'].sum().idxmax()
        metrics['top_channel']    = df.groupby('sales_channel')['total_revenue_inr'].sum().idxmax()
        metrics['date_range']     = f"2021 – 2024"
    except Exception as e:
        print(f"  Dashboard data error: {e}")

    return render_template('dashboard.html', metrics=metrics)

@app.route('/predict')
def predict_page():
    return render_template('result.html',
                           categories=CATEGORY_OPTIONS,
                           regions=REGION_OPTIONS,
                           channels=CHANNEL_OPTIONS,
                           promotions=PROMOTION_OPTIONS)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()

        category        = data.get('category',       'Electronics')
        region          = data.get('region',          'North')
        channel         = data.get('sales_channel',   'Online')
        promotion       = data.get('promotion_type',  'None')
        units_sold      = float(data.get('units_sold',      50))
        unit_price      = float(data.get('unit_price',   10000))
        marketing_spend = float(data.get('marketing_spend', 25))
        forecast_weeks  = int(data.get('forecast_weeks',     4))
        is_holiday      = int(data.get('is_holiday_season',  0))

        encoders = MODELS.get('encoders', {})

        def safe_encode(encoder, value, default=0):
            try:
                return int(encoder.transform([value])[0])
            except:
                return default

        cat_enc  = safe_encode(encoders.get('category',      None), category,  0) if encoders else 0
        reg_enc  = safe_encode(encoders.get('region',        None), region,    0) if encoders else 0
        ch_enc   = safe_encode(encoders.get('sales_channel', None), channel,   0) if encoders else 0
        promo_enc= safe_encode(encoders.get('promotion_type',None), promotion, 0) if encoders else 0

        base_revenue     = units_sold * unit_price
        profit_margin    = 35.0
        seasonal_factor  = 1.1 if is_holiday else 1.0
        comp_price_index = 1.0

        lag_1  = base_revenue
        lag_2  = base_revenue * 0.97
        lag_3  = base_revenue * 0.95
        lag_4  = base_revenue * 0.93
        lag_8  = base_revenue * 0.88
        lag_12 = base_revenue * 0.85

        rolling_mean_4  = (lag_1 + lag_2 + lag_3 + lag_4) / 4
        rolling_mean_8  = rolling_mean_4 * 0.96
        rolling_mean_12 = rolling_mean_4 * 0.92
        rolling_std_4   = base_revenue * 0.05
        rolling_max_4   = lag_1 * 1.05
        rolling_min_4   = lag_4 * 0.95

        revenue_per_unit     = base_revenue / (units_sold + 1)
        profit_per_unit      = revenue_per_unit * (profit_margin / 100)
        marketing_efficiency = base_revenue / (marketing_spend + 1)

        now           = datetime.now()
        day_of_week   = now.weekday()
        week_of_year  = now.isocalendar()[1]
        quarter       = (now.month - 1) // 3 + 1
        year_num      = now.year
        month_num     = now.month
        is_weekend    = 1 if day_of_week >= 5 else 0
        is_quarter_end= 1 if month_num in [3, 6, 9, 12] else 0

        feature_vector = [
            units_sold, unit_price, profit_margin,
            28.0, comp_price_index, marketing_spend,
            seasonal_factor, is_holiday,
            lag_1, lag_2, lag_3, lag_4, lag_8, lag_12,
            rolling_mean_4, rolling_mean_8, rolling_mean_12,
            rolling_std_4, rolling_max_4, rolling_min_4,
            revenue_per_unit, profit_per_unit, marketing_efficiency,
            day_of_week, week_of_year, quarter, year_num, month_num,
            is_weekend, is_quarter_end,
            cat_enc, reg_enc, ch_enc, promo_enc
        ]

        X_input = np.array(feature_vector).reshape(1, -1)

        xgb_model    = MODELS.get('xgb')
        weekly_pred  = float(xgb_model.predict(X_input)[0])
        weekly_pred  = max(weekly_pred, 0)

        promo_multipliers = {
            'None'         : 1.00,
            'Discount 10%' : 1.15,
            'Discount 20%' : 1.30,
            'Buy 1 Get 1'  : 1.40,
            'Seasonal Sale': 1.20
        }
        promo_mult  = promo_multipliers.get(promotion, 1.0)
        weekly_pred = weekly_pred * promo_mult * seasonal_factor

        forecast_dates    = []
        forecast_revenues = []
        forecast_profits  = []

        for w in range(forecast_weeks):
            future_date = now + timedelta(weeks=w+1)
            week_factor = 1.0 + (w * 0.02)
            rev = weekly_pred * week_factor
            pft = rev * (profit_margin / 100)
            forecast_dates.append(future_date.strftime('%d %b %Y'))
            forecast_revenues.append(round(rev, 2))
            forecast_profits.append(round(pft, 2))

        total_revenue = sum(forecast_revenues)
        total_profit  = sum(forecast_profits)
        avg_weekly    = total_revenue / forecast_weeks

        chart_path = generate_forecast_chart(
            forecast_dates, forecast_revenues, forecast_profits
        )

        response = {
            'status'          : 'success',
            'inputs'          : {
                'category'       : category,
                'region'         : region,
                'sales_channel'  : channel,
                'promotion_type' : promotion,
                'units_sold'     : units_sold,
                'unit_price'     : unit_price,
                'marketing_spend': marketing_spend,
                'forecast_weeks' : forecast_weeks,
                'is_holiday'     : is_holiday
            },
            'forecast'        : {
                'dates'          : forecast_dates,
                'revenues'       : forecast_revenues,
                'profits'        : forecast_profits,
                'total_revenue'  : round(total_revenue, 2),
                'total_profit'   : round(total_profit,  2),
                'avg_weekly'     : round(avg_weekly,    2),
                'profit_margin'  : profit_margin
            },
            'model_used'      : 'XGBoost',
            'accuracy'        : MODELS.get('xgb_metrics', {}).get('accuracy', 0),
            'chart_url'       : chart_path
        }

        return jsonify(response)

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

def generate_forecast_chart(dates, revenues, profits):
    fig, ax = plt.subplots(figsize=(10, 5))

    x = range(len(dates))
    width = 0.35

    bars1 = ax.bar([i - width/2 for i in x], revenues,
                   width, label='Revenue', color='#2563EB',
                   edgecolor='white', alpha=0.9)
    bars2 = ax.bar([i + width/2 for i in x], profits,
                   width, label='Profit', color='#059669',
                   edgecolor='white', alpha=0.9)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(revenues) * 0.01,
                f'Rs.{bar.get_height()/1000:.0f}K',
                ha='center', va='bottom', fontsize=8, fontweight='bold')

    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(revenues) * 0.01,
                f'Rs.{bar.get_height()/1000:.0f}K',
                ha='center', va='bottom', fontsize=8, color='#059669')

    ax.set_xticks(list(x))
    ax.set_xticklabels(dates, rotation=30, ha='right', fontsize=9)
    ax.set_title('Weekly Revenue & Profit Forecast',
                 fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('Amount (INR)')
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()

    chart_filename = 'forecast_result.png'
    chart_full_path = os.path.join(IMAGES_DIR, chart_filename)
    plt.savefig(chart_full_path, dpi=150, bbox_inches='tight')
    plt.close()

    return f'/static/images/{chart_filename}'

@app.route('/api/summary')
def api_summary():
    try:
        df = pd.read_csv(os.path.join(DATA_DIR, 'sales_forecasting_dataset.csv'))
        df['date'] = pd.to_datetime(df['date'])

        weekly = df.groupby('date')['total_revenue_inr'].sum().reset_index()
        weekly.columns = ['date', 'revenue']
        weekly = weekly.sort_values('date').tail(12)

        summary = {
            'dates'          : weekly['date'].dt.strftime('%b %Y').tolist(),
            'revenues'       : [round(r, 2) for r in weekly['revenue'].tolist()],
            'total_revenue'  : round(df['total_revenue_inr'].sum(), 2),
            'total_profit'   : round(df['profit_inr'].sum(), 2),
            'avg_margin'     : round(df['profit_margin_pct'].mean(), 2),
            'top_category'   : df.groupby('category')['total_revenue_inr'].sum().idxmax(),
            'top_region'     : df.groupby('region')['total_revenue_inr'].sum().idxmax(),
        }
        return jsonify(summary)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("  SALES FORECASTING SYSTEM — FLASK APP")
    print("=" * 50)
    print(f"  Starting server...")
    print(f"  Open your browser and go to:")
    print(f"  http://127.0.0.1:5000")
    print("=" * 50 + "\n")
    app.run(debug=True, host='127.0.0.1', port=5000)