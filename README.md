# 📈 Sales Forecasting System
### Using Machine Learning and Time Series Analysis

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.x-black?style=flat-square&logo=flask)
![XGBoost](https://img.shields.io/badge/XGBoost-1.7+-orange?style=flat-square)
![ARIMA](https://img.shields.io/badge/ARIMA-Statsmodels-purple?style=flat-square)
![Bootstrap](https://img.shields.io/badge/Bootstrap-5.3-blueviolet?style=flat-square&logo=bootstrap)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

> A complete end-to-end Sales Forecasting web application built as a
> Final Year Major Project. Predicts future weekly revenue and profit
> using XGBoost and ARIMA models trained on 4 years of retail sales data.

---

## 🖥️ Live Demo Screenshots

| Home Page | Dashboard |
|-----------|-----------|
| ![Home](static/images/01_revenue_over_time.png) | ![Dashboard](static/images/19_model_comparison.png) |

---

## 📌 Table of Contents

- [About the Project](#about-the-project)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Model Performance](#model-performance)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [How to Use](#how-to-use)
- [Screenshots](#screenshots)
- [Future Work](#future-work)
- [Author](#author)

---

## 📖 About the Project

Businesses lose significant revenue due to inaccurate sales forecasting —
leading to excess inventory, stock shortages, and wasted marketing budgets.

This project solves that problem by building an intelligent Sales Forecasting
System that:

- Learns patterns from **4 years of weekly sales data** (10,450 records)
- Applies **feature engineering** — lag features, rolling averages, seasonal
  indicators — to capture complex sales dynamics
- Trains and compares **two ML models**: ARIMA (time series baseline) and
  XGBoost (gradient boosting)
- Deploys the best model as a **Flask web application** where users can
  input business parameters and get instant multi-week forecasts

---

## ✨ Features

- 📊 **Interactive Dashboard** — 14 analytical charts covering revenue trends,
  seasonality, category performance, model comparison, and more
- ⚡ **Real-time Forecasting** — Enter category, region, channel, promotion,
  units, price and get a week-by-week revenue + profit forecast instantly
- 🤖 **Two ML Models** — ARIMA and XGBoost trained and compared side by side
- 📈 **Visual Forecast Charts** — Auto-generated bar charts for each prediction
- 🏆 **Model Comparison** — Accuracy, MAE, RMSE, MAPE comparison with radar chart
- 📱 **Responsive UI** — Works on desktop and mobile browsers
- 🔌 **REST API** — `/api/predict` endpoint accepts JSON for programmatic access

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.9+ |
| ML Models | XGBoost, ARIMA (statsmodels) |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Web Framework | Flask 2.x |
| Frontend | HTML5, CSS3, Bootstrap 5.3, JavaScript |
| Model Saving | Joblib |
| IDE | Visual Studio Code |
| Version Control | Git + GitHub |

---

## 📁 Project Structure

sales_forecasting_system/
│
├── app.py                        # Main Flask application
├── requirements.txt              # Python dependencies
├── generate_report.py            # Project report generator
├── README.md                     # This file
│
├── data/
│   ├── sales_forecasting_dataset.csv    # Raw dataset (10,450 rows)
│   ├── processed_data.csv               # Preprocessed + engineered features
│   ├── arima_forecast.csv               # 12-week ARIMA forecast
│   └── model_evaluation.csv             # Model comparison metrics
│
├── models/
│   ├── arima_model.pkl           # Trained ARIMA(2,1,2) model
│   ├── xgboost_model.pkl         # Trained XGBoost model
│   ├── scaler.pkl                # StandardScaler
│   ├── label_encoders.pkl        # Category label encoders
│   ├── arima_metrics.pkl         # ARIMA evaluation results
│   ├── xgboost_metrics.pkl       # XGBoost evaluation results
│   └── eval_summary.pkl          # Final comparison summary
│
├── notebooks/
│   ├── 01_eda.py                 # Exploratory Data Analysis
│   └── 02_preprocessing.py       # Data cleaning + feature engineering
│
├── src/
│   ├── train_arima.py            # ARIMA training script
│   ├── train_xgboost.py          # XGBoost training script
│   ├── evaluate.py               # Model evaluation + comparison
│   └── predict.py                # Prediction utilities
│
├── static/
│   ├── css/style.css             # Custom stylesheet
│   ├── js/main.js                # Frontend JavaScript
│   └── images/                   # 21 generated analysis charts
│
└── templates/
├── index.html                # Home page
├── dashboard.html            # Analytics dashboard
└── result.html               # Forecast predictor page

