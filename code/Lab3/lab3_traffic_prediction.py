"""
ITAI 4370 - Lab 3: Network Traffic Prediction (Supervised Learning)
Ethan Phan

Builds a Random Forest regressor that predicts hourly network traffic (Gbps) from
time-of-day / day-of-week features and lagged traffic values, on synthetic data with
daily, weekly and annual seasonality.
"""
import os
import sys
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from report_util import Report

log = io.StringIO()
def say(*a):
    print(*a); print(*a, file=log)

# ---------------------------------------------------------------- 1. Generate synthetic telecom traffic data
np.random.seed(42)
dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='h')
n_samples = len(dates)

hour = dates.hour
day_of_week = dates.dayofweek
day_of_year = dates.dayofyear

base_traffic = (
    50 +                                         # base level
    20 * np.sin(2 * np.pi * hour / 24) +         # daily pattern
    10 * np.sin(2 * np.pi * day_of_week / 7) +   # weekly pattern
    5 * np.sin(2 * np.pi * day_of_year / 365) +  # annual pattern
    np.random.normal(0, 5, n_samples)            # noise
)
business_hours = (hour >= 9) & (hour <= 17) & (day_of_week < 5)
base_traffic += business_hours * 15

traffic_data = pd.DataFrame({
    'timestamp': dates,
    'hour': hour,
    'day_of_week': day_of_week,
    'is_weekend': day_of_week >= 5,
    'is_business_hours': business_hours,
    'traffic_gbps': np.maximum(base_traffic, 0),
})

# ---------------------------------------------------------------- 2. Feature engineering
traffic_data['traffic_lag_1h'] = traffic_data['traffic_gbps'].shift(1)
traffic_data['traffic_lag_24h'] = traffic_data['traffic_gbps'].shift(24)
traffic_data['traffic_rolling_7d'] = traffic_data['traffic_gbps'].rolling(window=24 * 7, center=True).mean()
traffic_data = traffic_data.dropna().reset_index(drop=True)

say("Dataset shape:", traffic_data.shape)
say("\nFirst few rows:")
say(traffic_data.head().to_string())
say("\nTraffic summary (Gbps):")
say(traffic_data['traffic_gbps'].describe().round(2).to_string())

# ---------------------------------------------------------------- 3. Visualize the data
plt.figure(figsize=(15, 8))
plt.subplot(2, 2, 1)
plt.plot(traffic_data['timestamp'][:24 * 7], traffic_data['traffic_gbps'][:24 * 7])
plt.title('Traffic Pattern - One Week'); plt.xlabel('Time'); plt.ylabel('Traffic (Gbps)'); plt.xticks(rotation=45)
plt.subplot(2, 2, 2)
hourly_avg = traffic_data.groupby('hour')['traffic_gbps'].mean()
plt.bar(hourly_avg.index, hourly_avg.values)
plt.title('Average Traffic by Hour'); plt.xlabel('Hour of Day'); plt.ylabel('Average Traffic (Gbps)')
plt.subplot(2, 2, 3)
daily_avg = traffic_data.groupby('day_of_week')['traffic_gbps'].mean()
plt.bar(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], daily_avg.values)
plt.title('Average Traffic by Day of Week'); plt.ylabel('Average Traffic (Gbps)')
plt.subplot(2, 2, 4)
plt.scatter(traffic_data['traffic_lag_24h'], traffic_data['traffic_gbps'], alpha=0.3, s=6)
plt.title('Traffic Autocorrelation (24h lag)'); plt.xlabel('Traffic 24h ago (Gbps)'); plt.ylabel('Current Traffic (Gbps)')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig1_eda.png'), dpi=150); plt.close()

# ---------------------------------------------------------------- 4. Train / test split (chronological)
feature_columns = ['hour', 'day_of_week', 'is_weekend', 'is_business_hours',
                   'traffic_lag_1h', 'traffic_lag_24h', 'traffic_rolling_7d']
X = traffic_data[feature_columns]
y = traffic_data['traffic_gbps']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
say(f"\nTrain rows: {len(X_train)}  ({traffic_data['timestamp'].iloc[0].date()} to {traffic_data['timestamp'].iloc[len(X_train)-1].date()})")
say(f"Test rows:  {len(X_test)}  ({traffic_data['timestamp'].iloc[len(X_train)].date()} to {traffic_data['timestamp'].iloc[-1].date()})")

# ---------------------------------------------------------------- 5. Random Forest
rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)

train_mse = mean_squared_error(y_train, y_pred_train)
test_mse = mean_squared_error(y_test, y_pred_test)
train_r2 = r2_score(y_train, y_pred_train)
test_r2 = r2_score(y_test, y_pred_test)
test_mae = mean_absolute_error(y_test, y_pred_test)

say("\nModel Performance:")
say(f"Training MSE: {train_mse:.2f}")
say(f"Testing MSE: {test_mse:.2f}")
say(f"Testing RMSE: {np.sqrt(test_mse):.2f} Gbps")
say(f"Testing MAE: {test_mae:.2f} Gbps")
say(f"Training R²: {train_r2:.3f}")
say(f"Testing R²: {test_r2:.3f}")

feature_importance = pd.DataFrame({'feature': feature_columns, 'importance': rf_model.feature_importances_}) \
    .sort_values('importance', ascending=False).reset_index(drop=True)
say("\nFeature Importance:")
say(feature_importance.to_string())

# baseline for comparison: "same as 24 h ago"
naive_mse = mean_squared_error(y_test, X_test['traffic_lag_24h'])
say(f"\nNaive baseline (predict = traffic 24h ago) MSE: {naive_mse:.2f}, R²: {r2_score(y_test, X_test['traffic_lag_24h']):.3f}")

# ---------------------------------------------------------------- 6. Plots
plt.figure(figsize=(15, 6))
test_indices = X_test.index[:168]
plt.subplot(1, 2, 1)
plt.plot(test_indices, y_test.loc[test_indices], label='Actual', linewidth=2)
plt.plot(test_indices, y_pred_test[:len(test_indices)], label='Predicted', linewidth=2, alpha=0.8)
plt.title('Traffic Prediction vs Actual (first week of test set)'); plt.xlabel('Hour index'); plt.ylabel('Traffic (Gbps)')
plt.legend(); plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.bar(feature_importance['feature'], feature_importance['importance'])
plt.title('Feature Importance'); plt.xlabel('Features'); plt.ylabel('Importance'); plt.xticks(rotation=45, ha='right')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig2_prediction.png'), dpi=150); plt.close()

plt.figure(figsize=(12, 4.5))
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_test, alpha=0.3, s=6)
lim = [y.min(), y.max()]; plt.plot(lim, lim, 'r--', linewidth=1)
plt.xlabel('Actual (Gbps)'); plt.ylabel('Predicted (Gbps)'); plt.title(f'Test set: predicted vs actual (R² = {test_r2:.3f})')
plt.subplot(1, 2, 2)
resid = y_test - y_pred_test
plt.hist(resid, bins=40, edgecolor='black', alpha=0.8)
plt.xlabel('Residual (actual − predicted, Gbps)'); plt.title(f'Residuals (std = {resid.std():.2f} Gbps)')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'fig3_residuals.png'), dpi=150); plt.close()

# ---------------------------------------------------------------- 7. Report
r = Report("Lab 3: Network Traffic Prediction (Supervised Learning)", date="November 2026")
r.h2("Objective")
r.p("Build a supervised-learning model that predicts hourly network traffic from historical data. "
    "The dataset is one year (2023) of synthetic hourly traffic with daily, weekly and annual seasonal "
    "patterns, a business-hours boost and random noise.")
r.h2("What I did")
r.ul([
    "Generated 8,737 hourly samples with NumPy (seed 42) so the run is reproducible.",
    "Engineered three history features: traffic 1 hour ago, traffic 24 hours ago, and a centered 7-day rolling mean.",
    "Split the data chronologically (first 80% train, last 20% test) so the model is tested on hours it has never seen, the way a real forecaster would be.",
    "Trained a Random Forest regressor (100 trees, max depth 10) and compared it with a naive baseline that just repeats yesterday's value.",
])
r.h2("Exploring the data")
r.fig(os.path.join(HERE, 'fig1_eda.png'), "Figure 1. One week of traffic, average by hour, average by weekday, and the 24-hour autocorrelation.")
r.p("Average traffic is highest in the morning (about 5 to 9 am) and lowest in the evening, weekdays are busier than weekends, and the scatter plot shows that "
    "traffic 24 hours ago is a strong predictor of traffic now. That is why the lag features matter so much below.")
r.h2("Results")
res = pd.DataFrame({
    'Metric': ['MSE', 'RMSE (Gbps)', 'MAE (Gbps)', 'R²'],
    'Random Forest (train)': [train_mse, np.sqrt(train_mse), mean_absolute_error(y_train, y_pred_train), train_r2],
    'Random Forest (test)': [test_mse, np.sqrt(test_mse), test_mae, test_r2],
    'Naive 24h baseline (test)': [naive_mse, np.sqrt(naive_mse), mean_absolute_error(y_test, X_test['traffic_lag_24h']),
                                  r2_score(y_test, X_test['traffic_lag_24h'])],
})
r.table(res)
r.fig(os.path.join(HERE, 'fig2_prediction.png'), "Figure 2. Predicted vs actual traffic for the first test week, and feature importance.")
r.fig(os.path.join(HERE, 'fig3_residuals.png'), "Figure 3. Predicted vs actual scatter and the residual distribution on the test set.")
r.h3("Feature importance")
r.table(feature_importance)
r.h2("What I learned")
r.p(f"The Random Forest explains about {test_r2*100:.0f}% of the variance in unseen traffic and its test RMSE of "
    f"{np.sqrt(test_mse):.1f} Gbps is a little above the 5 Gbps of noise built into the data, so much of the remaining error is "
    f"noise no model could predict, though there is still some room to improve. The 1-hour lag alone carries {feature_importance.iloc[0]['importance']*100:.0f}% of the importance: "
    f"once the model knows what traffic was an hour ago, the hour of day and the 24-hour lag only fine-tune the answer, and the weekend flag "
    f"barely matters. Training R² ({train_r2:.2f}) is a little higher than test R² ({test_r2:.2f}), which is normal for a Random Forest and "
    f"not a sign of serious overfitting. The naive baseline (repeat yesterday) only reaches R² {r2_score(y_test, X_test['traffic_lag_24h']):.2f}, "
    f"so the model is adding real value, but checking against a simple baseline like this is a step I would always include.")
r.p("Limitations: the data is synthetic and built from repeating patterns plus noise, so real traffic with outages, holidays and growth trends would be harder. "
    "The centered 7-day rolling mean also uses future hours, so in production it would have to be replaced by a trailing average.")
r.h2("Program output")
r.pre(log.getvalue())
r.code_file(os.path.abspath(__file__), "Appendix: Python code")
r.save(os.path.join(HERE, 'Lab3_Report.html'))
print("report written")
