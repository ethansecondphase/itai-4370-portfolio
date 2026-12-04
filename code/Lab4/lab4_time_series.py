"""
ITAI 4370 - Lab 4: Network Traffic Prediction using Time Series Analysis
Ethan Phan

Three forecasting models on one year of synthetic hourly network traffic:
  1. ARIMA(2,1,2)
  2. Linear Regression with engineered time + lag features
  3. A simple LSTM neural network (24-hour input window)
"""
import os
import sys
import io
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
warnings.filterwarnings('ignore')

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from report_util import Report

np.random.seed(42)
log = io.StringIO()
def say(*a):
    print(*a, flush=True); print(*a, file=log)
def fig_path(n): return os.path.join(HERE, n)

# ===================================================================== PART 1: DATA GENERATION
def generate_network_traffic_data(days=365, noise_level=0.1):
    start_date = datetime(2023, 1, 1)
    dates = pd.date_range(start_date, periods=days * 24, freq='h')
    base_traffic = 100
    hours = np.array([d.hour for d in dates])
    daily_pattern = 50 * (1 + np.sin((hours - 6) * 2 * np.pi / 24)) * (hours >= 6) * (hours <= 22)
    weekdays = np.array([d.weekday() for d in dates])
    weekly_pattern = np.where(weekdays < 5, 20, -30)
    trend = np.linspace(0, 30, len(dates))
    day_of_year = np.array([d.timetuple().tm_yday for d in dates])
    seasonal_pattern = 15 * np.sin((day_of_year - 80) * 2 * np.pi / 365)
    noise = np.random.normal(0, noise_level * base_traffic, len(dates))
    traffic = base_traffic + daily_pattern + weekly_pattern + trend + seasonal_pattern + noise
    spike_indices = np.random.choice(len(dates), size=int(len(dates) * 0.01), replace=False)
    traffic[spike_indices] += np.random.exponential(50, len(spike_indices))
    traffic = np.maximum(traffic, 5)
    return pd.DataFrame({'timestamp': dates, 'traffic_mbps': traffic, 'hour': hours,
                         'weekday': weekdays, 'day_of_year': day_of_year})

say("Generating network traffic dataset...")
df = generate_network_traffic_data(days=365)
df.set_index('timestamp', inplace=True)
say(f"Dataset shape: {df.shape}")
say(f"Date range: {df.index.min()} to {df.index.max()}")
say("\nFirst few rows:"); say(df.head().to_string())

# ===================================================================== PART 2: EDA
say("\n" + "=" * 50 + "\nEXPLORATORY DATA ANALYSIS\n" + "=" * 50)
say("\nBasic Statistics:"); say(df['traffic_mbps'].describe().round(2).to_string())

fig, axes = plt.subplots(2, 2, figsize=(15, 11))
axes[0, 0].plot(df.index, df['traffic_mbps'], alpha=0.7, linewidth=0.5)
axes[0, 0].set_title('Network Traffic Over Time'); axes[0, 0].set_xlabel('Date'); axes[0, 0].set_ylabel('Traffic (Mbps)'); axes[0, 0].grid(True)
daily_avg = df.groupby('hour')['traffic_mbps'].mean()
axes[0, 1].plot(daily_avg.index, daily_avg.values, marker='o')
axes[0, 1].set_title('Average Traffic by Hour of Day'); axes[0, 1].set_xlabel('Hour'); axes[0, 1].set_ylabel('Average Traffic (Mbps)'); axes[0, 1].grid(True)
weekday_avg = df.groupby('weekday')['traffic_mbps'].mean()
axes[1, 0].bar(range(7), weekday_avg.values)
axes[1, 0].set_title('Average Traffic by Day of Week'); axes[1, 0].set_xticks(range(7))
axes[1, 0].set_xticklabels(['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']); axes[1, 0].set_ylabel('Average Traffic (Mbps)'); axes[1, 0].grid(True, alpha=0.3)
axes[1, 1].hist(df['traffic_mbps'], bins=50, alpha=0.7, edgecolor='black')
axes[1, 1].set_title('Traffic Distribution'); axes[1, 1].set_xlabel('Traffic (Mbps)'); axes[1, 1].set_ylabel('Frequency'); axes[1, 1].grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(fig_path('fig1_eda.png'), dpi=140); plt.close()

say("\nPerforming seasonal decomposition (period = 168 h = 1 week)...")
decomposition = seasonal_decompose(df['traffic_mbps'], model='additive', period=24 * 7)
fig, axes = plt.subplots(4, 1, figsize=(15, 11))
decomposition.observed.plot(ax=axes[0], title='Original', linewidth=0.5)
decomposition.trend.plot(ax=axes[1], title='Trend')
decomposition.seasonal.iloc[:24 * 7 * 3].plot(ax=axes[2], title='Seasonal (first 3 weeks shown)')
decomposition.resid.plot(ax=axes[3], title='Residual', linewidth=0.5)
plt.tight_layout(); plt.savefig(fig_path('fig2_decomposition.png'), dpi=140); plt.close()

# ===================================================================== PART 3: SPLIT + STATIONARITY
split_index = int(len(df) * 0.8)
train_data = df.iloc[:split_index].copy()
test_data = df.iloc[split_index:].copy()
say(f"\nData split:")
say(f"Training set: {train_data.index.min()} to {train_data.index.max()} ({len(train_data)} samples)")
say(f"Test set: {test_data.index.min()} to {test_data.index.max()} ({len(test_data)} samples)")

def check_stationarity(ts, title):
    result = adfuller(ts.dropna())
    say(f"\n{title}:\nADF Statistic: {result[0]:.6f}\np-value: {result[1]:.6f}")
    say("Series is stationary" if result[1] <= 0.05 else "Series is non-stationary")
    return result
adf_orig = check_stationarity(train_data['traffic_mbps'], 'Original Series')
adf_diff = check_stationarity(train_data['traffic_mbps'].diff(), 'First-differenced Series')

# ===================================================================== PART 4: ARIMA
say("\n" + "=" * 50 + "\nARIMA MODEL\n" + "=" * 50)
say("\nBuilding ARIMA(2,1,2) model...")
arima_fit = ARIMA(train_data['traffic_mbps'], order=(2, 1, 2)).fit()
say(f"AIC: {arima_fit.aic:.1f}")
say(arima_fit.summary().tables[1].as_text())
arima_forecast = arima_fit.forecast(steps=len(test_data))
arima_forecast.index = test_data.index
arima_metrics = {
    'MSE': mean_squared_error(test_data['traffic_mbps'], arima_forecast),
    'MAE': mean_absolute_error(test_data['traffic_mbps'], arima_forecast),
}
arima_metrics['RMSE'] = np.sqrt(arima_metrics['MSE'])
arima_metrics['R2'] = r2_score(test_data['traffic_mbps'], arima_forecast)
say(f"\nARIMA Model Performance (multi-step forecast over the whole test set):")
for k, v in arima_metrics.items(): say(f"{k}: {v:.2f}")

plt.figure(figsize=(15, 6))
plot_start = max(0, len(train_data) - 30 * 24)
plt.plot(train_data.index[plot_start:], train_data['traffic_mbps'].iloc[plot_start:], label='Training Data (last 30 days)', alpha=0.7, linewidth=0.7)
plt.plot(test_data.index, test_data['traffic_mbps'], label='Actual', alpha=0.8, linewidth=0.7)
plt.plot(test_data.index, arima_forecast, label='ARIMA(2,1,2) Forecast', linewidth=2)
plt.title('ARIMA Model - Network Traffic Prediction'); plt.xlabel('Date'); plt.ylabel('Traffic (Mbps)')
plt.legend(); plt.grid(True); plt.xticks(rotation=45); plt.tight_layout(); plt.savefig(fig_path('fig3_arima.png'), dpi=140); plt.close()

# ===================================================================== PART 5: LINEAR REGRESSION
say("\n" + "=" * 50 + "\nLINEAR REGRESSION MODEL WITH FEATURE ENGINEERING\n" + "=" * 50)
LAGS = [1, 2, 3, 24, 48, 168]
def create_features(data):
    f = data.copy()
    f['hour_sin'] = np.sin(2 * np.pi * f['hour'] / 24);         f['hour_cos'] = np.cos(2 * np.pi * f['hour'] / 24)
    f['weekday_sin'] = np.sin(2 * np.pi * f['weekday'] / 7);    f['weekday_cos'] = np.cos(2 * np.pi * f['weekday'] / 7)
    f['day_of_year_sin'] = np.sin(2 * np.pi * f['day_of_year'] / 365); f['day_of_year_cos'] = np.cos(2 * np.pi * f['day_of_year'] / 365)
    for lag in LAGS:
        f[f'lag_{lag}'] = f['traffic_mbps'].shift(lag)
    f['ma_3'] = f['traffic_mbps'].shift(1).rolling(3).mean()      # trailing averages: only past hours
    f['ma_24'] = f['traffic_mbps'].shift(1).rolling(24).mean()
    f['ma_168'] = f['traffic_mbps'].shift(1).rolling(168).mean()
    return f

full_features = create_features(df)                 # lags for the test set come from real history
full_features['trend'] = range(len(full_features))
feature_cols = ['hour_sin', 'hour_cos', 'weekday_sin', 'weekday_cos', 'day_of_year_sin', 'day_of_year_cos', 'trend'] + \
               [f'lag_{lag}' for lag in LAGS] + ['ma_3', 'ma_24', 'ma_168']
train_clean = full_features.iloc[:split_index].dropna()
test_clean = full_features.iloc[split_index:].dropna()
X_train, y_train = train_clean[feature_cols], train_clean['traffic_mbps']
X_test, y_test = test_clean[feature_cols], test_clean['traffic_mbps']
say(f"Training samples after removing NaN: {len(X_train)}\nTest samples: {len(X_test)}\nNumber of features: {len(feature_cols)}")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train); X_test_s = scaler.transform(X_test)
lr_model = LinearRegression().fit(X_train_s, y_train)
lr_pred_train = lr_model.predict(X_train_s); lr_pred = lr_model.predict(X_test_s)
lr_metrics = {'MSE': mean_squared_error(y_test, lr_pred), 'MAE': mean_absolute_error(y_test, lr_pred)}
lr_metrics['RMSE'] = np.sqrt(lr_metrics['MSE']); lr_metrics['R2'] = r2_score(y_test, lr_pred)
say(f"\nLinear Regression Performance:\nTraining MSE: {mean_squared_error(y_train, lr_pred_train):.2f}")
for k, v in lr_metrics.items(): say(f"Test {k}: {v:.2f}" if k != 'R2' else f"Test R²: {v:.4f}")
lr_importance = pd.DataFrame({'feature': feature_cols, 'importance': np.abs(lr_model.coef_)}).sort_values('importance', ascending=False).reset_index(drop=True)
say("\nTop 10 Most Important Features (|standardized coefficient|):"); say(lr_importance.head(10).to_string())

plt.figure(figsize=(15, 10))
plt.subplot(2, 1, 1)
plt.plot(test_clean.index, y_test, label='Actual', alpha=0.8, linewidth=0.7)
plt.plot(test_clean.index, lr_pred, label='Predicted', alpha=0.8, linewidth=0.7)
plt.title('Linear Regression - Network Traffic Prediction (test set)'); plt.xlabel('Date'); plt.ylabel('Traffic (Mbps)'); plt.legend(); plt.grid(True); plt.xticks(rotation=45)
plt.subplot(2, 1, 2)
top = lr_importance.head(10)
plt.barh(range(len(top)), top['importance']); plt.yticks(range(len(top)), top['feature']); plt.gca().invert_yaxis()
plt.xlabel('Absolute Coefficient Value'); plt.title('Top 10 Feature Importance'); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(fig_path('fig4_linear_regression.png'), dpi=140); plt.close()

# ===================================================================== PART 6: LSTM
say("\n" + "=" * 50 + "\nSIMPLE LSTM MODEL\n" + "=" * 50)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
tf.random.set_seed(42)
SEQ = 24
mm = MinMaxScaler()
train_scaled = mm.fit_transform(train_data[['traffic_mbps']])
test_scaled = mm.transform(test_data[['traffic_mbps']])

def make_sequences(series, seq_len):
    X, y = [], []
    for i in range(seq_len, len(series)):
        X.append(series[i - seq_len:i, 0]); y.append(series[i, 0])
    return np.array(X)[..., None], np.array(y)

X_tr, y_tr = make_sequences(train_scaled, SEQ)
# test windows are taken from the real history that precedes each test hour
joined = np.vstack([train_scaled[-SEQ:], test_scaled])
X_te, y_te = make_sequences(joined, SEQ)
say(f"LSTM input window: {SEQ} hours -> next hour.  Train sequences: {X_tr.shape}, test sequences: {X_te.shape}")

lstm = keras.Sequential([layers.Input(shape=(SEQ, 1)), layers.LSTM(32), layers.Dense(16, activation='relu'), layers.Dense(1)])
lstm.compile(optimizer='adam', loss='mse')
hist = lstm.fit(X_tr, y_tr, epochs=15, batch_size=64, validation_split=0.1, verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
say(f"Trained {len(hist.history['loss'])} epochs; final val loss (scaled) = {hist.history['val_loss'][-1]:.5f}")
lstm_pred = mm.inverse_transform(lstm.predict(X_te, verbose=0)).ravel()
lstm_actual = test_data['traffic_mbps'].values
lstm_metrics = {'MSE': mean_squared_error(lstm_actual, lstm_pred), 'MAE': mean_absolute_error(lstm_actual, lstm_pred)}
lstm_metrics['RMSE'] = np.sqrt(lstm_metrics['MSE']); lstm_metrics['R2'] = r2_score(lstm_actual, lstm_pred)
say("\nLSTM Performance:")
for k, v in lstm_metrics.items(): say(f"{k}: {v:.2f}")

plt.figure(figsize=(15, 6))
wk = slice(0, 24 * 14)
plt.plot(test_data.index[wk], lstm_actual[wk], label='Actual', linewidth=1)
plt.plot(test_data.index[wk], lstm_pred[wk], label='LSTM Predicted', linewidth=1, alpha=0.85)
plt.title('LSTM - first two weeks of the test set'); plt.xlabel('Date'); plt.ylabel('Traffic (Mbps)'); plt.legend(); plt.grid(True); plt.xticks(rotation=45)
plt.tight_layout(); plt.savefig(fig_path('fig5_lstm.png'), dpi=140); plt.close()

# ===================================================================== PART 7: COMPARISON
say("\n" + "=" * 50 + "\nMODEL COMPARISON\n" + "=" * 50)
naive = test_data['traffic_mbps'].shift(24).fillna(method='bfill')
naive_metrics = {'MSE': mean_squared_error(test_data['traffic_mbps'], naive), 'MAE': mean_absolute_error(test_data['traffic_mbps'], naive)}
naive_metrics['RMSE'] = np.sqrt(naive_metrics['MSE']); naive_metrics['R2'] = r2_score(test_data['traffic_mbps'], naive)
comp = pd.DataFrame([
    {'Model': 'Naive (same hour yesterday)', **naive_metrics},
    {'Model': 'ARIMA(2,1,2), multi-step', **arima_metrics},
    {'Model': 'Linear Regression + features', **lr_metrics},
    {'Model': 'LSTM (24-h window)', **lstm_metrics},
])[['Model', 'MSE', 'RMSE', 'MAE', 'R2']]
say(comp.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
axes[0].bar(comp['Model'], comp['RMSE'], color=['#999', '#e74c3c', '#3498db', '#2ecc71']); axes[0].set_ylabel('RMSE (Mbps)'); axes[0].set_title('Test RMSE (lower is better)')
axes[0].tick_params(axis='x', rotation=20)
wk = slice(24 * 7, 24 * 10)
axes[1].plot(test_clean.index[wk], y_test.values[wk], 'k', label='Actual', linewidth=1.2)
axes[1].plot(test_clean.index[wk], lr_pred[wk], label='Linear Regression', alpha=0.8)
axes[1].plot(test_clean.index[wk], lstm_pred[len(lstm_pred) - len(lr_pred):][wk], label='LSTM', alpha=0.8)
axes[1].plot(test_clean.index[wk], arima_forecast.values[len(arima_forecast) - len(lr_pred):][wk], label='ARIMA', alpha=0.8)
axes[1].set_title('Three days of the test set'); axes[1].legend(); axes[1].grid(True, alpha=0.3); axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout(); plt.savefig(fig_path('fig6_comparison.png'), dpi=140); plt.close()

# ===================================================================== REPORT
r = Report("Lab 4: Network Traffic Prediction using Time Series Analysis", date="November 2026")
r.h2("Objective")
r.p("Build and compare three time-series models that predict hourly network traffic (Mbps): ARIMA, Linear Regression with "
    "engineered features, and a small LSTM neural network. The data is one simulated year with a daily cycle, lower weekend "
    "traffic, a slow upward trend, a yearly seasonal swing, Gaussian noise, and random congestion spikes.")
r.h2("What I did")
r.ul([
    "Generated 8,760 hours of traffic with the lab's generator (seed 42) and explored it with plots and a weekly seasonal decomposition.",
    "Checked stationarity with the Augmented Dickey-Fuller test on the raw series and on its first difference.",
    "Split chronologically: first 80% (Jan 1 to Oct 19) for training, last 20% (Oct 19 to Dec 31) for testing.",
    "ARIMA(2,1,2): fitted on the training series and asked to forecast all 1,752 test hours at once (a true multi-step forecast).",
    "Linear Regression: sine/cosine encodings of hour, weekday and day-of-year, a trend counter, lags of 1, 2, 3, 24, 48 and 168 hours, and trailing moving averages. "
    "Features were standardized. Lags for the test set come from real history, so every prediction is one hour ahead.",
    "LSTM: one LSTM layer (32 units) that reads the previous 24 hours (min-max scaled) and predicts the next hour; early stopping on a validation split.",
    "Compared all three with a naive baseline (same hour yesterday) using MSE, MAE, RMSE and R².",
])
r.h2("Exploring the data")
r.fig(fig_path('fig1_eda.png'), "Figure 1. Full-year series, average by hour, average by weekday, and the traffic distribution.")
r.fig(fig_path('fig2_decomposition.png'), "Figure 2. Additive seasonal decomposition with a 168-hour (weekly) period.")
r.p(f"The Augmented Dickey-Fuller test on the raw training series gave an ADF statistic of {adf_orig[0]:.1f} with p = {adf_orig[1]:.4f}, "
    f"so the series already tests as stationary at the 5% level: the strong 24-hour cycle dominates the slow upward trend of only 30 Mbps "
    "over the year. That means the d = 1 differencing in ARIMA(2,1,2) is not strictly required, but I kept the lab's specified order so the "
    "models can be compared as assigned. The decomposition cleanly separates the rising trend, the repeating weekly shape and the spiky residual.")
r.h2("Model 1: ARIMA(2,1,2)")
r.fig(fig_path('fig3_arima.png'), "Figure 3. ARIMA forecast for the whole test period.")
r.p(f"ARIMA's forecast flattens out to a constant after the first day (RMSE {arima_metrics['RMSE']:.1f} Mbps, R² {arima_metrics['R2']:.2f}). "
    "That is expected: a non-seasonal ARIMA has no way to carry the 24-hour and 168-hour cycles 1,752 steps into the future, so once the "
    "autoregressive terms decay it returns the mean. A seasonal model (SARIMA with period 24) or rolling one-step forecasts would do much better.")
r.h2("Model 2: Linear Regression with engineered features")
r.fig(fig_path('fig4_linear_regression.png'), "Figure 4. Linear-regression predictions on the test set and the ten largest standardized coefficients.")
r.p(f"With lag and seasonal features the linear model reaches R² = {lr_metrics['R2']:.3f} and RMSE = {lr_metrics['RMSE']:.1f} Mbps. "
    f"The largest standardized coefficients belong to {lr_importance.iloc[0]['feature']} and {lr_importance.iloc[1]['feature']} (the "
    "same hour one week ago and the trailing one-week average), followed by the yearly-season encoding and the 1-hour lag. That makes "
    "sense for this data: the weekly pattern is the strongest regular cycle, and the week-old values capture both the daily and the "
    "weekday/weekend shape at once, while the 1-hour lag tracks the current level.")
r.h2("Model 3: Simple LSTM")
r.fig(fig_path('fig5_lstm.png'), "Figure 5. LSTM one-step predictions for the first two weeks of the test set.")
r.p(f"The LSTM reaches RMSE = {lstm_metrics['RMSE']:.1f} Mbps and R² = {lstm_metrics['R2']:.3f} using only the raw last 24 hours, with no "
    "hand-made features. It learns the daily shape on its own, but it cannot see the weekly pattern because its window is only one day long.")
r.h2("Comparison")
r.table(comp)
r.fig(fig_path('fig6_comparison.png'), "Figure 6. Test RMSE for each model and three sample days of predictions.")
r.h2("What I learned")
r.p("The biggest lesson is that the forecasting setup matters as much as the model. ARIMA looks terrible here mostly because it was asked "
    "to forecast 73 days ahead with no seasonal terms, while the regression and the LSTM were given the previous hour and only had to "
    "predict one step ahead. The linear regression, which is the simplest model, did best because the engineered lag features hand it exactly "
    "the information that matters. The LSTM came close without any feature engineering, which is its appeal, but it needs more data, a longer "
    "window and more tuning to beat a well-built linear model. The random congestion spikes (1% of hours) are unpredictable from history and "
    "set a floor on every model's error; in a real network those would need separate anomaly detection rather than better forecasting.")
r.h2("Program output")
r.pre(log.getvalue())
r.code_file(os.path.abspath(__file__), "Appendix: Python code")
r.save(fig_path('Lab4_Report.html'))
print("report written")
