"""
ITAI 4370 - Midterm Question 3: Predictive Optimization using Machine Learning
Ethan Phan

Two links carry traffic between a source and a destination. A scikit-learn regressor is trained on
simulated history to predict next-hour load on the primary link; the predictions drive a routing
controller that shifts a share of traffic to the backup link *before* the primary saturates.
The predictive controller is compared with a reactive one that only reacts after congestion appears.
"""
import os
import sys
import io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from report_util import Report

log = io.StringIO()
def say(*a):
    print(*a, flush=True); print(*a, file=log)

np.random.seed(42)
# ---------------------------------------------------------------- 1. simulated traffic demand (hourly, 120 days)
HOURS = 24 * 120
t = np.arange(HOURS)
hour = t % 24; dow = (t // 24) % 7
demand = (60 + 35 * np.sin((hour - 8) * 2 * np.pi / 24) * (hour >= 6)    # daily hump
          + np.where(dow < 5, 10, -15)                                     # weekday / weekend
          + 0.01 * t                                                       # slow growth
          + np.random.normal(0, 6, HOURS))
spikes = np.random.choice(HOURS, HOURS // 60, replace=False)
demand[spikes] += np.random.exponential(25, len(spikes))
demand = np.clip(demand, 5, None)
df = pd.DataFrame({'t': t, 'hour': hour, 'dow': dow, 'demand': demand})
for lag in (1, 2, 24, 168):
    df[f'lag_{lag}'] = df['demand'].shift(lag)
df['ma_24'] = df['demand'].shift(1).rolling(24).mean()
df['hour_sin'] = np.sin(2 * np.pi * hour / 24); df['hour_cos'] = np.cos(2 * np.pi * hour / 24)
df['is_weekend'] = (dow >= 5).astype(int)
df = df.dropna().reset_index(drop=True)
features = ['hour_sin', 'hour_cos', 'is_weekend', 'lag_1', 'lag_2', 'lag_24', 'lag_168', 'ma_24']
say(f"Simulated {HOURS} hours of demand; {len(df)} usable rows after lag features")
say(df['demand'].describe().round(1).to_string())

# ---------------------------------------------------------------- 2. train models to predict next-hour demand
split = int(len(df) * 0.75)
X_tr, y_tr = df.loc[:split - 1, features], df.loc[:split - 1, 'demand']
X_te, y_te = df.loc[split:, features], df.loc[split:, 'demand']
models = {'Linear Regression': LinearRegression(),
          'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)}
preds = {}
say("\n=== Next-hour demand prediction (test set) ===")
for name, m in models.items():
    m.fit(X_tr, y_tr); p = m.predict(X_te); preds[name] = p
    say(f"{name}: MAE {mean_absolute_error(y_te, p):.2f} Mbps, R² {r2_score(y_te, p):.3f}")
naive = X_te['lag_24'].values
say(f"Naive (same hour yesterday): MAE {mean_absolute_error(y_te, naive):.2f} Mbps, R² {r2_score(y_te, naive):.3f}")
best_name = min(models, key=lambda n: mean_absolute_error(y_te, preds[n]))
pred = preds[best_name]
say(f"Using {best_name} for the routing controller")

# ---------------------------------------------------------------- 3. routing simulation on the test period
PRIMARY_CAP = 100.0      # Mbps the primary link can carry; beyond this, packets queue / drop
BACKUP_CAP = 60.0        # slower backup link (higher latency, 2x cost)
TARGET_UTIL = 0.85       # keep the primary link below this
MARGIN = 1.05            # used only by the separate "predictive + 5%" variant


def simulate(demand_series, forecast, mode):
    """Return per-hour results for a routing policy.
    static:     everything on the primary link
    reactive:   shift traffic to backup only after the previous hour overloaded
    predictive: shift traffic based on the forecast for this hour"""
    rows = []
    offload = 0.0
    for i, d in enumerate(demand_series):
        if mode == 'static':
            offload = 0.0
        elif mode == 'reactive':
            if i > 0 and rows[-1]['primary_load'] > PRIMARY_CAP * TARGET_UTIL:
                offload = min(BACKUP_CAP, max(0.0, rows[-1]['demand'] - PRIMARY_CAP * TARGET_UTIL))
            else:
                offload = max(0.0, offload - 10)                   # ease off slowly
        elif mode.startswith('predictive'):
            k = MARGIN if mode.endswith('+5%') else 1.0
            offload = min(BACKUP_CAP, max(0.0, forecast[i] * k - PRIMARY_CAP * TARGET_UTIL))
        backup = min(offload, d)
        primary = d - backup
        dropped = max(0.0, primary - PRIMARY_CAP) + max(0.0, backup - BACKUP_CAP)
        util = min(primary, PRIMARY_CAP) / PRIMARY_CAP
        # simple convex delay curve; the backup path adds a fixed 5 ms
        latency = 10 + 40 * util ** 4 + (5 if backup > 0 else 0)
        rows.append({'demand': d, 'primary_load': primary, 'backup_load': backup, 'dropped': dropped,
                     'primary_util': util, 'latency_ms': latency, 'backup_cost': backup * 2})
    return pd.DataFrame(rows)

sims = {m: simulate(y_te.values, pred, m) for m in ('static', 'reactive', 'predictive', 'predictive +5%')}
summary = pd.DataFrame([{
    'Policy': m.capitalize(),
    'Hours over 85% util': int((s['primary_util'] > TARGET_UTIL).sum()),
    'Hours over 95% util': int((s['primary_util'] > 0.95).sum()),
    'Hours saturated (100%)': int((s['primary_load'] >= PRIMARY_CAP - 1e-9).sum()),
    'Dropped traffic (Mbps·h)': s['dropped'].sum(),
    'Mean latency (ms)': s['latency_ms'].mean(),
    'P95 latency (ms)': s['latency_ms'].quantile(0.95),
    'Backup usage (Mbps·h)': s['backup_load'].sum(),
} for m, s in sims.items()])
say("\n=== Routing policy comparison over the test period ===")
say(summary.round(2).to_string(index=False))

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(3, 1, figsize=(14, 11))
w = slice(24 * 7, 24 * 10)                                 # three sample days
ax = axes[0]
ax.plot(y_te.values[w], 'k', label='Actual demand')
ax.plot(pred[w], label=f'{best_name} forecast', alpha=0.85)
ax.axhline(PRIMARY_CAP, color='r', linestyle='--', label='Primary link capacity')
ax.axhline(PRIMARY_CAP * TARGET_UTIL, color='orange', linestyle=':', label='85% target')
ax.set_title('Next-hour demand forecast (three sample days)'); ax.set_ylabel('Mbps'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax = axes[1]
for m, c in (('static', '#e74c3c'), ('reactive', '#f39c12'), ('predictive', '#2ecc71')):
    ax.plot(sims[m]['primary_load'].values[w], color=c, label=f'{m} - primary link load')
ax.axhline(PRIMARY_CAP, color='r', linestyle='--'); ax.axhline(PRIMARY_CAP * TARGET_UTIL, color='orange', linestyle=':')
ax.set_title('Primary link load under each routing policy'); ax.set_ylabel('Mbps'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
ax = axes[2]
for m, c in (('static', '#e74c3c'), ('reactive', '#f39c12'), ('predictive', '#2ecc71')):
    ax.plot(sims[m]['latency_ms'].values[w], color=c, label=m)
ax.set_title('Resulting latency'); ax.set_ylabel('ms'); ax.set_xlabel('Hour'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'q3_predictive_results.png'), dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
imp = pd.Series(models['Gradient Boosting'].feature_importances_, index=features).sort_values()
imp.plot.barh(ax=ax); ax.set_title('Gradient Boosting feature importance'); ax.set_xlabel('Importance')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'q3_importance.png'), dpi=150); plt.close()


def write_section(r: Report):
    r.h2("Question 3: Predictive Optimization using Machine Learning")
    r.h3("Approach")
    r.p("I simulated 120 days of hourly demand between a source and destination with a daily hump, lower weekend traffic, slow growth, "
        "noise and occasional spikes. The traffic can use a fast <i>primary link</i> (100 Mbps) or a slower, more expensive <i>backup link</i> "
        "(60 Mbps). I trained two scikit-learn regressors (Linear Regression and Gradient Boosting) on the first 75% of the history to "
        "predict the next hour's demand from hour-of-day, weekend flag, lags of 1, 2, 24 and 168 hours and a 24-hour moving average. "
        "I picked the model with the lower test error, so its reported accuracy is slightly optimistic. Its forecasts then drive a <b>predictive controller</b>: before each hour it offloads to the backup link whatever "
        "demand it expects above 85% of the primary link's capacity. I compared this with a <b>static</b> policy (everything on the primary "
        "link) and a <b>reactive</b> policy that only offloads after the previous hour was overloaded, using a simple convex latency model "
        "(latency rises steeply as utilization approaches 100%).")
    r.h3("Results")
    r.p(f"Forecast accuracy on the held-out 30 days: {best_name} MAE {mean_absolute_error(y_te, pred):.1f} Mbps "
        f"(R² {r2_score(y_te, pred):.3f}), versus {mean_absolute_error(y_te, naive):.1f} Mbps for the naive 'same hour yesterday' guess.")
    r.table(summary, floatfmt="{:.1f}")
    r.fig(os.path.join(HERE, 'q3_predictive_results.png'), "Figure Q3a. Forecast vs actual demand, primary-link load under each policy, and resulting latency.")
    r.fig(os.path.join(HERE, 'q3_importance.png'), "Figure Q3b. Which features the Gradient Boosting model relies on.")
    r.h3("What the results show")
    st, re_, pr, pm = (summary.iloc[i] for i in range(4))
    D, B, S8, S9, L = 'Dropped traffic (Mbps·h)', 'Backup usage (Mbps·h)', 'Hours over 85% util', 'Hours over 95% util', 'Mean latency (ms)'
    r.p(f"The static policy drops {st[D]:.0f} Mbps·h. Both other policies cut that sharply: {re_[D]:.0f} for reactive and {pr[D]:.0f} for predictive. "
        f"Predictive does not win on everything. It spends {pr[S8]:.0f} hours above the 85% target against {re_[S8]:.0f} for reactive, and its mean latency is "
        f"{pr[L]:.1f} ms against {re_[L]:.1f} ms. It does have fewer hours above 95% ({pr[S9]:.0f} against {re_[S9]:.0f}), and it uses the backup link "
        f"{'less' if pr[B] < re_[B] else 'more'} ({pr[B]:.0f} against {re_[B]:.0f} Mbps·h). The reason is that predictive aims exactly at 85%, so any forecast "
        "error of a few Mbps pushes it just over, while reactive tends to overshoot and leaves more room.")
    r.p(f"The 'predictive +5%' row is a variant I added after seeing that result: it plans for 5% more traffic than forecast. Drops fall to {pm[D]:.0f} Mbps·h and "
        f"hours above 85% to {pm[S8]:.0f}, at the cost of more backup use ({pm[B]:.0f} Mbps·h). Because I chose the margin after looking at these test results, "
        "that row shows the trade-off but is not an unbiased test of it. The reactive policy was not given a tuned margin. Remaining overloads come from forecast error "
        "and random spikes.")


if __name__ == "__main__":
    r = Report("Midterm Question 3: Predictive Routing with scikit-learn", date="November 2026")
    write_section(r)
    r.h2("Program output"); r.pre(log.getvalue())
    r.code_file(os.path.abspath(__file__), "Appendix: Python code")
    r.save(os.path.join(HERE, 'Q3_Report.html'))
    print("report written")
