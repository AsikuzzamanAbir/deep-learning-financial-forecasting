"""Step 1b: data integrity checks + exploratory analysis for the report.

Outputs
  results/data_checks.json     integrity checks (missing, duplicates, OHLC consistency, gaps)
  results/eda_summary.json     descriptive statistics, stationarity tests, autocorrelation
  results/eda_stats_table.csv  table for the report
  figures/fig01_price_volume.png
  figures/fig02_returns_volatility.png
  figures/fig03_return_distribution.png
  figures/fig04_acf.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_FILE, FIG_DIR, RESULTS_DIR

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, RED, GREY = "#1f5fa8", "#c0392b", "#7f8c8d"

df = pd.read_csv(DATA_FILE, parse_dates=["Date"], index_col="Date")

# ---------------------------------------------------------------- integrity checks
bdays = pd.bdate_range(df.index[0], df.index[-1])
missing_bdays = bdays.difference(df.index)          # mostly US market holidays
gaps = df.index.to_series().diff().dt.days
checks = {
    "rows": int(len(df)),
    "first_date": str(df.index[0].date()),
    "last_date": str(df.index[-1].date()),
    "dates_strictly_increasing": bool(df.index.is_monotonic_increasing and df.index.is_unique),
    "duplicate_dates": int(df.index.duplicated().sum()),
    "missing_values_per_column": {c: int(v) for c, v in df.isna().sum().items()},
    "non_positive_prices": int((df[["Open", "High", "Low", "Close"]] <= 0).sum().sum()),
    "zero_volume_days": int((df["Volume"] == 0).sum()),
    "high_below_low": int((df["High"] < df["Low"]).sum()),
    "close_outside_high_low": int(((df["Close"] > df["High"] * 1.0001) |
                                   (df["Close"] < df["Low"] * 0.9999)).sum()),
    "weekdays_without_data": int(len(missing_bdays)),
    "weekdays_without_data_note": "expected ~9-10 US market holidays per year",
    "largest_calendar_gap_days": int(gaps.max()),
    "largest_gap_ends_on": str(gaps.idxmax().date()),
}
(RESULTS_DIR / "data_checks.json").write_text(json.dumps(checks, indent=2))

# ---------------------------------------------------------------- returns & stats
df["log_ret"] = np.log(df["Close"]).diff()
df["vol20"] = df["log_ret"].rolling(20).std() * np.sqrt(252)   # annualised 20-day volatility
r = df["log_ret"].dropna()

def adf(x):
    stat, p, *_ = adfuller(x.dropna(), autolag="AIC")
    return {"adf_stat": round(float(stat), 3), "p_value": float(f"{p:.3g}")}

lb_r = acorr_ljungbox(r, lags=[10], return_df=True).iloc[0]
lb_r2 = acorr_ljungbox(r**2, lags=[10], return_df=True).iloc[0]
summary = {
    "close_price": {"min": float(df.Close.min()), "max": float(df.Close.max()),
                    "first": float(df.Close.iloc[0]), "last": float(df.Close.iloc[-1])},
    "log_return": {"mean": float(r.mean()), "std": float(r.std()), "skew": float(stats.skew(r)),
                   "excess_kurtosis": float(stats.kurtosis(r)), "min": float(r.min()),
                   "min_date": str(r.idxmin().date()), "max": float(r.max()),
                   "max_date": str(r.idxmax().date()),
                   "share_up_days": float((r > 0).mean())},
    "jarque_bera_p": float(stats.jarque_bera(r).pvalue),
    "adf_close_price": adf(df["Close"]),
    "adf_log_return": adf(r),
    "ljung_box_returns_lag10_p": float(lb_r["lb_pvalue"]),
    "ljung_box_squared_returns_lag10_p": float(lb_r2["lb_pvalue"]),
    "lag1_autocorr_close": float(df["Close"].autocorr(1)),
    "lag1_autocorr_return": float(r.autocorr(1)),
}
(RESULTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))

tbl = df[["Open", "High", "Low", "Close", "Volume", "log_ret"]].describe().T
tbl.to_csv(RESULTS_DIR / "eda_stats_table.csv", float_format="%.4f")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(2, 1, figsize=(7.5, 4.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
ax[0].plot(df.index, df.Close, color=BLUE, lw=0.8)
ax[0].set_yscale("log")
ax[0].set_ylabel("Adjusted close (USD, log scale)")
ax[0].set_title("AAPL daily adjusted close and volume, 2010–2025")
ax[1].bar(df.index, df.Volume / 1e6, width=1.5, color=GREY)
ax[1].set_ylabel("Volume (M)")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig01_price_volume.png"); plt.close(fig)

fig, ax = plt.subplots(2, 1, figsize=(7.5, 4.5), sharex=True)
ax[0].plot(df.index, df.log_ret * 100, color=BLUE, lw=0.5)
ax[0].set_ylabel("Daily log return (%)")
ax[0].set_title("Daily log returns and 20-day annualised volatility")
ax[1].plot(df.index, df.vol20 * 100, color=RED, lw=0.8)
ax[1].set_ylabel("Volatility (%)")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig02_returns_volatility.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(r * 100, bins=150, density=True, color=BLUE, alpha=0.75, label="AAPL log returns")
xs = np.linspace(r.min(), r.max(), 400)
ax.plot(xs * 100, stats.norm.pdf(xs, r.mean(), r.std()) / 100, color=RED, lw=1.2, label="Normal, same mean/std")
ax.set_xlim(-10, 10); ax.set_xlabel("Daily log return (%)"); ax.set_ylabel("Density")
ax.set_title(f"Return distribution (excess kurtosis = {summary['log_return']['excess_kurtosis']:.1f})")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig03_return_distribution.png"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
plot_acf(df["Close"], lags=40, ax=ax[0], title="ACF: close price")
plot_acf(r, lags=40, ax=ax[1], zero=False, title="ACF: log return")
plot_acf(r**2, lags=40, ax=ax[2], zero=False, title="ACF: squared log return")
for a in ax:
    a.set_xlabel("Lag (trading days)")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig04_acf.png"); plt.close(fig)

print(json.dumps(checks, indent=2))
print(json.dumps(summary, indent=2))
print("Figures saved to", FIG_DIR)
