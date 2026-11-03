"""Shared data pipeline used by EVERY model (baselines, LSTM, GRU, ...).

Problem formulation
  Input  : the last L trading days of 5 stationary features built from OHLCV (day t-L+1 ... t)
           (open-to-close return is NOT used: it equals ret_close - ret_overnight exactly, and
            perfectly collinear inputs make least-squares fits unstable across machines)
  Target : next-day log return  y_t = ln(C_{t+1} / C_t)
  Price  : the price forecast is recovered as  C_hat_{t+1} = C_t * exp(y_hat_t)

Walk-forward evaluation (expanding window, one fold per test year)
  fold 2020: train 2010-2018 | validation 2019 | test 2020
  fold 2021: train 2010-2019 | validation 2020 | test 2021
  ...
  fold 2025: train 2010-2023 | validation 2024 | test 2025
  A sample belongs to the split of its TARGET date (day t+1), so no target is ever
  seen during training. Inputs of the first test windows may come from the previous
  year; this is legitimate past information.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

sys.path.insert(0, str(Path(__file__).parent))
from config import TICKER, data_file

TEST_YEARS = [2020, 2021, 2022, 2023, 2024, 2025]
FEATURES = ["ret_close", "ret_overnight", "hl_range", "close_loc", "vol_ratio"]
FEATURE_SETS = {
    "base": FEATURES,                                  # main setting
    "ret_only": ["ret_close"],                         # ablation: past returns only
    "base+garch": FEATURES + ["garch_vol"],            # extension: GARCH(1,1) volatility forecast
}
FEATURE_DESCRIPTION = {
    "ret_close": "ln(C_t / C_{t-1})  daily close-to-close log return",
    "ret_overnight": "ln(O_t / C_{t-1})  overnight gap",
    "hl_range": "ln(H_t / L_t)  intraday range (volatility proxy)",
    "close_loc": "(C_t - L_t) / (H_t - L_t) - 0.5  where the close sits in the day's range",
    "vol_ratio": "ln(V_t) - mean(ln V_{t-20..t-1})  volume relative to its past 20 days",
    "garch_vol": "ln sigma_{t+1|t}  GARCH(1,1) one-step volatility forecast (params fitted on training years only)",
}


# ------------------------------------------------------------------ GARCH(1,1)
def _garch_var(e2, omega, alpha, beta, s2_0):
    """sigma2_t = omega + alpha*e_{t-1}^2 + beta*sigma2_{t-1}; returns sigma2_0..sigma2_n (n+1 values)."""
    x = omega + alpha * e2                                  # drives sigma2_{t+1}
    zi = np.array([beta * s2_0])
    s2_next, _ = lfilter([1.0], [1.0, -beta], x, zi=zi)    # sigma2_1..sigma2_n
    return np.concatenate([[s2_0], s2_next])


def garch11_fit(r_pct):
    """Gaussian quasi-maximum-likelihood GARCH(1,1) with constant mean. r_pct = returns in %."""
    v0 = float(np.var(r_pct))

    def nll(p):
        mu, omega, alpha, beta = p
        if alpha + beta >= 0.9999:
            return 1e10
        e = r_pct - mu
        s2 = _garch_var(e ** 2, omega, alpha, beta, v0)[:-1]
        return 0.5 * np.sum(np.log(s2) + e ** 2 / s2)

    x0 = [float(np.mean(r_pct)), 0.05 * v0, 0.08, 0.90]
    res = minimize(nll, x0, method="L-BFGS-B",
                   bounds=[(-1, 1), (1e-6, 10 * v0), (1e-6, 0.5), (1e-6, 0.9999)])
    mu, omega, alpha, beta = res.x
    return {"mu": mu, "omega": omega, "alpha": alpha, "beta": beta, "nll": float(res.fun), "v0": v0}


def garch_feature(ret, train_mask):
    """Fit GARCH(1,1) on training returns only, then filter the WHOLE series with those fixed
    parameters. Value at day t = ln sigma_{t+1|t}, which uses returns up to day t only."""
    r_pct = 100 * np.asarray(ret, dtype=float)
    p = garch11_fit(r_pct[train_mask])
    e2 = (r_pct - p["mu"]) ** 2
    s2 = _garch_var(e2, p["omega"], p["alpha"], p["beta"], p["v0"])[1:]   # sigma2_{t+1|t}
    return np.log(np.sqrt(s2) / 100), p


def load_frame(ticker=TICKER) -> pd.DataFrame:
    """Adjusted OHLCV + engineered features + target. Rows with incomplete history are dropped."""
    df = pd.read_csv(data_file(ticker), parse_dates=["Date"], index_col="Date").sort_index()
    o, h, l, c, v = (df[k] for k in ("Open", "High", "Low", "Close", "Volume"))
    out = pd.DataFrame(index=df.index)
    out["Close"] = c
    out["ret_close"] = np.log(c / c.shift(1))
    out["ret_overnight"] = np.log(o / c.shift(1))
    out["hl_range"] = np.log(h / l)
    rng = (h - l).replace(0, np.nan)
    out["close_loc"] = ((c - l) / rng - 0.5).fillna(0.0)
    logv = np.log(v.astype(float))
    out["vol_ratio"] = logv - logv.shift(1).rolling(20).mean()     # past-only window
    out["target"] = np.log(c.shift(-1) / c)                        # y_t = r_{t+1}
    out["next_date"] = pd.Series(df.index, index=df.index).shift(-1)
    out["next_close"] = c.shift(-1)
    return out.dropna()


@dataclass
class Fold:
    test_year: int
    X_train: np.ndarray; y_train: np.ndarray
    X_val: np.ndarray;   y_val: np.ndarray
    X_test: np.ndarray;  y_test: np.ndarray
    meta_train: pd.DataFrame; meta_val: pd.DataFrame; meta_test: pd.DataFrame
    mu: np.ndarray; sd: np.ndarray            # feature scaler (fitted on training rows only)
    info: dict = None                         # e.g. fitted GARCH parameters


def make_windows(frame: pd.DataFrame, lookback: int, features=FEATURES):
    """Return X [N, L, F] (unscaled), y [N], meta (one row per window, indexed by target date)."""
    F = frame[list(features)].to_numpy(np.float32)
    y = frame["target"].to_numpy(np.float32)
    idx = np.arange(lookback - 1, len(frame))
    X = np.stack([F[i - lookback + 1: i + 1] for i in idx])
    meta = pd.DataFrame({
        "input_end_date": frame.index[idx],
        "target_date": frame["next_date"].to_numpy()[idx],
        "close_t": frame["Close"].to_numpy()[idx],
        "close_next": frame["next_close"].to_numpy()[idx],
    })
    return X, y[idx], meta


def make_fold(frame: pd.DataFrame, lookback: int, test_year: int, features=FEATURES) -> Fold:
    info = {}
    if "garch_vol" in features:
        frame = frame.copy()
        train_rows = (pd.DatetimeIndex(frame["next_date"]).year < test_year - 1)
        frame["garch_vol"], info["garch"] = garch_feature(frame["ret_close"].to_numpy(), train_rows)
    X, y, meta = make_windows(frame, lookback, features)
    yr = pd.DatetimeIndex(meta["target_date"]).year
    tr, va, te = yr < test_year - 1, yr == test_year - 1, yr == test_year
    # Standardise features with statistics from the TRAINING windows only (no leakage).
    last_rows = X[tr][:, -1, :]                       # each training day counted once
    mu = last_rows.mean(0)
    sd = last_rows.std(0) + 1e-8
    Z = (X - mu) / sd
    m = lambda mask: meta[mask].reset_index(drop=True)
    return Fold(test_year, Z[tr], y[tr], Z[va], y[va], Z[te], y[te], m(tr), m(va), m(te), mu, sd, info)


def to_price(meta: pd.DataFrame, ret_pred: np.ndarray) -> np.ndarray:
    """C_hat_{t+1} = C_t * exp(r_hat)."""
    return meta["close_t"].to_numpy() * np.exp(ret_pred)
