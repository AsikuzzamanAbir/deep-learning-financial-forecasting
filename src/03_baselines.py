"""Step 2: baseline models, evaluated with the walk-forward protocol (test years 2020-2025).

Baselines
  Naive (random walk)   r_hat = 0                    ->  C_hat_{t+1} = C_t
  Historical mean       r_hat = mean of training returns (constant "drift")
  SMA-5                 C_hat_{t+1} = mean(C_{t-4..t})          (moving-average method, related work [4])
  EMA-5                 C_hat_{t+1} = EMA_span5(C)_t
  Linear Regression     r_hat = w . vec(X_window) + b,  lookback L in {10, 30, 60}
                        fitted by ordinary least squares on the TRAINING windows only

Outputs
  results/predictions_baselines.csv       one row per (model, test day)
  results/metrics_baselines_by_fold.csv   metrics per model and test year
  results/metrics_baselines_pooled.csv    metrics over all 1,508 test days + DM test vs naive
  results/metrics_baselines_splits.csv    LR train / validation / test metrics (overfitting check)
  models/baselines/LR_L{L}_{year}.npz     fitted LR weights (used by 04_reproduce_baselines.py)
  logs/03_baselines.log
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).parent))
from config import LOG_DIR, TICKER, model_dir, results_dir
from data_utils import TEST_YEARS, load_frame, make_fold, to_price
from logger import Logger
from metrics import all_metrics, diebold_mariano

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default=TICKER)
TK = ap.parse_args().ticker
RESULTS_DIR, MODEL_DIR = results_dir(TK), model_dir(TK)
LOOKBACKS = [10, 30, 60]
log = Logger(LOG_DIR / ("03_baselines.log" if TK == TICKER else f"03_baselines_{TK}.log"))
(MODEL_DIR / "baselines").mkdir(parents=True, exist_ok=True)

frame = load_frame(TK)
sma5 = frame["Close"].rolling(5).mean()
ema5 = frame["Close"].ewm(span=5, adjust=False).mean()
log(f"{TK} feature frame: {len(frame)} days, {frame.index[0].date()} -> {frame.index[-1].date()}")

preds, split_rows = [], []


def add(model, fold, meta, r_pred):
    preds.append(pd.DataFrame({
        "model": model, "test_year": fold.test_year,
        "target_date": meta["target_date"].to_numpy(),
        "close_t": meta["close_t"].to_numpy(), "close_true": meta["close_next"].to_numpy(),
        "close_pred": to_price(meta, r_pred), "ret_true": fold.y_test, "ret_pred": r_pred,
    }))


for year in TEST_YEARS:
    fold = make_fold(frame, 60, year)          # test windows are identical for every lookback <= 60
    m = fold.meta_test
    log(f"\n=== Test year {year}: train {len(fold.y_train)} | val {len(fold.y_val)} | test {len(fold.y_test)} days")
    end_dates = pd.DatetimeIndex(m["input_end_date"])

    add("Naive", fold, m, np.zeros(len(m)))
    add("HistMean", fold, m, np.full(len(m), fold.y_train.mean()))
    add("SMA-5", fold, m, np.log(sma5.loc[end_dates].to_numpy() / m["close_t"].to_numpy()))
    add("EMA-5", fold, m, np.log(ema5.loc[end_dates].to_numpy() / m["close_t"].to_numpy()))

    for L in LOOKBACKS:
        f = make_fold(frame, L, year)
        assert np.array_equal(f.meta_test["target_date"].to_numpy(), m["target_date"].to_numpy())
        flat = lambda X: X.reshape(len(X), -1).astype(np.float64)
        lr = LinearRegression().fit(flat(f.X_train), f.y_train)
        np.savez(MODEL_DIR / "baselines" / f"LR_L{L}_{year}.npz",
                 coef=lr.coef_, intercept=lr.intercept_, mu=f.mu, sd=f.sd)
        add(f"LR-L{L}", f, f.meta_test, lr.predict(flat(f.X_test)))
        for split, X, y, mm in (("train", f.X_train, f.y_train, f.meta_train),
                                ("val", f.X_val, f.y_val, f.meta_val),
                                ("test", f.X_test, f.y_test, f.meta_test)):
            p = lr.predict(flat(X))
            split_rows.append({"model": f"LR-L{L}", "test_year": year, "split": split,
                               **all_metrics(mm["close_next"].to_numpy(), to_price(mm, p), y, p)})
        log(f"  LR-L{L}: {lr.coef_.size + 1} parameters, train windows {len(f.y_train)}")

P = pd.concat(preds, ignore_index=True)
P.to_csv(RESULTS_DIR / "predictions_baselines.csv", index=False)

# ---- metrics per fold
rows = []
for (model, year), g in P.groupby(["model", "test_year"], sort=False):
    rows.append({"model": model, "test_year": year,
                 **all_metrics(g.close_true.values, g.close_pred.values, g.ret_true.values, g.ret_pred.values)})
by_fold = pd.DataFrame(rows)
by_fold.to_csv(RESULTS_DIR / "metrics_baselines_by_fold.csv", index=False, float_format="%.6f")

# ---- pooled metrics over all test years + Diebold-Mariano vs naive (squared price errors)
naive = P[P.model == "Naive"].reset_index(drop=True)
e_naive = naive.close_true - naive.close_pred
rows = []
for model, g in P.groupby("model", sort=False):
    g = g.reset_index(drop=True)
    assert (g.target_date.values == naive.target_date.values).all()
    met = all_metrics(g.close_true.values, g.close_pred.values, g.ret_true.values, g.ret_pred.values)
    dm, p = (np.nan, np.nan) if model == "Naive" else diebold_mariano((g.close_true - g.close_pred).values, e_naive.values)
    rows.append({"model": model, **met, "DM_vs_naive": dm, "DM_p": p})
pooled = pd.DataFrame(rows)
pooled.to_csv(RESULTS_DIR / "metrics_baselines_pooled.csv", index=False, float_format="%.6f")
splits = pd.DataFrame(split_rows)
splits.to_csv(RESULTS_DIR / "metrics_baselines_splits.csv", index=False, float_format="%.6f")

pd.set_option("display.width", 160)
log("\nPooled test metrics, all test years 2020-2025 (prices in USD, MAPE in %):")
log(pooled.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
log("\nMAPE (%) per test year:")
log(by_fold.pivot(index="model", columns="test_year", values="MAPE").loc[pooled.model]
    .to_string(float_format=lambda x: f"{x:.3f}"))
log("\nLR mean over folds: train / validation / test")
log(splits.groupby(["model", "split"], sort=False)[["MAPE", "DA", "R2_oos"]].mean()
    .to_string(float_format=lambda x: f"{x:.4f}"))
