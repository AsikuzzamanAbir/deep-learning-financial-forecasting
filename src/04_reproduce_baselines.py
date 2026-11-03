"""MANDATORY reproduction check (rubric): reload every saved Linear Regression model,
rebuild the test windows from the frozen dataset, predict WITHOUT any training, and compare
with the predictions saved by 03_baselines.py. Console output -> logs/04_reproduce_baselines.log
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import DATA_FILE, LOG_DIR, META_FILE, MODEL_DIR, RESULTS_DIR
from data_utils import TEST_YEARS, load_frame, make_fold, to_price
from logger import Logger
from metrics import mape, rmse

log = Logger(LOG_DIR / "04_reproduce_baselines.log")
expected = json.loads(META_FILE.read_text())["sha256_adjusted_csv"]
actual = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
log(f"Dataset SHA-256 {actual[:16]}... matches frozen copy: {actual == expected}")

frame = load_frame()
saved = pd.read_csv(RESULTS_DIR / "predictions_baselines.csv")
all_ok = True
log(f"{'model':<8}{'year':>6}{'days':>6}{'max |diff| (USD)':>18}{'RMSE':>9}{'MAPE %':>9}  status")
for L in (10, 30, 60):
    for year in TEST_YEARS:
        w = np.load(MODEL_DIR / "baselines" / f"LR_L{L}_{year}.npz")
        f = make_fold(frame, L, year)
        r_hat = f.X_test.reshape(len(f.X_test), -1).astype(np.float64) @ w["coef"] + w["intercept"]
        price = to_price(f.meta_test, r_hat)
        ref = saved[(saved.model == f"LR-L{L}") & (saved.test_year == year)].close_pred.to_numpy()
        diff = float(np.max(np.abs(price - ref)))
        ok = diff < 1e-3
        all_ok &= ok
        y = f.meta_test["close_next"].to_numpy()
        log(f"LR-L{L:<4}{year:>6}{len(price):>6}{diff:>18.2e}{rmse(y, price):>9.4f}{mape(y, price):>9.4f}  {'OK' if ok else 'MISMATCH'}")
log(f"\nAll reproduced predictions match the saved predictions: {all_ok}")
