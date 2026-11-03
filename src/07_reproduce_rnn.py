"""Reproduction check for a neural configuration: reload every saved checkpoint, rebuild the test
windows from the frozen dataset, predict without training, compare with saved predictions.

  python src\\07_reproduce_rnn.py --name LSTM2-L30
  python src\\07_reproduce_rnn.py --name LSTM2-L30 --ticker MSFT
Output -> logs/07_reproduce_<name>.log
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import LOG_DIR, TICKER, model_dir, results_dir
from data_utils import load_frame, make_fold, to_price
from logger import Logger
from metrics import mape
from rnn_model import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--ticker", default=TICKER)
a = ap.parse_args()
tag = a.name if a.ticker == TICKER else f"{a.ticker}_{a.name}"
log = Logger(LOG_DIR / f"07_reproduce_{tag}.log")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

frame = load_frame(a.ticker)
saved = pd.read_csv(results_dir(a.ticker) / "rnn" / a.name / "predictions.csv")
ok_all = True
log(f"{'checkpoint':<16}{'days':>6}{'max |diff| USD':>16}{'MAPE %':>9}  status")
for ck in sorted((model_dir(a.ticker) / "rnn" / a.name).glob("seed*_*.pt")):
    seed, year = int(ck.stem.split("_")[0][4:]), int(ck.stem.split("_")[1])
    c = torch.load(ck, map_location=dev, weights_only=False)
    cfg = c["config"]
    feats = c.get("features", ["ret_close", "ret_overnight", "hl_range", "close_loc", "vol_ratio"])
    model = build_model(cfg["arch"], len(feats), cfg["hidden"], cfg["layers"], cfg["dropout"]).to(dev)
    model.load_state_dict(c["state_dict"])
    model.eval()
    f = make_fold(frame, cfg["lookback"], year, feats)
    with torch.no_grad():
        r_hat = model(torch.tensor(f.X_test, device=dev)).cpu().numpy() * c["y_sd"] + c["y_mu"]
    price = to_price(f.meta_test, r_hat)
    ref = saved[(saved.seed == seed) & (saved.test_year == year)].close_pred.to_numpy()
    diff = float(np.max(np.abs(price - ref)))
    ok = diff < 1e-3
    ok_all &= ok
    log(f"{ck.stem:<16}{len(price):>6}{diff:>16.2e}{mape(f.meta_test['close_next'].to_numpy(), price):>9.4f}  {'OK' if ok else 'MISMATCH'}")
log(f"\nAll reproduced predictions match the saved predictions: {ok_all}")
