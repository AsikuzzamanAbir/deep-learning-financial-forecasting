"""Step 3: train an LSTM/GRU configuration with the walk-forward protocol.

For every test year (2020-2025) and every seed:
  1. Build windows; standardise features AND target with training statistics only.
  2. Train with mini-batches of 64 windows drawn in random order from the TRAINING years only
     (the split itself is chronological: train < validation year < test year).
  3. Adam (lr 1e-3), MSE loss, gradient clipping 1.0, up to 100 epochs.
  4. Early stopping on the validation-year MSE (patience 10); best weights are restored.
  5. Predict the test year once. The test year is never used for any decision.

Example:
  python src\\05_train_rnn.py --name LSTM1-L30 --arch lstm --layers 1 --lookback 30
  python src\\05_train_rnn.py --name TEST --quick          (1 seed, 1 year, 3 epochs: smoke test)

Outputs (results/rnn/<name>/ and models/rnn/<name>/):
  predictions.csv  one row per (seed, test day)
  history.csv      train / validation loss per epoch (learning curves)
  splits.csv       train / validation / test metrics per seed and year
  config.json      configuration + parameter count + shape table
  seed<k>_<year>.pt  saved weights (used by 07_reproduce_rnn.py)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import LOG_DIR, TICKER, model_dir, results_dir
from data_utils import FEATURE_SETS, TEST_YEARS, load_frame, make_fold, to_price
from logger import Logger
from metrics import all_metrics
from rnn_model import build_model, count_params, shape_table

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--arch", default="lstm", choices=["lstm", "gru", "cnnlstm", "transformer"])
ap.add_argument("--features", default="base", choices=list(FEATURE_SETS))
ap.add_argument("--ticker", default=TICKER)
ap.add_argument("--weight_decay", type=float, default=0.0)
ap.add_argument("--layers", type=int, default=1)
ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--dropout", type=float, default=0.2)
ap.add_argument("--lookback", type=int, default=30)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()
years = TEST_YEARS
if args.quick:
    args.seeds, years, args.epochs = [0], [2020], 3

out_dir = results_dir(args.ticker) / "rnn" / args.name
mdl_dir = model_dir(args.ticker) / "rnn" / args.name
out_dir.mkdir(parents=True, exist_ok=True)
mdl_dir.mkdir(parents=True, exist_ok=True)
tag = args.name if args.ticker == TICKER else f"{args.ticker}_{args.name}"
log = Logger(LOG_DIR / f"05_train_{tag}.log")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f"Config: {vars(args)} | device: {dev}")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(X[i:i + 1024]) for i in range(0, len(X), 1024)]).cpu().numpy()


frame = load_frame(args.ticker)
FEATS = FEATURE_SETS[args.features]
F = len(FEATS)
build = lambda: build_model(args.arch, F, args.hidden, args.layers, args.dropout)
probe = build()
shapes = shape_table(probe, args.lookback, F, args.batch)
log("\nArchitecture (B = batch):")
for name, shp, n in shapes:
    log(f"  {name:<40} {str(shp):<16} {n:>8,} params" if shp != "" else f"  {name:<57} {n:>8,} params")
(out_dir / "config.json").write_text(json.dumps({**vars(args), "feature_list": FEATS,
    "n_params": count_params(probe), "shapes": [[a, list(b) if b != '' else '', c] for a, b, c in shapes]}, indent=2))

preds, hist, splits = [], [], []
t_start = time.time()
for year in years:
    fold = make_fold(frame, args.lookback, year, FEATS)
    if fold.info.get("garch"):
        g = fold.info["garch"]
        log(f"  GARCH(1,1) fitted on training years for {year}: omega {g['omega']:.4f} alpha {g['alpha']:.4f} "
            f"beta {g['beta']:.4f} (persistence {g['alpha'] + g['beta']:.4f})")
    y_mu, y_sd = float(fold.y_train.mean()), float(fold.y_train.std())
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
    Xtr, Xva, Xte = T(fold.X_train), T(fold.X_val), T(fold.X_test)
    ytr, yva = T((fold.y_train - y_mu) / y_sd), T((fold.y_val - y_mu) / y_sd)

    for seed in args.seeds:
        set_seed(seed)
        model = build().to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        best, best_state, best_ep, wait = float("inf"), None, 0, 0
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(Xtr), generator=gen).to(dev)
            tot = 0.0
            for i in range(0, len(perm), args.batch):
                b = perm[i:i + args.batch]
                opt.zero_grad()
                loss = torch.nn.functional.mse_loss(model(Xtr[b]), ytr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(b)
            tr_loss = tot / len(perm)
            va_loss = float(np.mean((predict(model, Xva) - yva.cpu().numpy()) ** 2))
            hist.append({"test_year": year, "seed": seed, "epoch": ep, "train_mse": tr_loss, "val_mse": va_loss})
            if va_loss < best - 1e-6:
                best, best_ep, wait = va_loss, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= args.patience:
                    break
        model.load_state_dict(best_state)
        torch.save({"state_dict": best_state, "config": vars(args), "features": FEATS, "y_mu": y_mu, "y_sd": y_sd,
                    "mu": fold.mu, "sd": fold.sd, "best_epoch": best_ep},
                   mdl_dir / f"seed{seed}_{year}.pt")

        for split, X, y, meta in (("train", Xtr, fold.y_train, fold.meta_train),
                                  ("val", Xva, fold.y_val, fold.meta_val),
                                  ("test", Xte, fold.y_test, fold.meta_test)):
            r_hat = predict(model, X) * y_sd + y_mu
            splits.append({"test_year": year, "seed": seed, "split": split, "best_epoch": best_ep,
                           "pred_std": float(r_hat.std()), "true_std": float(y.std()),
                           **all_metrics(meta["close_next"].to_numpy(), to_price(meta, r_hat), y, r_hat)})
            if split == "test":
                m = fold.meta_test
                preds.append(pd.DataFrame({
                    "model": args.name, "seed": seed, "test_year": year,
                    "target_date": m["target_date"].to_numpy(), "close_t": m["close_t"].to_numpy(),
                    "close_true": m["close_next"].to_numpy(), "close_pred": to_price(m, r_hat),
                    "ret_true": y, "ret_pred": r_hat}))
        s = splits[-1]
        log(f"  year {year} seed {seed}: best epoch {best_ep:>3} | val MSE {best:.4f} | "
            f"test MAPE {s['MAPE']:.4f}% DA {s['DA']:.3f} R2oos {s['R2_oos']:+.4f} | {time.time() - t0:.1f}s")

pd.concat(preds).to_csv(out_dir / "predictions.csv", index=False)
pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
S = pd.DataFrame(splits)
S.to_csv(out_dir / "splits.csv", index=False, float_format="%.6f")
log("\nMean over years and seeds (train / val / test):")
log(S.groupby("split", sort=False)[["MAPE", "DA", "R2_oos", "pred_std", "true_std"]].mean().to_string(float_format=lambda x: f"{x:.4f}"))
log(f"Total time {time.time() - t_start:.0f}s")
