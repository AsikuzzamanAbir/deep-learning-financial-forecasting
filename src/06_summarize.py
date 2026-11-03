"""Step 3b: one comparison table for ALL models (baselines + every RNN configuration run so far).

For each RNN configuration:
  - "mean ± std over seeds": pooled 2020-2025 test metrics of each seed, then mean and std
  - "ensemble": the 5 seeds' return forecasts averaged per day, then evaluated (+ DM test vs naive)

Outputs
  results/comparison_all_models.csv
  results/comparison_mape_by_year.csv
  logs/06_summarize.log
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import LOG_DIR, TICKER, results_dir
from logger import Logger
from metrics import all_metrics, diebold_mariano

ap = argparse.ArgumentParser()
ap.add_argument("--ticker", default=TICKER)
TK = ap.parse_args().ticker
RESULTS_DIR = results_dir(TK)
log = Logger(LOG_DIR / ("06_summarize.log" if TK == TICKER else f"06_summarize_{TK}.log"))
log(f"Ticker: {TK}")
base = pd.read_csv(RESULTS_DIR / "predictions_baselines.csv", parse_dates=["target_date"])
naive = base[base.model == "Naive"].set_index("target_date").sort_index()
e_naive = (naive.close_true - naive.close_pred)


def evaluate(g):
    g = g.set_index("target_date").sort_index()
    assert g.index.equals(naive.index), "test days differ from the naive baseline"
    met = all_metrics(g.close_true.values, g.close_pred.values, g.ret_true.values, g.ret_pred.values)
    if (g.ret_pred == 0).all():
        dm, p = np.nan, np.nan
    else:
        dm, p = diebold_mariano((g.close_true - g.close_pred).values, e_naive.values)
    return {**met, "DM_vs_naive": dm, "DM_p": p}


rows, years = [], []
for model, g in base.groupby("model", sort=False):
    rows.append({"model": model, "kind": "baseline", "seeds": 1, **evaluate(g)})
    years.append(g.groupby("test_year").apply(lambda x: np.mean(np.abs(x.close_true - x.close_pred) / x.close_true) * 100).rename(model))

for d in sorted((RESULTS_DIR / "rnn").glob("*/predictions.csv")):
    P = pd.read_csv(d, parse_dates=["target_date"])
    name = d.parent.name
    if P.test_year.nunique() < 6:
        log(f"(skipping {name}: not all 6 test years present — quick/smoke run?)")
        continue
    per_seed = pd.DataFrame([evaluate(g) for _, g in P.groupby("seed")])
    ens = P.groupby("target_date").agg(close_t=("close_t", "first"), close_true=("close_true", "first"),
                                        ret_true=("ret_true", "first"), ret_pred=("ret_pred", "mean"),
                                        test_year=("test_year", "first")).reset_index()
    ens["close_pred"] = ens.close_t * np.exp(ens.ret_pred)
    rows.append({"model": name, "kind": "rnn-ensemble", "seeds": P.seed.nunique(), **evaluate(ens)})
    rows.append({"model": name, "kind": "rnn-seed-mean", "seeds": P.seed.nunique(),
                 **per_seed.mean().to_dict(),
                 **{f"{k}_std": v for k, v in per_seed[["MAE", "RMSE", "MAPE", "DA", "R2_oos"]].std().items()}})
    years.append(ens.groupby("test_year").apply(lambda x: np.mean(np.abs(x.close_true - x.close_pred) / x.close_true) * 100).rename(name))

T = pd.DataFrame(rows)
T.to_csv(RESULTS_DIR / "comparison_all_models.csv", index=False, float_format="%.6f")
Y = pd.concat(years, axis=1).T
Y.to_csv(RESULTS_DIR / "comparison_mape_by_year.csv", float_format="%.4f")

pd.set_option("display.width", 200)
cols = ["model", "kind", "MAE", "RMSE", "MAPE", "DA", "R2_oos", "DM_vs_naive", "DM_p"]
log(f"Pooled test metrics 2020-2025 ({len(naive):,} days). DM < 0 and p < 0.05 => significantly better than naive.")
log(T[T.kind != "rnn-seed-mean"][cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
sm = T[T.kind == "rnn-seed-mean"]
if len(sm):
    log("\nRNN variability across seeds (mean ± std of per-seed pooled metrics):")
    for _, r in sm.iterrows():
        log(f"  {r.model:<14} MAPE {r.MAPE:.4f} ± {r.MAPE_std:.4f} | DA {r.DA:.4f} ± {r.DA_std:.4f} | "
            f"R2oos {r.R2_oos:+.4f} ± {r.R2_oos_std:.4f}")
log("\nMAPE (%) per test year:")
log(Y.to_string(float_format=lambda x: f"{x:.3f}"))
