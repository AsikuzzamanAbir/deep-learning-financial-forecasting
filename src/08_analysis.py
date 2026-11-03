"""Step 5: every figure and table used in the report (no training; reads saved predictions).

Main model for the detailed analysis = LSTM2-L30, the configuration with the best VALIDATION
score in step 3 (selected without looking at the test years). Seed-ensemble forecasts
(mean of 5 seeds) are used unless stated otherwise.

Figures -> figures/fig05 ... fig17       Tables -> results/tables/*.csv
Console summary -> logs/08_analysis.log
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).parent))
from config import FIG_DIR, LOG_DIR, RESULTS_DIR, results_dir
from data_utils import TEST_YEARS, load_frame
from logger import Logger
from metrics import all_metrics, diebold_mariano

log = Logger(LOG_DIR / "08_analysis.log")
TAB = RESULTS_DIR / "tables"
TAB.mkdir(exist_ok=True)

# ---------------------------------------------------------------- style
BLUE, ORANGE, AQUA, VIOLET, RED = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"
INK, INK2, GRID, GREY = "#0b0b0b", "#52514e", "#e4e3df", "#9a9893"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9.5,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.4,
})
SELECTED = "LSTM2-L30"
LABEL = {
    "Naive": "Naive (random walk)", "HistMean": "Historical mean", "SMA-5": "SMA-5", "EMA-5": "EMA-5",
    "LR-L10": "Linear reg. L=10", "LR-L30": "Linear reg. L=30", "LR-L60": "Linear reg. L=60",
    "LSTM1-L10": "LSTM 1-layer L=10", "LSTM1-L30": "LSTM 1-layer L=30", "LSTM1-L60": "LSTM 1-layer L=60",
    "LSTM2-L10": "LSTM 2-layer L=10", "LSTM2-L30": "LSTM 2-layer L=30 (selected)", "LSTM2-L60": "LSTM 2-layer L=60",
    "GRU2-L30": "GRU 2-layer", "CNNLSTM-L30": "CNN-LSTM", "TRANSF-L30": "Transformer",
    "LSTM2-L30-GARCH": "+ GARCH volatility", "LSTM2-L30-RETONLY": "Returns only",
    "LSTM2-L30-H32": "Hidden 32", "LSTM2-L30-H128": "Hidden 128", "LSTM2-L30-D0": "Dropout 0.0",
    "LSTM2-L30-D04": "Dropout 0.4", "LSTM2-L30-LR1e-4": "Learning rate 1e-4",
}
lab = lambda m: LABEL.get(m, m)


def save(fig, name):
    fig.savefig(FIG_DIR / name)
    plt.close(fig)
    log(f"  saved figures/{name}")


# ---------------------------------------------------------------- load everything
frame = load_frame()
base = pd.read_csv(RESULTS_DIR / "predictions_baselines.csv", parse_dates=["target_date"])
naive = base[base.model == "Naive"].set_index("target_date").sort_index()
rnn_dirs = sorted(d for d in (RESULTS_DIR / "rnn").iterdir()
                  if (d / "predictions.csv").exists() and not d.name.startswith("TEST"))
seed_preds, ens, splits, hist, cfg = {}, {}, {}, {}, {}
for d in rnn_dirs:
    P = pd.read_csv(d / "predictions.csv", parse_dates=["target_date"])
    if P.test_year.nunique() < len(TEST_YEARS):
        continue
    seed_preds[d.name] = P
    e = P.groupby("target_date").agg(test_year=("test_year", "first"), close_t=("close_t", "first"),
                                      close_true=("close_true", "first"), ret_true=("ret_true", "first"),
                                      ret_pred=("ret_pred", "mean")).sort_index()
    e["close_pred"] = e.close_t * np.exp(e.ret_pred)
    ens[d.name] = e
    splits[d.name] = pd.read_csv(d / "splits.csv")
    hist[d.name] = pd.read_csv(d / "history.csv")
    cfg[d.name] = json.loads((d / "config.json").read_text())
for m, g in base.groupby("model"):
    ens[m] = g.set_index("target_date").sort_index()
log(f"Loaded {len(seed_preds)} neural configurations and {base.model.nunique()} baselines")

e_naive = (naive.close_true - naive.close_pred).values


def evaluate(e):
    met = all_metrics(e.close_true.values, e.close_pred.values, e.ret_true.values, e.ret_pred.values)
    if (e.ret_pred == 0).all():
        met["DM"], met["DM_p"] = np.nan, np.nan
    else:
        met["DM"], met["DM_p"] = diebold_mariano((e.close_true - e.close_pred).values, e_naive)
    met["share_up_pred"] = float((e.ret_pred > 0).mean())
    met["pred_std_ratio"] = float(e.ret_pred.std() / e.ret_true.std())
    return met


# ================================================================= TABLE: experiment list
rows = []
for m, c in cfg.items():
    s = splits[m]
    rows.append({"name": m, "label": lab(m), "arch": c["arch"], "layers": c["layers"], "hidden": c["hidden"],
                 "dropout": c["dropout"], "lookback": c["lookback"], "lr": c["lr"],
                 "features": c.get("features", "base") if isinstance(c.get("features"), str) else "base",
                 "n_params": c["n_params"], "fits": len(s[s.split == "test"]),
                 "mean_best_epoch": s[s.split == "test"].best_epoch.mean(),
                 "share_best_epoch_1": (s[s.split == "test"].best_epoch == 1).mean()})
exp = pd.DataFrame(rows)
exp.to_csv(TAB / "table_experiments.csv", index=False, float_format="%.3f")
log(f"Neural fits on AAPL: {exp.fits.sum()} (plus 60 on MSFT/SPY); LR fits: 18")

# ================================================================= TABLE: main comparison
rows = []
for m, e in ens.items():
    r = {"model": m, "label": lab(m), **evaluate(e)}
    if m in seed_preds:
        per = [all_metrics(g.close_true.values, g.close_pred.values, g.ret_true.values, g.ret_pred.values)
               for _, g in seed_preds[m].groupby("seed")]
        per = pd.DataFrame(per)
        r.update({"MAPE_seed_std": per.MAPE.std(), "R2_seed_mean": per.R2_oos.mean(),
                  "R2_seed_std": per.R2_oos.std(), "DA_seed_std": per.DA.std()})
        val = splits[m][splits[m].split == "val"]
        r.update({"val_MAPE": val.MAPE.mean(), "val_R2": val.R2_oos.mean()})
    rows.append(r)
comp = pd.DataFrame(rows)
comp.to_csv(TAB / "table_main_comparison.csv", index=False, float_format="%.5f")
log("\nMain comparison (seed ensembles), sorted by test MAPE:")
log(comp.sort_values("MAPE")[["model", "MAPE", "RMSE", "DA", "R2_oos", "DM", "DM_p", "share_up_pred",
                              "pred_std_ratio"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ================================================================= FIG 05: walk-forward folds
fig, ax = plt.subplots(figsize=(7.2, 2.6))
for i, y in enumerate(TEST_YEARS):
    yy = len(TEST_YEARS) - 1 - i
    ax.add_patch(Rectangle((2010, yy - 0.35), (y - 1) - 2010, 0.7, color=BLUE, lw=0))
    ax.add_patch(Rectangle((y - 1, yy - 0.35), 1, 0.7, color=ORANGE, lw=0))
    ax.add_patch(Rectangle((y, yy - 0.35), 1, 0.7, color=AQUA, lw=0))
    ax.text(2009.8, yy, f"Fold {i + 1}", ha="right", va="center", color=INK2)
    ax.text(2010.15, yy, f"train 2010–{y - 2}", va="center", color="white", fontsize=7.5)
ax.set_xlim(2007.6, 2026.2); ax.set_ylim(-0.7, len(TEST_YEARS) - 0.3)
ax.set_yticks([]); ax.grid(False); ax.spines["left"].set_visible(False)
ax.set_xticks(range(2010, 2027, 2))
for c, t in ((BLUE, "Training"), (ORANGE, "Validation (early stopping)"), (AQUA, "Test (evaluated once)")):
    ax.add_patch(Rectangle((0, 0), 0, 0, color=c, label=t))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
ax.set_title("Expanding-window walk-forward evaluation: 6 folds, test years 2020–2025")
save(fig, "fig05_walk_forward_folds.png")

# ================================================================= FIG 06: learning curves (selected model)
H = hist[SELECTED]
fig, axs = plt.subplots(2, 3, figsize=(7.5, 4.2), sharex=True)
for ax, y in zip(axs.flat, TEST_YEARS):
    h = H[H.test_year == y]
    for s, g in h.groupby("seed"):
        ax.plot(g.epoch, g.train_mse, color=BLUE, lw=0.9, alpha=0.6, label="Training" if s == 0 else None)
        ax.plot(g.epoch, g.val_mse, color=ORANGE, lw=0.9, alpha=0.8, label="Validation" if s == 0 else None)
        b = g.loc[g.val_mse.idxmin()]
        ax.plot(b.epoch, b.val_mse, "o", ms=3.5, color=ORANGE, mec="white", mew=0.6)
    ax.set_title(f"Test year {y} (val {y - 1})", fontsize=8.5)
for ax in axs[1]:
    ax.set_xlabel("Epoch")
for ax in axs[:, 0]:
    ax.set_ylabel("MSE (standardised)")
axs[0, 0].legend(loc="upper right", fontsize=7)
fig.suptitle("Learning curves of the selected LSTM (5 seeds per fold; dot = epoch kept by early stopping)",
             fontsize=9.5, fontweight="bold")
fig.tight_layout()
save(fig, "fig06_learning_curves.png")

# ================================================================= FIG 07: model comparison (R2_oos)
order = ["HistMean", "LR-L10", "LR-L30", "LR-L60", "LSTM1-L10", "LSTM1-L30", "LSTM1-L60", "LSTM2-L10",
         "LSTM2-L30", "LSTM2-L60", "GRU2-L30", "CNNLSTM-L30", "TRANSF-L30"]
C = comp.set_index("model")
fig, ax = plt.subplots(figsize=(6.8, 4.0))
for i, m in enumerate(order[::-1]):
    r = C.loc[m]
    color = GREY if m == "HistMean" else (VIOLET if m.startswith("LR") else BLUE)
    if m in seed_preds:
        ax.errorbar(r.R2_seed_mean * 100, i, xerr=r.R2_seed_std * 100, fmt="none", ecolor=color, elinewidth=1, capsize=2)
        ax.plot(r.R2_oos * 100, i, "D", ms=6, color=color, mec="white", mew=0.8)
    else:
        ax.plot(r.R2_oos * 100, i, "o", ms=7, color=color, mec="white", mew=0.8)
    ax.text(ax.get_xlim()[1] if False else 1.1, i, f"MAPE {r.MAPE:.3f}%  p={r.DM_p:.2f}", va="center",
            fontsize=7, color=INK2)
ax.axvline(0, color=INK, lw=1)
ax.text(0.1, -0.75, "naive = 0", fontsize=7, color=INK)
ax.set_yticks(range(len(order))); ax.set_yticklabels([lab(m) for m in order[::-1]]); ax.set_ylim(-1, len(order) - 0.5)
ax.set_xlabel("Out-of-sample R² vs naive forecast (%)   (> 0 = better than naive)")
ax.set_xlim(-12.5, 3.5)
ax.set_title("Test 2020–2025: no model beats the random walk significantly\n"
             "(diamond = 5-seed ensemble, bar = mean ± SD over seeds, p = Diebold–Mariano vs naive)")
save(fig, "fig07_model_comparison.png")

# ================================================================= FIG 08: relative MAPE per year
models_y = ["HistMean", "LR-L10", "LSTM1-L30", "LSTM2-L30", "GRU2-L30", "CNNLSTM-L30", "TRANSF-L30",
            "LSTM2-L30-GARCH", "LSTM2-L30-LR1e-4"]
rel = pd.DataFrame({m: ens[m].groupby("test_year").apply(
    lambda g: np.mean(np.abs(g.close_true - g.close_pred) / g.close_true)) for m in models_y + ["Naive"]})
rel = (rel[models_y].div(rel["Naive"], axis=0) - 1) * 100
rel.T.to_csv(TAB / "table_relative_mape_by_year.csv", float_format="%.3f")
fig, ax = plt.subplots(figsize=(6.8, 3.6))
lim = 4
im = ax.imshow(rel.T.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(len(TEST_YEARS))); ax.set_xticklabels(TEST_YEARS)
ax.set_yticks(range(len(models_y))); ax.set_yticklabels([lab(m) for m in models_y])
ax.grid(False)
for i in range(len(models_y)):
    for j in range(len(TEST_YEARS)):
        v = rel.T.values[i, j]
        ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 2.5 else INK)
cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("MAPE vs naive (%)")
ax.set_title("MAPE relative to the naive forecast per test year (blue = better, red = worse)")
save(fig, "fig08_relative_mape_by_year.png")

# ================================================================= FIG 09: actual vs predicted
E = ens[SELECTED]
fig, axs = plt.subplots(2, 1, figsize=(7.5, 5.0))
for ax, (a, b, title) in zip(axs, [("2020-02-10", "2020-04-30", "COVID-19 crash, Feb–Apr 2020"),
                                   ("2025-03-10", "2025-05-15", "US tariff shock, Mar–May 2025")]):
    w = E.loc[a:b]
    nv = naive.loc[a:b]
    ax.plot(w.index, w.close_true, color=INK, lw=1.6, label="Actual close")
    ax.plot(nv.index, nv.close_pred, color=GREY, lw=1.1, ls="--", label="Naive forecast (= yesterday)")
    ax.plot(w.index, w.close_pred, color=BLUE, lw=1.3, label="LSTM forecast (selected)")
    ax.set_title(title); ax.set_ylabel("Adjusted close (USD)")
axs[0].legend(loc="lower left", fontsize=7.5)
fig.tight_layout()
save(fig, "fig09_actual_vs_predicted.png")

# ================================================================= FIG 10: predicted vs true returns
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
axs[0].plot(E.index, E.ret_true * 100, color=GREY, lw=0.5, label="Actual next-day return")
axs[0].plot(E.index, E.ret_pred * 100, color=BLUE, lw=1.0, label="LSTM predicted return")
axs[0].set_ylabel("Log return (%)"); axs[0].legend(loc="lower left", fontsize=7)
axs[0].set_title("Predicted vs actual returns, 2020–2025")
axs[1].scatter(E.ret_pred * 100, E.ret_true * 100, s=4, color=BLUE, alpha=0.35, lw=0)
axs[1].axhline(0, color=GREY, lw=0.8); axs[1].axvline(0, color=GREY, lw=0.8)
corr = np.corrcoef(E.ret_pred, E.ret_true)[0, 1]
axs[1].set_xlabel("Predicted (%)"); axs[1].set_ylabel("Actual (%)")
axs[1].set_title(f"Scatter (correlation {corr:+.3f})")
fig.tight_layout()
save(fig, "fig10_predicted_vs_actual_returns.png")

# ================================================================= direction analysis
up = E.ret_true > 0
pu = E.ret_pred > 0
conf = pd.DataFrame({"pred_up": [int((pu & up).sum()), int((pu & ~up).sum())],
                     "pred_down": [int((~pu & up).sum()), int((~pu & ~up).sum())]},
                    index=["actual_up", "actual_down"])
conf.to_csv(TAB / "table_direction_confusion_selected.csv")
log(f"\nDirection confusion (selected LSTM):\n{conf}\n"
    f"  accuracy on up days {(pu & up).sum() / up.sum():.3f}, on down days {(~pu & ~up).sum() / (~up).sum():.3f}")

# ================================================================= FIG 11 + TABLE: error vs volatility regime
vol20 = frame["ret_close"].rolling(20).std() * np.sqrt(252)
inp_date = pd.Series(frame.index, index=pd.DatetimeIndex(frame["next_date"])).loc[naive.index].values   # day t
D = pd.DataFrame({"vol": vol20.loc[inp_date].values,
                  "ape_lstm": (np.abs(E.close_true - E.close_pred) / E.close_true).values * 100,
                  "ape_naive": (np.abs(naive.close_true - naive.close_pred) / naive.close_true).values * 100,
                  "ape_lr": (np.abs(ens["LR-L10"].close_true - ens["LR-L10"].close_pred) / ens["LR-L10"].close_true).values * 100,
                  "abs_ret": np.abs(E.ret_true.values) * 100}, index=naive.index)
D["regime"] = pd.qcut(D.vol, 5, labels=["Q1 calm", "Q2", "Q3", "Q4", "Q5 turbulent"])
reg = D.groupby("regime", observed=True).agg(days=("vol", "size"), vol_low=("vol", "min"), vol_high=("vol", "max"),
                                             MAPE_naive=("ape_naive", "mean"), MAPE_LSTM=("ape_lstm", "mean"),
                                             MAPE_LR10=("ape_lr", "mean"))
reg["LSTM_vs_naive_%"] = (reg.MAPE_LSTM / reg.MAPE_naive - 1) * 100
reg.to_csv(TAB / "table_error_by_volatility.csv", float_format="%.4f")
log(f"\nError by volatility quintile:\n{reg.to_string(float_format=lambda x: f'{x:.3f}')}")
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
x = np.arange(len(reg))
w = 0.26
for k, (col, c, nm) in enumerate((("MAPE_naive", GREY, "Naive"), ("MAPE_LSTM", BLUE, "LSTM (selected)"),
                                   ("MAPE_LR10", VIOLET, "Linear reg. L=10"))):
    axs[0].bar(x + (k - 1) * w, reg[col], w * 0.92, color=c, label=nm)
axs[0].set_xticks(x); axs[0].set_xticklabels(reg.index, fontsize=7)
axs[0].set_ylabel("MAPE (%)"); axs[0].legend(fontsize=7)
axs[0].set_title("Error grows with market volatility")
axs[1].bar(x, reg["LSTM_vs_naive_%"], 0.6, color=[BLUE if v < 0 else RED for v in reg["LSTM_vs_naive_%"]])
axs[1].axhline(0, color=INK, lw=0.8)
axs[1].set_xticks(x); axs[1].set_xticklabels(reg.index, fontsize=7)
axs[1].set_ylabel("LSTM MAPE vs naive (%)")
axs[1].set_title("Relative error of LSTM by regime")
fig.tight_layout()
save(fig, "fig11_error_by_volatility.png")

# ================================================================= TABLE: largest failures
top = D.assign(ret_true=E.ret_true.values * 100, ret_pred=E.ret_pred.values * 100,
               close_t=E.close_t.values, close_true=E.close_true.values, close_pred=E.close_pred.values)
top = top.sort_values("ape_lstm", ascending=False).head(12)
top = top[["close_t", "close_true", "close_pred", "ret_true", "ret_pred", "ape_lstm", "ape_naive", "vol"]]
top.index = top.index.date
top.to_csv(TAB / "table_largest_errors.csv", float_format="%.3f")
big = D.abs_ret > 2 * E.ret_true.std() * 100
share = (D.ape_lstm[big] ** 2).sum() / (D.ape_lstm ** 2).sum()
log(f"\n12 largest LSTM errors:\n{top.to_string(float_format=lambda x: f'{x:.2f}')}")
log(f"Days with |return| > 2 SD: {big.sum()} of {len(D)} ({big.mean():.1%}) but {share:.1%} of squared error")

# ================================================================= FIG 12: ablations
groups = [("Lookback & depth", ["LSTM1-L10", "LSTM1-L30", "LSTM1-L60", "LSTM2-L10", "LSTM2-L30", "LSTM2-L60"]),
          ("Architecture (L=30)", ["LSTM2-L30", "GRU2-L30", "CNNLSTM-L30", "TRANSF-L30"]),
          ("Input features", ["LSTM2-L30", "LSTM2-L30-RETONLY", "LSTM2-L30-GARCH"]),
          ("Hyperparameters", ["LSTM2-L30", "LSTM2-L30-H32", "LSTM2-L30-H128", "LSTM2-L30-D0",
                               "LSTM2-L30-D04", "LSTM2-L30-LR1e-4"])]
abl = []
fig, axs = plt.subplots(1, 4, figsize=(9.5, 3.4), sharey=True, gridspec_kw={"width_ratios": [6, 4, 3, 6]})
for ax, (title, ms) in zip(axs, groups):
    for i, m in enumerate(ms):
        r = C.loc[m]
        c = ORANGE if m == SELECTED else BLUE
        ax.bar(i, r.R2_seed_mean * 100, 0.62, color=c)
        ax.errorbar(i, r.R2_seed_mean * 100, yerr=r.R2_seed_std * 100, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        abl.append({"group": title, "model": m, "label": lab(m), "R2_mean": r.R2_seed_mean, "R2_std": r.R2_seed_std,
                    "MAPE_ens": r.MAPE, "DA_ens": r.DA, "DM_p": r.DM_p, "val_R2": r.val_R2})
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([lab(m).replace(" (selected)", "*") for m in ms], rotation=50, ha="right", fontsize=7)
    ax.set_title(title, fontsize=8.5)
axs[0].set_ylabel("Test R² vs naive (%), mean ± SD over 5 seeds")
fig.suptitle("Sensitivity / ablation analysis (* = validation-selected configuration, orange)",
             fontsize=9.5, fontweight="bold")
fig.tight_layout()
save(fig, "fig12_ablation.png")
pd.DataFrame(abl).to_csv(TAB / "table_ablation.csv", index=False, float_format="%.5f")

# ================================================================= FIG 13: train / val / test gap
gap = []
for m in ["LR-L10", "LR-L30", "LR-L60"]:
    s = pd.read_csv(RESULTS_DIR / "metrics_baselines_splits.csv")
    s = s[s.model == m].groupby("split")[["DA", "R2_oos", "MAPE"]].mean()
    gap += [{"model": m, "split": k, **s.loc[k].to_dict()} for k in ("train", "val", "test")]
for m in ["LSTM2-L30", "LSTM2-L30-H128", "TRANSF-L30"]:
    s = splits[m].groupby("split")[["DA", "R2_oos", "MAPE"]].mean()
    gap += [{"model": m, "split": k, **s.loc[k].to_dict()} for k in ("train", "val", "test")]
gap = pd.DataFrame(gap)
gap.to_csv(TAB / "table_train_val_test.csv", index=False, float_format="%.5f")
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
ms = gap.model.unique()
for k, (sp, c) in enumerate((("train", BLUE), ("val", ORANGE), ("test", AQUA))):
    g = gap[gap.split == sp].set_index("model").loc[ms]
    axs[0].bar(np.arange(len(ms)) + (k - 1) * 0.26, g.R2_oos * 100, 0.24, color=c, label=sp)
    axs[1].bar(np.arange(len(ms)) + (k - 1) * 0.26, g.DA * 100, 0.24, color=c, label=sp)
for ax in axs:
    ax.set_xticks(range(len(ms))); ax.set_xticklabels([lab(m).replace(" (selected)", "*") for m in ms], rotation=35, ha="right", fontsize=7)
axs[0].axhline(0, color=INK, lw=0.8); axs[0].set_ylabel("R² vs naive (%)"); axs[0].set_title("Fit quality by split")
axs[1].axhline(53.2, color=GREY, lw=0.9, ls="--"); axs[1].text(-0.4, 53.5, "always-up 53.2%", fontsize=6.5, color=INK2)
axs[1].set_ylim(45, 62); axs[1].set_ylabel("Directional accuracy (%)"); axs[1].set_title("Direction by split")
axs[0].legend(fontsize=7)
fig.tight_layout()
save(fig, "fig13_train_val_test_gap.png")

# ================================================================= FIG 14: generalisation
gen = []
for tk in ("AAPL", "MSFT", "SPY"):
    rd = results_dir(tk)
    b = pd.read_csv(rd / "predictions_baselines.csv", parse_dates=["target_date"])
    nv = b[b.model == "Naive"].set_index("target_date").sort_index()
    en = (nv.close_true - nv.close_pred).values
    P = pd.read_csv(rd / "rnn" / SELECTED / "predictions.csv", parse_dates=["target_date"])
    e = P.groupby("target_date").agg(close_t=("close_t", "first"), close_true=("close_true", "first"),
                                      ret_true=("ret_true", "first"), ret_pred=("ret_pred", "mean")).sort_index()
    e["close_pred"] = e.close_t * np.exp(e.ret_pred)
    for m, g in [("HistMean", b[b.model == "HistMean"].set_index("target_date").sort_index()),
                 ("LR-L10", b[b.model == "LR-L10"].set_index("target_date").sort_index()), (SELECTED, e)]:
        met = all_metrics(g.close_true.values, g.close_pred.values, g.ret_true.values, g.ret_pred.values)
        dm, p = diebold_mariano((g.close_true - g.close_pred).values, en)
        gen.append({"ticker": tk, "model": m, **met, "DM": dm, "DM_p": p,
                    "MAPE_naive": float(np.mean(np.abs(nv.close_true - nv.close_pred) / nv.close_true) * 100),
                    "share_up_days": float((nv.ret_true > 0).mean())})
gen = pd.DataFrame(gen)
gen.to_csv(TAB / "table_generalisation.csv", index=False, float_format="%.5f")
log(f"\nGeneralisation:\n{gen[['ticker', 'model', 'MAPE', 'MAPE_naive', 'DA', 'R2_oos', 'DM_p', 'share_up_days']].to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.0))
tks = ["AAPL", "MSFT", "SPY"]
for k, (m, c) in enumerate((("HistMean", GREY), ("LR-L10", VIOLET), (SELECTED, BLUE))):
    g = gen[gen.model == m].set_index("ticker").loc[tks]
    axs[0].bar(np.arange(3) + (k - 1) * 0.26, g.R2_oos * 100, 0.24, color=c, label=lab(m))
    axs[1].bar(np.arange(3) + (k - 1) * 0.26, g.DA * 100, 0.24, color=c)
up_share = gen.drop_duplicates("ticker").set_index("ticker").loc[tks].share_up_days * 100
axs[1].plot(np.arange(3), up_share, "_", ms=28, mew=2, color=INK, label="share of up days")
for ax in axs:
    ax.set_xticks(range(3)); ax.set_xticklabels(tks)
axs[0].axhline(0, color=INK, lw=0.8); axs[0].set_ylabel("Test R² vs naive (%)")
axs[0].set_title("Other assets: no significant gain either"); axs[0].legend(fontsize=7)
axs[1].set_ylim(45, 60); axs[1].set_ylabel("Directional accuracy (%)"); axs[1].legend(fontsize=7)
axs[1].set_title("Direction vs 'always up' rate")
fig.tight_layout()
save(fig, "fig14_generalisation.png")

# ================================================================= FIG 15 + TABLE: trading backtest
COST = 0.0005          # 5 basis points per position change (one-way)


def backtest(sig, r_log):
    r = np.expm1(r_log)
    trades = np.abs(np.diff(np.concatenate([[0.0], sig])))
    net = sig * r - COST * trades
    eq = np.cumprod(1 + net)
    years = len(r) / 252
    dd = eq / np.maximum.accumulate(eq) - 1
    return eq, {"CAGR_%": (eq[-1] ** (1 / years) - 1) * 100, "vol_%": net.std() * np.sqrt(252) * 100,
                "Sharpe": net.mean() / net.std() * np.sqrt(252), "max_drawdown_%": dd.min() * 100,
                "exposure_%": sig.mean() * 100, "trades": int(trades.sum()), "final_value": eq[-1]}


r_log = naive.ret_true.values
strategies = {"Buy & hold": np.ones(len(r_log))}
for m in [SELECTED, "LR-L10", "TRANSF-L30", "LSTM2-L30-GARCH"]:
    strategies[f"{lab(m)}: long if r̂>0"] = (ens[m].ret_pred.values > 0).astype(float)
bt, curves = [], {}
for name, sig in strategies.items():
    eq, met = backtest(sig, r_log)
    curves[name] = eq
    bt.append({"strategy": name, **met})
bt = pd.DataFrame(bt)
bt.to_csv(TAB / "table_backtest.csv", index=False, float_format="%.3f")
# Is the LSTM's advantage over buy & hold luck? Random-timing test: keep the same number of
# "cash" days but place them at random (10,000 draws) and see how often random timing does as well.
rng = np.random.default_rng(42)
sig_sel = strategies[f"{lab(SELECTED)}: long if r̂>0"]
n_cash = int((sig_sel == 0).sum())
cagr_sel = bt.loc[bt.strategy.str.startswith(lab(SELECTED)), "CAGR_%"].iloc[0]
rand = []
for _ in range(10000):
    sig = np.ones(len(r_log)); sig[rng.choice(len(r_log), n_cash, replace=False)] = 0
    rand.append(backtest(sig, r_log)[1]["CAGR_%"])
rand = np.array(rand)
p_rand = float((rand >= cagr_sel).mean())
cash_days = naive.index[sig_sel == 0]
cash_ret = naive.ret_true.values[sig_sel == 0]
log(f"Random-timing test: {n_cash} cash days; LSTM CAGR {cagr_sel:.2f}% vs random mean {rand.mean():.2f}% "
    f"(95% range {np.percentile(rand, 2.5):.2f}–{np.percentile(rand, 97.5):.2f}%), p = {p_rand:.3f}")
log(f"Mean return on the LSTM's cash days: {cash_ret.mean() * 100:+.3f}% ; "
    f"5 most negative avoided days: {sorted(zip(cash_ret.round(4), cash_days.date))[:5]}")
pd.DataFrame({"random_CAGR_%": rand}).describe().to_csv(TAB / "table_backtest_random_timing.csv")
bt["random_timing_p"] = np.where(bt.strategy.str.startswith(lab(SELECTED)), p_rand, np.nan)
bt.to_csv(TAB / "table_backtest.csv", index=False, float_format="%.3f")
log(f"\nBacktest 2020-2025 (cost {COST * 1e4:.0f} bp per trade, cash earns 0):\n{bt.to_string(index=False, float_format=lambda x: f'{x:.2f}')}")
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for (name, eq), c in zip(curves.items(), [INK, BLUE, VIOLET, AQUA, ORANGE]):
    ax.plot(naive.index, eq, color=c, lw=1.6 if name == "Buy & hold" else 1.1, label=name)
ax.set_yscale("log"); ax.set_ylabel("Value of $1 (log scale)")
ax.set_yticks([0.75, 1, 1.5, 2, 3, 4]); ax.set_yticklabels(["0.75", "1", "1.5", "2", "3", "4"]); ax.minorticks_off()
ax.set_title("Trading the forecasts (long or cash, 5 bp per trade) vs buy & hold, 2020–2025")
ax.legend(fontsize=7, loc="upper left")
save(fig, "fig15_backtest.png")

# ================================================================= FIG 16: seed variability
mods = ["LSTM1-L30", "LSTM2-L30", "GRU2-L30", "CNNLSTM-L30", "TRANSF-L30", "LSTM2-L30-GARCH", "LSTM2-L30-LR1e-4"]
fig, ax = plt.subplots(figsize=(7.0, 3.0))
for i, m in enumerate(mods):
    per = [all_metrics(g.close_true.values, g.close_pred.values, g.ret_true.values, g.ret_pred.values)["MAPE"]
           for _, g in seed_preds[m].groupby("seed")]
    ax.scatter([i] * len(per), per, s=22, color=BLUE, alpha=0.75, lw=0)
    ax.plot([i - 0.25, i + 0.25], [C.loc[m].MAPE] * 2, color=ORANGE, lw=2)
ax.axhline(C.loc["Naive"].MAPE, color=INK, lw=0.9, ls="--")
ax.text(len(mods) - 0.6, C.loc["Naive"].MAPE + 0.0006, "Naive", fontsize=7)
ax.set_xticks(range(len(mods))); ax.set_xticklabels([lab(m).replace(" (selected)", "*") for m in mods], rotation=25, ha="right", fontsize=7)
ax.set_ylabel("Test MAPE (%)")
ax.set_title("Seed variability: dots = 5 individual seeds, orange bar = 5-seed ensemble")
save(fig, "fig16_seed_variability.png")

# ================================================================= TABLE: GARCH params + misc
gp = []
for line in (LOG_DIR / "05_train_LSTM2-L30-GARCH.log").read_text().splitlines() if (LOG_DIR / "05_train_LSTM2-L30-GARCH.log").exists() else []:
    if "GARCH(1,1) fitted" in line:
        t = line.split()
        gp.append({"test_year": int(t[6].rstrip(":")), "omega": float(t[8]), "alpha": float(t[10]),
                   "beta": float(t[12]), "persistence": float(t[14].strip("()"))})
if gp:
    pd.DataFrame(gp).to_csv(TAB / "table_garch_params.csv", index=False)
log(f"\nAll tables saved in {TAB}")
