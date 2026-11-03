"""Evaluation metrics (price space and return space) and the Diebold-Mariano test."""
import numpy as np
from scipy import stats


def mae(y, p):  return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mape(y, p): return float(100 * np.mean(np.abs((y - p) / y)))


def directional_accuracy(r_true, r_pred):
    """Share of days where the predicted sign of the return equals the true sign.
    Undefined (NaN) for a forecaster that always predicts exactly 0 (the naive model)."""
    nz = r_pred != 0
    if not nz.any():
        return float("nan")
    return float(np.mean(np.sign(r_true[nz]) == np.sign(r_pred[nz])))


def r2_oos(r_true, r_pred):
    """Out-of-sample R^2 against the zero-return (random-walk) forecast:
    1 - SSE(model) / SSE(naive). > 0 means the model beats the naive forecast."""
    return float(1 - np.sum((r_true - r_pred) ** 2) / np.sum(r_true ** 2))


def all_metrics(close_true, close_pred, r_true, r_pred):
    return {
        "MAE": mae(close_true, close_pred),
        "RMSE": rmse(close_true, close_pred),
        "MAPE": mape(close_true, close_pred),
        "DA": directional_accuracy(r_true, r_pred),
        "R2_oos": r2_oos(r_true, r_pred),
        "N": int(len(r_true)),
    }


def diebold_mariano(e_model, e_bench, h=1, power=2):
    """DM test with the Harvey-Leybourne-Newbold small-sample correction.
    d_t = |e_model|^p - |e_bench|^p.  Negative statistic => model has LOWER loss than benchmark.
    Returns (statistic, two-sided p-value)."""
    d = np.abs(e_model) ** power - np.abs(e_bench) ** power
    n = len(d)
    d_bar = d.mean()
    gamma = [np.mean((d[k:] - d_bar) * (d[:n - k] - d_bar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    dm = d_bar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)
