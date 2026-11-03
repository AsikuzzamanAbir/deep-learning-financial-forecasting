"""Central configuration: every script imports paths and constants from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
LOG_DIR = ROOT / "logs"
MODEL_DIR = ROOT / "models"
for d in (DATA_DIR, RESULTS_DIR, FIG_DIR, LOG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

TICKER = "AAPL"                     # main study; MSFT and SPY are used only for the generalisation test
START_DATE = "2010-01-01"   # inclusive
END_DATE = "2026-01-01"     # exclusive in yfinance -> last row is 2025-12-31
SEED = 42


def data_file(ticker=TICKER):
    """Split/dividend-adjusted OHLCV (model input)."""
    return DATA_DIR / f"{ticker}_daily_2010_2025.csv"


def raw_file(ticker=TICKER):
    """As-traded prices (reference only)."""
    return DATA_DIR / f"{ticker}_daily_2010_2025_unadjusted.csv"


def meta_file(ticker=TICKER):
    return DATA_DIR / ("dataset_metadata.json" if ticker == TICKER else f"dataset_metadata_{ticker}.json")


def results_dir(ticker=TICKER):
    """AAPL results live directly in results/; other tickers in results/<TICKER>/."""
    d = RESULTS_DIR if ticker == TICKER else RESULTS_DIR / ticker
    d.mkdir(parents=True, exist_ok=True)
    return d


def model_dir(ticker=TICKER):
    d = MODEL_DIR if ticker == TICKER else MODEL_DIR / ticker
    d.mkdir(parents=True, exist_ok=True)
    return d


# Backwards-compatible names used by the step-1 scripts
DATA_FILE = data_file()
RAW_FILE = raw_file()
META_FILE = meta_file()
