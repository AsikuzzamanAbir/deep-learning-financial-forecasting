"""Step 1: download AAPL daily data from Yahoo Finance ONCE and freeze it.

Outputs
  data/AAPL_daily_2010_2025.csv              adjusted OHLCV (used by every model)
  data/AAPL_daily_2010_2025_unadjusted.csv   as-traded prices (reference only)
  data/dataset_metadata.json                 source, dates, rows, SHA-256 checksums

Run it only once. If the CSV already exists the script refuses to overwrite it, so the
dataset used in all experiments never changes (re-run with --force to replace it).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).parent))
from config import END_DATE, START_DATE, TICKER, data_file, meta_file, raw_file

COLS = ["Open", "High", "Low", "Close", "Volume"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(ticker: str, auto_adjust: bool) -> pd.DataFrame:
    df = yf.download(ticker, start=START_DATE, end=END_DATE, interval="1d",
                     auto_adjust=auto_adjust, actions=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):        # newer yfinance returns (field, ticker)
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise SystemExit("Download returned no rows. Check your internet connection and retry.")
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    keep = COLS + (["Adj Close"] if "Adj Close" in df.columns else [])
    return df[keep].sort_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing frozen dataset")
    ap.add_argument("--ticker", default=TICKER, help="AAPL (main study) or MSFT / SPY (generalisation test)")
    args = ap.parse_args()
    DATA_FILE, RAW_FILE, META_FILE = data_file(args.ticker), raw_file(args.ticker), meta_file(args.ticker)
    if DATA_FILE.exists() and not args.force:
        print(f"{DATA_FILE.name} already exists (frozen). Use --force to re-download.")
        print(json.dumps(json.loads(META_FILE.read_text()), indent=2))
        return

    adj = fetch(args.ticker, auto_adjust=True)     # OHLC adjusted for splits (7:1 2014, 4:1 2020) and dividends
    raw = fetch(args.ticker, auto_adjust=False)
    adj.to_csv(DATA_FILE, float_format="%.6f")
    raw.to_csv(RAW_FILE, float_format="%.6f")

    meta = {
        "source": "Yahoo Finance via yfinance",
        "yfinance_version": yf.__version__,
        "ticker": args.ticker,
        "requested_start": START_DATE,
        "requested_end_exclusive": END_DATE,
        "first_date": str(adj.index[0].date()),
        "last_date": str(adj.index[-1].date()),
        "rows": int(len(adj)),
        "columns": list(adj.columns),
        "price_adjustment": "auto_adjust=True (split- and dividend-adjusted OHLC)",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256_adjusted_csv": sha256(DATA_FILE),
        "sha256_unadjusted_csv": sha256(RAW_FILE),
    }
    META_FILE.write_text(json.dumps(meta, indent=2))
    print(adj.head(3), "\n...\n", adj.tail(3))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
