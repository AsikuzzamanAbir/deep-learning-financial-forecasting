# Deep Learning Model for Financial Forecasting (AAPL)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AsikuzzamanAbir/deep-learning-financial-forecasting/blob/main/colab_demo.ipynb)

**CSE 414 project, University of Asia Pacific** · S.M. Asikuzzaman Abir (23101022), Md. Saidul Islam (23101044), Safia Hossain (23101053)

Next-day AAPL closing-price forecasting with LSTM. The model predicts the next-day log return from the last 30 days of five OHLCV-based features; the price forecast is today's close × exp(predicted return). Every model is tested with an expanding-window walk-forward protocol (6 folds, test years 2020–2025, 1,508 test days) and compared with the naive forecast using the Diebold–Mariano test.

**Main result:** the validation-selected 2-layer LSTM reaches a test MAPE of 1.396% against 1.384% for the naive forecast (p = 0.21). None of 540 trained networks (LSTM, GRU, CNN-LSTM, Transformer; ablations; MSFT and SPY) is significantly better than naive. Full report: `report/`.

## Run it
- **Google Colab (easiest):** click the badge above, choose a T4 GPU runtime, run all cells. Bangla step-by-step guide: `docs/Colab_Demo_Guide_Bangla.pdf`.
- **Windows + Anaconda:** `setup_env.bat`, then `python src\01_download_data.py`, `python src\02_eda.py`, `python src\03_baselines.py`, `python src\04_reproduce_baselines.py`, `run_step3.bat`, `run_step4.bat`, `run_step5.bat`.

## Folder layout
| Folder | Contents |
| --- | --- |
| `src/` | All code, numbered in run order (`00`–`08`) |
| `data/` | Frozen Yahoo Finance CSVs (AAPL, MSFT, SPY) + SHA-256 checksums |
| `models/` | Every trained model (54 linear regressions + 540 neural-network checkpoints) |
| `results/` | Predictions, metrics and report tables |
| `figures/` | All report figures |
| `logs/` | Console logs, including the reproduction checks |
| `report/` | Final report (Word) |
| `docs/` | Bangla Colab demo guide (PDF) |
