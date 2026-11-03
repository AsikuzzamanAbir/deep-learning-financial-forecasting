"""Prints library versions and runs a small LSTM on the GPU. Output -> logs/env_report.txt"""
import platform
import sys
import time

import numpy as np
import pandas as pd
import sklearn
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from config import LOG_DIR

lines = []
def log(s=""):
    print(s)
    lines.append(str(s))

log(f"Python        : {sys.version.split()[0]}")
log(f"OS            : {platform.platform()}")
log(f"PyTorch       : {torch.__version__}")
log(f"NumPy         : {np.__version__}")
log(f"pandas        : {pd.__version__}")
log(f"scikit-learn  : {sklearn.__version__}")
for mod in ("statsmodels", "arch", "matplotlib", "yfinance", "scipy"):
    try:
        log(f"{mod:<14}: {__import__(mod).__version__}")
    except Exception as e:  # noqa: BLE001
        log(f"{mod:<14}: NOT INSTALLED ({e})")

log(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    log(f"GPU           : {p.name}, {p.total_memory / 1024**3:.1f} GB, CUDA {torch.version.cuda}")
    dev = torch.device("cuda")
else:
    log("WARNING: running on CPU. Check the NVIDIA driver (run: nvidia-smi).")
    dev = torch.device("cpu")

# Quick benchmark: 2-layer LSTM, batch 64, 60-day window, 6 features
torch.manual_seed(0)
model = torch.nn.LSTM(6, 64, num_layers=2, batch_first=True).to(dev)
head = torch.nn.Linear(64, 1).to(dev)
opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), 1e-3)
x = torch.randn(64, 60, 6, device=dev)
y = torch.randn(64, 1, device=dev)
t0 = time.time()
for _ in range(200):
    opt.zero_grad()
    out, _ = model(x)
    loss = torch.nn.functional.mse_loss(head(out[:, -1]), y)
    loss.backward()
    opt.step()
if dev.type == "cuda":
    torch.cuda.synchronize()
log(f"Benchmark     : 200 LSTM training steps in {time.time() - t0:.2f} s on {dev}")

(LOG_DIR / "env_report.txt").write_text("\n".join(lines), encoding="utf-8")
log(f"Saved -> {LOG_DIR / 'env_report.txt'}")
