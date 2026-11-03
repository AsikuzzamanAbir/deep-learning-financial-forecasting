@echo off
REM Step 4: extensions and ablations around the validation-selected configuration
REM          LSTM2-L30 = 2-layer LSTM, hidden 64, dropout 0.2, lookback 30, lr 1e-3, 5 base features.
REM Every run: same walk-forward folds (test 2020-2025), same early stopping, 5 seeds.
REM Run from Anaconda Prompt with the stockdl environment active.
cd /d %~dp0
set T=python src\05_train_rnn.py --lookback 30

echo ---- 0. smoke tests of the new code (a few seconds each) ----
%T% --name TEST_gru --arch gru --layers 2 --quick || goto :fail
%T% --name TEST_cnn --arch cnnlstm --quick || goto :fail
%T% --name TEST_trf --arch transformer --hidden 32 --layers 2 --quick || goto :fail
%T% --name TEST_garch --layers 2 --features base+garch --quick || goto :fail

echo ---- A. architecture comparison (all lookback 30) ----
%T% --name GRU2-L30 --arch gru --layers 2 || goto :fail
%T% --name CNNLSTM-L30 --arch cnnlstm --layers 1 || goto :fail
%T% --name TRANSF-L30 --arch transformer --hidden 32 --layers 2 || goto :fail

echo ---- B. input features ----
%T% --name LSTM2-L30-GARCH --layers 2 --features base+garch || goto :fail
%T% --name LSTM2-L30-RETONLY --layers 2 --features ret_only || goto :fail

echo ---- C. hyperparameter sensitivity ----
%T% --name LSTM2-L30-H32 --layers 2 --hidden 32 || goto :fail
%T% --name LSTM2-L30-H128 --layers 2 --hidden 128 || goto :fail
%T% --name LSTM2-L30-D0 --layers 2 --dropout 0.0 || goto :fail
%T% --name LSTM2-L30-D04 --layers 2 --dropout 0.4 || goto :fail
%T% --name LSTM2-L30-LR1e-4 --layers 2 --lr 1e-4 || goto :fail

echo ---- D. generalisation to other assets (MSFT stock, SPY S^&P 500 ETF) ----
for %%K in (MSFT SPY) do (
    python src\01_download_data.py --ticker %%K || goto :fail
    python src\03_baselines.py --ticker %%K || goto :fail
    %T% --name LSTM2-L30 --layers 2 --ticker %%K || goto :fail
    python src\06_summarize.py --ticker %%K || goto :fail
)

echo ---- E. summary + reproduction checks ----
python src\06_summarize.py || goto :fail
python src\07_reproduce_rnn.py --name LSTM2-L30 || goto :fail
python src\07_reproduce_rnn.py --name TRANSF-L30 || goto :fail
python src\07_reproduce_rnn.py --name LSTM2-L30-GARCH || goto :fail
echo.
echo ===== Step 4 finished. Tell Claude "done". =====
goto :eof

:fail
echo ***** A step failed. Copy the error and send it to Claude. *****
