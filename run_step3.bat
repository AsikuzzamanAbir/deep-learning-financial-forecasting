@echo off
REM Step 3: LSTM experiments (proposal: lookback 10/30/60 x single/stacked LSTM), 5 seeds each.
REM Run from Anaconda Prompt with the stockdl environment active.
cd /d %~dp0

python src\05_train_rnn.py --name LSTM1-L10 --arch lstm --layers 1 --lookback 10 || goto :fail
python src\05_train_rnn.py --name LSTM1-L30 --arch lstm --layers 1 --lookback 30 || goto :fail
python src\05_train_rnn.py --name LSTM1-L60 --arch lstm --layers 1 --lookback 60 || goto :fail
python src\05_train_rnn.py --name LSTM2-L10 --arch lstm --layers 2 --lookback 10 || goto :fail
python src\05_train_rnn.py --name LSTM2-L30 --arch lstm --layers 2 --lookback 30 || goto :fail
python src\05_train_rnn.py --name LSTM2-L60 --arch lstm --layers 2 --lookback 60 || goto :fail

python src\06_summarize.py || goto :fail
python src\07_reproduce_rnn.py --name LSTM1-L30 || goto :fail
echo.
echo ===== Step 3 finished. Tell Claude "done". =====
goto :eof

:fail
echo ***** A step failed. Copy the error and send it to Claude. *****
