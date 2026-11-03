@echo off
REM ============================================================
REM  One-time environment setup for the stock forecasting thesis
REM  Run this from "Anaconda Prompt" inside the project folder:
REM     cd %USERPROFILE%\Documents\stock-forecasting-thesis
REM     setup_env.bat
REM ============================================================

call conda create -y -n stockdl python=3.11
if errorlevel 1 goto :fail
call conda activate stockdl
if errorlevel 1 goto :fail

REM PyTorch with CUDA 12.1 (works on GTX 1650 with NVIDIA driver >= 531)
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
if errorlevel 1 goto :fail

python -m pip install -r requirements.txt
if errorlevel 1 goto :fail

python src\00_check_env.py
echo.
echo ===== Setup finished. Next time just run:  conda activate stockdl =====
goto :eof

:fail
echo.
echo ***** Setup failed. Copy the error above and send it to Claude. *****
