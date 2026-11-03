@echo off
REM Step 5: all report figures and tables (no training, ~1 minute).
cd /d %~dp0
python src\08_analysis.py || goto :fail
echo ===== Step 5 finished. =====
goto :eof
:fail
echo ***** Failed. Copy the error and send it to Claude. *****
