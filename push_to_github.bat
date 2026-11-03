@echo off
REM ==================================================================
REM  Creates a PUBLIC GitHub repo "deep-learning-financial-forecasting"
REM  and uploads this whole project folder to it.
REM  Double-click this file (or run it in a Command Prompt).
REM ==================================================================
setlocal
cd /d %~dp0
set REPO=deep-learning-financial-forecasting
set "PATH=%PATH%;C:\Program Files\Git\cmd;C:\Program Files\GitHub CLI"

where git >nul 2>nul || (
  echo [1/6] Installing Git for Windows...
  winget install -e --id Git.Git --accept-source-agreements --accept-package-agreements
)
where gh >nul 2>nul || (
  echo [1/6] Installing GitHub CLI...
  winget install -e --id GitHub.cli --accept-source-agreements --accept-package-agreements
)
where git >nul 2>nul || (echo Git is not available. Close this window, open a new one and run the file again. & pause & exit /b 1)
where gh  >nul 2>nul || (echo GitHub CLI is not available. Close this window, open a new one and run the file again. & pause & exit /b 1)

echo [2/6] Signing in to GitHub (Chrome will open; enter the code shown here)...
gh auth status >nul 2>nul || gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git

for /f "delims=" %%u in ('gh api user --jq .login') do set GHUSER=%%u
echo Signed in as %GHUSER%

echo [3/6] Writing your username into the notebook and README...
powershell -NoProfile -Command "foreach($f in 'colab_demo.ipynb','README.md'){ $t=[IO.File]::ReadAllText((Resolve-Path $f)); [IO.File]::WriteAllText((Resolve-Path $f), $t.Replace('YOUR_GITHUB_USERNAME','%GHUSER%')) }"

echo [4/6] Preparing the local git repository...
git config user.name  >nul 2>nul || git config --global user.name "%GHUSER%"
git config user.email >nul 2>nul || git config --global user.email "%GHUSER%@users.noreply.github.com"
if not exist .git git init
git add -A
git commit -m "Deep learning model for financial forecasting: code, data, models, results, report" >nul
git branch -M main

echo [5/6] Creating the public repo and uploading (about 110 MB, may take a few minutes)...
gh repo view %GHUSER%/%REPO% >nul 2>nul
if errorlevel 1 (
  gh repo create %REPO% --public --source . --remote origin --push --description "LSTM next-day stock price forecasting with walk-forward evaluation - CSE 414, UAP"
) else (
  git remote remove origin >nul 2>nul
  git remote add origin https://github.com/%GHUSER%/%REPO%.git
  git push -u origin main
)
if errorlevel 1 (echo ***** Upload failed. Copy the messages above and send them to Claude. ***** & pause & exit /b 1)

echo [6/6] Done!
echo Repo:  https://github.com/%GHUSER%/%REPO%
echo Colab: https://colab.research.google.com/github/%GHUSER%/%REPO%/blob/main/colab_demo.ipynb
start https://github.com/%GHUSER%/%REPO%
pause
