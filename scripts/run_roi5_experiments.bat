@echo off
setlocal

cd /d "%~dp0\.."
if not exist "outputs\deep_experiments\logs" mkdir "outputs\deep_experiments\logs"

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set STAMP=%%i
set LOGFILE=outputs\deep_experiments\logs\roi5_%STAMP%.conda.log

echo ROI5 experiment started at %DATE% %TIME% > "%LOGFILE%"
echo Repository: %CD% >> "%LOGFILE%"
echo Activating conda base... >> "%LOGFILE%"

call "D:\Anaconda3\Scripts\activate.bat" base >> "%LOGFILE%" 2>&1
if errorlevel 1 (
  echo Failed to activate conda base. >> "%LOGFILE%"
  exit /b 1
)

python -u scripts\run_deep_experiments.py ^
  --stages normalized deep_rect deep_soft_mask ^
  --backbones tiny resnet18 ^
  --skip-normalized-tiny ^
  --epochs 30 ^
  --resnet18-epochs 40 ^
  --tiny-batch-size 32 ^
  --resnet18-batch-size 16 ^
  --output-root outputs\deep_experiments >> "%LOGFILE%" 2>&1

set EXITCODE=%ERRORLEVEL%
echo ROI5 experiment finished at %DATE% %TIME% with exit code %EXITCODE% >> "%LOGFILE%"
exit /b %EXITCODE%
