@echo off
setlocal
if "%~1"=="" (
  echo Usage: run_windows.cmd "D:\Datasets\IVL-SYNTHSFM-v2"
  exit /b 2
)
pushd "%~dp0.."
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || exit /b 1
".venv\Scripts\python.exe" run_all.py --dataset-root "%~1"
set "run_status=%ERRORLEVEL%"
popd
exit /b %run_status%
