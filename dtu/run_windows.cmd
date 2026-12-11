@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="" (
    echo Usage: run_windows.cmd pilot ^| batch ^| all-pairs
    exit /b 2
)

set "PY=%~dp0.venv\Scripts\python.exe"

if not exist "%PY%" (
    py -3.11 -m venv "%~dp0.venv"
    if errorlevel 1 exit /b 1
)

"%PY%" -m pip install --disable-pip-version-check -r "%~dp0requirements.txt"
if errorlevel 1 exit /b 1

"%PY%" "%~dp0run.py" "%~1"
exit /b %errorlevel%
