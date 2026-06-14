@echo off
setlocal
cd /d "%~dp0"

echo ==============================================
echo    GC-MFA  -  GC trace analyzer
echo ==============================================
echo.

rem Allow overriding the port: set GC_MFA_PORT before running.
if "%GC_MFA_PORT%"=="" set "GC_MFA_PORT=8501"

rem ---- locate Python 3 ------------------------------------------------
set "PYCMD="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 set "PYCMD=py -3"
if not defined PYCMD (
    python -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PYCMD=python"
)
if not defined PYCMD (
    echo Python 3 was not found on this computer.
    echo.
    echo Install it from  https://www.python.org/downloads/
    echo IMPORTANT: tick "Add python.exe to PATH" in the installer,
    echo then double-click this file again.
    echo.
    pause
    exit /b 1
)

rem ---- one-time setup of a private environment ------------------------
if not exist ".venv\installed.flag" (
    echo First run: creating a private Python environment.
    echo This downloads the required packages once and takes a few minutes...
    echo.
    %PYCMD% -m venv .venv
    if errorlevel 1 (
        echo Could not create the Python environment.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt --quiet
    if errorlevel 1 (
        echo Package installation failed. Check your internet connection
        echo and run this file again.
        pause
        exit /b 1
    )
    echo done> ".venv\installed.flag"
    echo Setup complete.
    echo.
)

rem ---- launch ----------------------------------------------------------
echo Starting GC-MFA. Your browser will open at http://localhost:%GC_MFA_PORT%
echo Keep this window open while you use the app. Close it to stop.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py --server.port %GC_MFA_PORT% --browser.gatherUsageStats false
pause
