@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
    set "PY="
    python --version >nul 2>nul && set "PY=python"
    if not defined PY (
        py -3 --version >nul 2>nul && set "PY=py -3"
    )
    if not defined PY (
        echo Python 3.10 or newer was not found.
        echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH",
        echo then double-click this file again.
        pause
        exit /b 1
    )
    echo First run: installing packages. This needs internet and takes a few minutes.
    !PY! -m venv .venv
    if errorlevel 1 (
        echo Could not create the .venv folder.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Package installation failed. Check your internet and run this file again.
        pause
        exit /b 1
    )
)

echo Starting the demo at http://localhost:5001  (close this window to stop it)
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 5001
pause
