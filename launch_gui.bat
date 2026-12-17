@echo off
setlocal
cd /d "%~dp0"
title Scarlet Gambit GUI

set "PY_EXE="
set "PY_ARGS="
if exist ".venv\Scripts\python.exe" set "PY_EXE=.venv\Scripts\python.exe"

if not defined PY_EXE (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined PY_EXE (
            "%%P" -c "import cv2, PIL, numpy" >nul 2>&1
            if not errorlevel 1 set "PY_EXE=%%P"
        )
    )
)

if not defined PY_EXE (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_EXE=python"
)

if not defined PY_EXE (
    where py >nul 2>&1
    if not errorlevel 1 (
        set "PY_EXE=py"
        set "PY_ARGS=-3"
    )
)

if not defined PY_EXE (
    echo [ERROR] Python 3.10+ not found in PATH or .venv.
    echo Please install Python 3.10+ and run: pip install -r requirements.txt
    pause
    exit /b 1
)

"%PY_EXE%" %PY_ARGS% -X utf8 -m scarlet_gambit.gui.app %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" (
    echo.
    echo GUI exited with code %RC%.
    pause
)
exit /b %RC%
