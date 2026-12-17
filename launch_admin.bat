@echo off
setlocal
cd /d "%~dp0"
title Scarlet Gambit Auto Assistant

echo ============================================================
echo  Scarlet Gambit Auto Assistant
echo  Right-click -^> Run as Administrator if game runs elevated.
echo  Emergency Stop: Move mouse to top-left corner or press F12.
echo ============================================================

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

"%PY_EXE%" %PY_ARGS% -X utf8 -m scarlet_gambit.runner.assistant --auto-shop --auto-progress %*
set "RC=%ERRORLEVEL%"
echo.
echo Program exited with code %RC%.
pause
exit /b %RC%
