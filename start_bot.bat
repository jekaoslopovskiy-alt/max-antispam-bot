@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

set "AUTOSTART_MODE=0"
if /i "%~1"=="--autostart" set "AUTOSTART_MODE=1"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY_EXE=%~dp0.venv\Scripts\python.exe"

title MAX Moderation Bot

if not exist "%PY_EXE%" (
    echo [SETUP] Virtual environment not found. Creating .venv and installing dependencies...
    where python >nul 2>nul
    if errorlevel 1 (
        where py >nul 2>nul
        if errorlevel 1 (
            echo [ERROR] Python not found in PATH!
            echo Install Python 3.11+ from https://www.python.org/downloads/ ^(enable "Add Python to PATH"^).
            if "%AUTOSTART_MODE%"=="0" pause
            exit /b 1
        )
        py -3 -m venv "%~dp0.venv"
    ) else (
        python -m venv "%~dp0.venv"
    )
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        if "%AUTOSTART_MODE%"=="0" pause
        exit /b 1
    )
    "%PY_EXE%" -m pip install --upgrade pip
    "%PY_EXE%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo [ERROR] Failed to install packages from requirements.txt.
        if "%AUTOSTART_MODE%"=="0" pause
        exit /b 1
    )
    echo [SETUP] Environment ready!
)

if not exist "%~dp0.env" (
    echo [ERROR] File .env not found!
    echo Copy .env.example to .env and set MAX_BOT_TOKEN.
    if "%AUTOSTART_MODE%"=="0" pause
    exit /b 1
)

for /f %%i in ('powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name like '%%python%%'\" | Where-Object { $_.CommandLine -match 'run_bot\.py' } | Measure-Object).Count"') do set "RUNNING_CNT=%%i"
if not "%RUNNING_CNT%"=="0" (
    if "%AUTOSTART_MODE%"=="1" (
        echo [INFO] Bot process run_bot.py is already running ^(%RUNNING_CNT%^). Skipping autostart duplicate.
        exit /b 0
    )
    echo [WARN] Bot process run_bot.py is already running ^(%RUNNING_CNT%^).
    echo Running two instances simultaneously will cause polling conflicts.
    set /p "ANS=Continue anyway? (y/N): "
    if /i not "%ANS%"=="y" exit /b 0
)

:loop
echo [%date% %time%] Starting MAX Moderation Bot...
"%PY_EXE%" -u "%~dp0run_bot.py"
set "EXIT_CODE=%errorlevel%"
if "%EXIT_CODE%"=="0" (
    echo [%date% %time%] Bot stopped cleanly.
    goto :end
)
echo [%date% %time%] Bot exited with code %EXIT_CODE%. Restarting in 5 seconds (Ctrl+C to stop)...
ping 127.0.0.1 -n 6 >nul
goto :loop

:end
if "%AUTOSTART_MODE%"=="0" pause
