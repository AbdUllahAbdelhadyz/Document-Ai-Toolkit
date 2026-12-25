@echo off
REM Historical Document AI - launch interactive local Gradio web application and open browser when ready.
REM Examples:
REM   .\run_app.bat
REM   .\run_app.bat --port 7865 --device auto
REM   .\run_app.bat --samples-dir "D:\My Samples" --no-browser
REM   .\run_app.bat --help
setlocal EnableExtensions DisableDelayedExpansion

set "HDA_DOUBLE_CLICK=0"
if "%~1"=="" if not defined HDA_NO_PAUSE (
    echo %CMDCMDLINE% | findstr /i /c:" /c " >nul 2>&1 && set "HDA_DOUBLE_CLICK=1"
)

if /i "%~1"=="--help" if "%~2"=="" goto help
if /i "%~1"=="-h" if "%~2"=="" goto help
if /i "%~1"=="/?" if "%~2"=="" goto help

set "HDA_CALLER_CWD=%CD%"
pushd "%~dp0" || exit /b 1

set "COORD_PY="
if exist ".venv-gpu\Scripts\python.exe" set "COORD_PY=.venv-gpu\Scripts\python.exe"
if not defined COORD_PY if exist ".venv\Scripts\python.exe" set "COORD_PY=.venv\Scripts\python.exe"
if not defined COORD_PY goto missing_env

"%COORD_PY%" -I -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and sys.prefix!=sys.base_prefix and sys.maxsize>2**32 else 3)" >nul 2>&1
if errorlevel 1 goto missing_env

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "USERPROFILE=%CD%\.local"
set "PADDLE_PDX_CACHE_HOME=%CD%\.local\paddlex"
set "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True"
set "DISABLE_MODEL_SOURCE_CHECK=True"
if not defined HDA_MODELS if exist ".local\models\" set "HDA_MODELS=%CD%\.local\models"

"%COORD_PY%" -u -m src.launcher app %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo ERROR. Gradio launcher exited with code %RC%. If demo packages are missing, run: .\setup_environment.bat --profile demo
)
popd
if "%HDA_DOUBLE_CLICK%"=="1" pause
exit /b %RC%

:missing_env
echo ERROR. Project Python environment (.venv or .venv-gpu) is missing or invalid. Run .\setup_environment.bat first.
popd
if "%HDA_DOUBLE_CLICK%"=="1" pause
exit /b 3

:help
echo Historical Document AI - Interactive Gradio Application Launcher
echo Usage: run_app.bat [--host 127.0.0.1] [--port 7860] [--device auto^|gpu^|cpu] [--samples-dir "PATH"] [--no-browser]
echo        run_app.bat --help
echo Selects verified GPU environment (.venv-gpu) first when ready, falling back safely to CPU (.venv).
echo Automatically opens your local browser once the HTTP server is ready on 127.0.0.1.
exit /b 0
