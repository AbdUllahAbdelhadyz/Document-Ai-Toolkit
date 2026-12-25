@echo off
REM Historical Document AI - interactive or direct batch document processing launcher.
REM Examples:
REM   .\run_pipeline.bat "D:\Datasets\Document_Scans"
REM   .\run_pipeline.bat "D:\Datasets\Document_Scans" "D:\Results\Output"
REM   .\run_pipeline.bat "D:\Datasets\Document_Scans" "D:\Results\Output" --fast --device auto
REM   .\run_pipeline.bat "D:\Datasets\Document_Scans" "D:\Results\Output" --export-only
REM   .\run_pipeline.bat "D:\Datasets\Document_Scans" "D:\Results\Output" --validate-only
REM   .\run_pipeline.bat                      (interactive guided mode on console or double-click)
REM   .\run_pipeline.bat --help
REM Exit codes: 0 complete/help, 1 runtime error, 2 usage/path, 3 environment,
REM             4 partial/failed pages preserved, 5 locked or mismatched workspace.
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

"%COORD_PY%" -u -m src.launcher pipeline %*
set "RC=%errorlevel%"
if "%RC%"=="1" echo ERROR. Check the traceback above. For environment issues run .\setup_environment.bat.
echo Exit status: %RC%
popd
if "%HDA_DOUBLE_CLICK%"=="1" pause
exit /b %RC%

:missing_env
echo ERROR. Project Python environment (.venv or .venv-gpu) is missing or invalid. Run .\setup_environment.bat first.
popd
if "%HDA_DOUBLE_CLICK%"=="1" pause
exit /b 3

:help
echo Historical Document AI - Batch Pipeline Launcher
echo Usage: run_pipeline.bat "DATASET_PATH" ["OUTPUT_PATH"] [--fast] [--mode full^|fast^|sample] [--device auto^|gpu^|cpu]
echo        run_pipeline.bat "DATASET_PATH" "OUTPUT_PATH" --export-only
echo        run_pipeline.bat "DATASET_PATH" "OUTPUT_PATH" --validate-only
echo        run_pipeline.bat                  (interactive guided prompt when run in a terminal or double-clicked)
echo        run_pipeline.bat --help
echo Processes all direct JPG, JPEG, PNG and WEBP files in DATASET_PATH.
echo Default workspace: DATASET_PATH\Document_AI_Output
echo Automatic GPU-first device selection falls back safely to CPU when CUDA readiness is unavailable.
echo Repeat the same command to resume from saved checkpoints.
exit /b 0
