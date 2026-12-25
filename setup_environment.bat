@echo off
REM Historical Document AI - create, reuse, and verify isolated Windows environments.
REM Profiles:
REM   .\setup_environment.bat                  Auto profile: verify/setup CPU+Demo (.venv) and auto-setup GPU (.venv-gpu) if CUDA 12.6 GPU (CC >= 7.0) is ready.
REM   .\setup_environment.bat --profile cpu    Core CPU extraction only (.venv).
REM   .\setup_environment.bat --profile demo   Core CPU + Gradio interactive app (.venv).
REM   .\setup_environment.bat --profile dev    Core CPU + Gradio + dev/schema tools (.venv).
REM   .\setup_environment.bat --profile gpu    Isolated CUDA 12.6 GPU + Gradio (.venv-gpu; requires NVIDIA GPU CC >= 7.0).
REM   .\setup_environment.bat --profile vlm    Isolated PyTorch + Qwen2.5-VL worker (.venv-vlm; requires >= 10 GiB free VRAM).
REM   .\setup_environment.bat --help           Print instructions only without modifying anything.
REM Supported Python: 64-bit CPython 3.10, 3.11, 3.12 (preferred), or 3.13.
REM CPU and GPU Paddle distributions are strictly isolated across .venv and .venv-gpu.
REM Exit codes: 0 ready/help, 1 project/log access, 2 usage/Python missing,
REM             3 venv creation/isolation/Paddle conflict, 4 pip install failed,
REM             5 dependency, import, or actual Paddle kernel readiness check failed.
setlocal EnableExtensions DisableDelayedExpansion

set "HDA_DOUBLE_CLICK=0"
if "%~1"=="" if not defined HDA_NO_PAUSE (
    echo %CMDCMDLINE% | findstr /i /c:" /c " >nul 2>&1 && set "HDA_DOUBLE_CLICK=1"
)

set "PROFILE=auto"
:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--help" goto help
if /i "%~1"=="-h" goto help
if /i "%~1"=="/?" goto help
if /i "%~1"=="--no-pause" (
    set "HDA_DOUBLE_CLICK=0"
    shift
    goto parse_args
)
if /i "%~1"=="--profile" (
    if "%~2"=="" goto usage
    set "PROFILE=%~2"
    shift
    shift
    goto parse_args
)
if /i "%~1"=="--auto" (set "PROFILE=auto" & shift & goto parse_args)
if /i "%~1"=="--cpu" (set "PROFILE=cpu" & shift & goto parse_args)
if /i "%~1"=="--gpu" (set "PROFILE=gpu" & shift & goto parse_args)
if /i "%~1"=="--demo" (set "PROFILE=demo" & shift & goto parse_args)
if /i "%~1"=="--dev" (set "PROFILE=dev" & shift & goto parse_args)
if /i "%~1"=="--vlm" (set "PROFILE=vlm" & shift & goto parse_args)
goto usage

:args_done
set "VALID_PROFILE=0"
for %%M in (auto cpu gpu demo dev vlm) do if /i "%PROFILE%"=="%%M" set "VALID_PROFILE=1"
if "%VALID_PROFILE%"=="0" goto usage

echo ===== Historical Document AI - Windows Setup (profile: %PROFILE%) =====
pushd "%~dp0" || exit /b 1

set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "LOG=.local\setup_environment.log"

for %%F in (requirements.txt requirements-cpu.txt requirements-gpu.txt requirements-demo.txt config\windows-cpu.txt config\windows-cuda.txt src\cli.py src\runtime.py config\default.json) do (
    if not exist "%%F" (
        echo ERROR. Missing %%F. Extract the complete repository and run setup again.
        popd
        call :maybe_pause
        exit /b 1
    )
)

if not exist ".local\" mkdir ".local" || goto log_error
>>"%LOG%" echo ==== Setup [%PROFILE%] %DATE% %TIME% ====
if errorlevel 1 goto log_error
echo Setup log: "%CD%\%LOG%"

if /i "%PROFILE%"=="vlm" goto run_vlm_profile
if /i "%PROFILE%"=="gpu" goto run_gpu_only

REM Profiles auto, cpu, demo, and dev provision/verify the CPU baseline (.venv).
set "TARGET_VENV=.venv"
set "PY=.venv\Scripts\python.exe"
set "CPU_SUBPROFILE=%PROFILE%"
if /i "%PROFILE%"=="auto" set "CPU_SUBPROFILE=demo"

echo [1/3] Checking 64-bit CPython (3.10-3.13, preferring 3.12) for %TARGET_VENV%...
call :ensure_venv "%TARGET_VENV%" "cpu" >>"%LOG%" 2>&1
if errorlevel 1 goto result
"%PY%" -I -c "import sys; print('Using', sys.version.split()[0], 'at', sys.executable)"

echo [2/3] Checking or installing '%CPU_SUBPROFILE%' profile packages in %TARGET_VENV%...
call :install_profile "%PY%" "%CPU_SUBPROFILE%" >>"%LOG%" 2>&1
if errorlevel 1 goto result

echo [3/3] Verifying imports, dependency constraints, and Paddle CPU Conv2D/MatMul readiness...
call :validate_paddle "%PY%" "cpu" >>"%LOG%" 2>&1
if errorlevel 1 goto result

if /i not "%PROFILE%"=="auto" goto result

REM In auto mode, probe NVIDIA hardware for CUDA 12.6 suitability (Compute Capability >= 7.0, driver >= 550.54).
"%PY%" -B -m src.runtime gpu-report --require-paddle-gpu >>"%LOG%" 2>&1
if errorlevel 1 (
    echo [Auto GPU check] Compatible CUDA 12.6 GPU not detected; verified CPU environment [.venv] is active.
    goto ok_finish
)
echo [Auto GPU check] Compatible NVIDIA GPU detected -- provisioning isolated .venv-gpu...
set "TARGET_VENV=.venv-gpu"
set "PY_GPU=.venv-gpu\Scripts\python.exe"
call :ensure_venv ".venv-gpu" "gpu" >>"%LOG%" 2>&1
if errorlevel 1 (
    echo WARNING: Could not initialize .venv-gpu in auto mode; keeping verified CPU fallback [.venv].
    set "RC=0"
    goto ok_finish
)
call :install_profile "%PY_GPU%" "gpu-demo" >>"%LOG%" 2>&1
if errorlevel 1 (
    echo WARNING: GPU package installation failed in auto mode; keeping verified CPU fallback [.venv].
    set "RC=0"
    goto ok_finish
)
call :validate_paddle "%PY_GPU%" "gpu" >>"%LOG%" 2>&1
if errorlevel 1 (
    echo WARNING: GPU kernel readiness check failed in auto mode; keeping verified CPU fallback [.venv].
    set "RC=0"
    goto ok_finish
)
echo [Auto GPU check] Verified GPU inference readiness in .venv-gpu!
set "RC=0"
goto ok_finish

:run_gpu_only
set "TARGET_VENV=.venv-gpu"
set "PY=.venv-gpu\Scripts\python.exe"
echo [1/3] Checking 64-bit CPython (3.10-3.13) for isolated GPU environment (.venv-gpu)...
call :ensure_venv ".venv-gpu" "gpu" >>"%LOG%" 2>&1
if errorlevel 1 goto result
"%PY%" -I -c "import sys; print('Using', sys.version.split()[0], 'at', sys.executable)"
echo [2/3] Checking or installing CUDA 12.6 GPU + Demo profile packages in .venv-gpu...
call :install_profile "%PY%" "gpu-demo" >>"%LOG%" 2>&1
if errorlevel 1 goto result
echo [3/3] Verifying imports, dependency constraints, and actual CUDA GPU kernel execution...
call :validate_paddle "%PY%" "gpu" >>"%LOG%" 2>&1
goto result

:run_vlm_profile
set "TARGET_VENV=.venv-vlm"
set "PY=.venv-vlm\Scripts\python.exe"
echo [1/3] Checking 64-bit CPython (3.10-3.13) for isolated VLM worker (.venv-vlm)...
call :ensure_venv ".venv-vlm" "vlm" >>"%LOG%" 2>&1
if errorlevel 1 goto result
"%PY%" -I -c "import sys; print('Using', sys.version.split()[0], 'at', sys.executable)"
echo [2/3] Checking or installing isolated PyTorch + Qwen2.5-VL packages in .venv-vlm...
call :install_vlm "%PY%" >>"%LOG%" 2>&1
if errorlevel 1 goto result
echo [3/3] Verifying isolated VLM worker imports and CUDA (at least 10 GiB) free VRAM readiness...
call :validate_vlm "%PY%" >>"%LOG%" 2>&1
goto result

:result
set "RC=%errorlevel%"
if "%RC%"=="0" goto ok_finish
echo ERROR. Setup failed with code %RC%. See "%CD%\%LOG%".
if "%RC%"=="2" call :python_help
if "%RC%"=="3" echo Check "%TARGET_VENV%", write access, and ensure CPU and GPU Paddle packages are never mixed.
if "%RC%"=="4" echo Check internet access to PyPI, proxy settings, and free disk space, then rerun setup.
if "%RC%"=="5" echo Dependency, import, or hardware readiness check failed. Inspect details below and "%CD%\%LOG%".
if "%RC%"=="4" call :details
if "%RC%"=="5" call :details
popd
call :maybe_pause
exit /b %RC%

:ok_finish
if exist ".local\hardware.txt" type ".local\hardware.txt"
echo SUCCESS. Environment setup (%PROFILE%) is verified and ready.
echo Next steps:
echo   1. Launch interactive web app:   .\run_app.bat
echo   2. Process a folder of images:   .\run_pipeline.bat "D:\Datasets\Document_Scans"
popd
call :maybe_pause
exit /b 0

:usage
echo ERROR. Invalid arguments for setup_environment.bat.
call :help_body
call :maybe_pause
exit /b 2

:help
call :help_body
exit /b 0

:help_body
echo Historical Document AI - Windows Setup
echo Usage: .\setup_environment.bat [--profile auto^|cpu^|demo^|dev^|gpu^|vlm] [--help]
echo   --profile auto  (Default) Ensure CPU + Gradio (.venv) is ready, and auto-provision GPU (.venv-gpu)
echo                   when a CUDA 12.6-compatible NVIDIA GPU (Compute Capability 7.0+) is detected.
echo   --profile cpu   Install shared core + CPU PaddlePaddle into .venv.
echo   --profile demo  Install shared core + CPU PaddlePaddle + Gradio UI into .venv.
echo   --profile dev   Install demo profile + development/schema tools into .venv.
echo   --profile gpu   Install shared core + CUDA 12.6 GPU PaddlePaddle + Gradio into isolated .venv-gpu.
echo   --profile vlm   Install isolated PyTorch + Qwen2.5-VL worker into .venv-vlm (10+ GiB free VRAM).
echo   --help          Print this message without installing or writing anything.
echo Requires 64-bit CPython 3.10, 3.11, 3.12 (preferred), or 3.13. Reuses working environments and models.
exit /b 0

:python_help
echo No compatible 64-bit CPython 3.10-3.13 interpreter was found.
echo Note: Python 3.14+ is not yet supported because paddlepaddle==3.2.2 publishes wheels through CPython 3.13.
echo Other Python versions can remain installed alongside 3.12. Install 64-bit Python 3.12 with one of:
echo   - Python Install Manager:  py install 3.12
echo   - Astral uv:               uv python install 3.12
echo   - Official x64 installer:  https://www.python.org/downloads/windows/
echo Then reopen your terminal in this folder and run .\setup_environment.bat again.
exit /b 0

:details
for %%I in (".venv\Scripts\python.exe" ".venv-gpu\Scripts\python.exe" "python") do (
    %%~I -I -c "from pathlib import Path; p=Path(r'%LOG%'); print('\n'.join(p.read_text(encoding='utf8',errors='replace').split('==== Setup ')[-1].splitlines()[-10:]))" 2>nul && exit /b 0
)
exit /b 0

:log_error
echo ERROR. Cannot write setup log in "%CD%\.local".
popd
call :maybe_pause
exit /b 1

:maybe_pause
if "%HDA_DOUBLE_CLICK%"=="1" pause
exit /b 0

:ensure_venv
set "VENV_DIR=%~1"
set "VENV_KIND=%~2"
set "VENV_PY=%VENV_DIR%\Scripts\python.exe"
set "CHECK=import sys,sysconfig,venv,ensurepip; sys.exit(0 if sys.implementation.name=='cpython' and (3,10)<=sys.version_info[:2]<=(3,13) and sysconfig.get_platform()=='win-amd64' else 1)"
if exist "%VENV_PY%" goto check_existing_venv
if exist "%VENV_DIR%\" (
    echo Incomplete %VENV_DIR% directory without Scripts\python.exe. Existing files were preserved.
    exit /b 3
)
for %%P in (
    "py -3.12"
    "python3.12"
    "%LOCALAPPDATA%\Python\bin\python3.12.exe"
    "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    "py -3.11"
    "python3.11"
    "%LOCALAPPDATA%\Python\bin\python3.11.exe"
    "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    "py -3.13"
    "python3.13"
    "%LOCALAPPDATA%\Python\bin\python3.13.exe"
    "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
    "py -3.10"
    "python3.10"
    "%LOCALAPPDATA%\Python\bin\python3.10.exe"
    "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
    "python"
    "python3"
) do (
    %%~P -I -c "%CHECK%" >nul 2>&1
    if not errorlevel 1 (
        echo Creating %VENV_DIR% using %%~P
        %%~P -I -m venv "%VENV_DIR%"
        if errorlevel 1 exit /b 3
        goto check_existing_venv
    )
)
echo No compatible 64-bit CPython 3.10-3.13 interpreter found.
exit /b 2

:check_existing_venv
"%VENV_PY%" -I -c "%CHECK%"
if errorlevel 1 exit /b 3
"%VENV_PY%" -I -c "import sys,site,pathlib; print(sys.executable, sys.version); assert sys.prefix!=sys.base_prefix and pathlib.Path(sys.prefix).resolve()==pathlib.Path(r'%VENV_DIR%').resolve(); assert all(pathlib.Path(p).is_relative_to(sys.prefix) for p in site.getsitepackages()), 'System site-packages are enabled'"
if errorlevel 1 exit /b 3
if /i "%VENV_KIND%"=="cpu" (
    "%VENV_PY%" -I -c "import importlib.metadata as m, re; names={re.sub(r'[-_.]+','-',d.name).lower() for d in m.distributions()}; assert 'paddlepaddle-gpu' not in names, 'GPU Paddle is installed in CPU .venv. Refusing to mix Paddle builds.'"
    if errorlevel 1 exit /b 3
)
if /i "%VENV_KIND%"=="gpu" (
    "%VENV_PY%" -I -c "import importlib.metadata as m, re; names={re.sub(r'[-_.]+','-',d.name).lower() for d in m.distributions()}; assert 'paddlepaddle' not in names, 'CPU Paddle is installed in GPU .venv-gpu. Refusing to mix Paddle builds.'"
    if errorlevel 1 exit /b 3
)
if /i "%VENV_KIND%"=="vlm" (
    "%VENV_PY%" -I -c "import importlib.metadata as m, re; names={re.sub(r'[-_.]+','-',d.name).lower() for d in m.distributions()}; assert not ({'paddlepaddle','paddlepaddle-gpu'} & names), 'Paddle is installed in VLM .venv-vlm. Keep VLM isolated.'"
    if errorlevel 1 exit /b 3
)
exit /b 0

:install_profile
set "CUR_PY=%~1"
set "CUR_PROF=%~2"
"%CUR_PY%" -B -m src.runtime check-pins --profile "%CUR_PROF%"
if not errorlevel 1 (
    "%CUR_PY%" -I -m pip --isolated check
    if not errorlevel 1 (
        echo Reusing existing verified '%CUR_PROF%' installation without downloading packages.
        exit /b 0
    )
)
"%CUR_PY%" -I -m pip --version >nul 2>&1
if errorlevel 1 (
    "%CUR_PY%" -I -m ensurepip
    if errorlevel 1 exit /b 4
)
if /i "%CUR_PROF%"=="cpu" (
    "%CUR_PY%" -I -m pip --isolated --require-virtualenv --disable-pip-version-check install --no-user --only-binary=:all: --retries 2 --timeout 90 -r requirements-cpu.txt -c config\windows-cpu.txt
    if errorlevel 1 exit /b 4
)
if /i "%CUR_PROF%"=="demo" (
    "%CUR_PY%" -I -m pip --isolated --require-virtualenv --disable-pip-version-check install --no-user --only-binary=:all: --retries 2 --timeout 90 -r requirements-cpu.txt -r requirements-demo.txt -c config\windows-cpu.txt
    if errorlevel 1 exit /b 4
)
if /i "%CUR_PROF%"=="dev" (
    "%CUR_PY%" -I -m pip --isolated --require-virtualenv --disable-pip-version-check install --no-user --only-binary=:all: --retries 2 --timeout 90 -r requirements-cpu.txt -r requirements-demo.txt -r requirements-dev.txt -c config\windows-cpu.txt
    if errorlevel 1 exit /b 4
)
if /i "%CUR_PROF%"=="gpu-demo" (
    "%CUR_PY%" -I -m pip --isolated --require-virtualenv --disable-pip-version-check install --no-user --only-binary=:all: --retries 2 --timeout 120 -r requirements-gpu.txt -r requirements-demo.txt -c config\windows-cuda.txt
    if errorlevel 1 exit /b 4
)
exit /b 0

:install_vlm
set "CUR_PY=%~1"
"%CUR_PY%" -B -m src.runtime check-pins --profile vlm
if not errorlevel 1 (
    "%CUR_PY%" -I -m pip --isolated check
    if not errorlevel 1 (
        echo Reusing existing verified VLM worker installation.
        exit /b 0
    )
)
"%CUR_PY%" -I -m pip --version >nul 2>&1
if errorlevel 1 (
    "%CUR_PY%" -I -m ensurepip
    if errorlevel 1 exit /b 4
)
"%CUR_PY%" -I -m pip --isolated --require-virtualenv --disable-pip-version-check install --no-user --only-binary=:all: --retries 2 --timeout 120 -r requirements-vlm.txt -c config\vlm-constraints.txt
if errorlevel 1 exit /b 4
exit /b 0

:validate_paddle
set "CUR_PY=%~1"
set "CUR_DEV=%~2"
"%CUR_PY%" -I -m pip --isolated check
if errorlevel 1 exit /b 5
"%CUR_PY%" -I -m pip --isolated list --format=freeze
if errorlevel 1 exit /b 5

set "USERPROFILE=%CD%\.local"
set "PADDLE_PDX_CACHE_HOME=%CD%\.local\paddlex"
set "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True"
"%CUR_PY%" -B -c "import cv2, numpy, PIL, pydantic, psutil, rapidfuzz, requests, huggingface_hub, src.cli"
if errorlevel 1 exit /b 5
"%CUR_PY%" -B -m src.runtime verify-env --device "%CUR_DEV%"
if errorlevel 1 exit /b 5
"%CUR_PY%" -B -m src.runtime hardware-summary --output ".local\hardware.txt"
if errorlevel 1 exit /b 5
exit /b 0

:validate_vlm
set "CUR_PY=%~1"
"%CUR_PY%" -I -m pip --isolated check
if errorlevel 1 exit /b 5
"%CUR_PY%" -B -c "import torch, torchvision, transformers, accelerate, PIL, numpy; ok = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 10 * 2**30; print('PyTorch', torch.__version__, 'CUDA available:', torch.cuda.is_available()); raise SystemExit(0 if ok else 5)"
if errorlevel 1 exit /b 5
exit /b 0
