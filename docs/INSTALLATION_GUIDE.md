# Installation & Environment Provisioning Guide

This guide covers Python compatibility, dependency profiles, CPU/GPU mutual exclusivity, hardware-verified GPU readiness, offline model caching, and automated Windows/Linux provisioning for the Document AI toolkit.

---

## 1. Supported Python Versions & Platforms

Binary wheel resolution (`--only-binary :all:`) has been empirically verified across Windows x64 (`win_amd64`) and Linux x86_64 (`manylinux_2_35`) for:

| CPython Version (64-bit) | CPU Profile | GPU Profile (CUDA 12.6) | Gradio Demo Profile | Dev / Lint Profile | Key Pin Difference |
|---|---|---|---|---|---|
| **Python 3.10** | Verified | Verified | Verified | Verified | `numpy==1.26.4`, `scikit-learn==1.7.2`, `networkx==3.4.2`, `scipy==1.15.3` |
| **Python 3.11** | Verified | Verified | Verified | Verified | `numpy==1.26.4`, `scikit-learn==1.8.0`, `networkx==3.6.1`, `scipy==1.16.3` |
| **Python 3.12** *(Primary tested)* | Verified | Verified | Verified | Verified | `numpy==1.26.4`, `scikit-learn==1.8.0`, `networkx==3.6.1`, `scipy==1.17.1` |
| **Python 3.13** | Verified | Verified | Verified | Verified | `numpy==2.2.6`, `scikit-learn==1.8.0`, `networkx==3.6.1`, `scipy==1.17.1` |
| Python 3.14+ | Excluded | Excluded | Excluded | Excluded | `paddlepaddle==3.2.2` publishes binary wheels through `cp313` only |

- **Architecture requirement**: 64-bit x86_64 (`AMD64`) with AVX support for PaddlePaddle `3.2.2` and oneDNN (`MKL-DNN`) acceleration.
- **Windows runtime prerequisite**: [Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) (`VCRUNTIME140.dll` / `MSVCP140.dll`).

---

## 2. Modular Dependency Profiles

All requirements are split into layered, non-duplicative files at the repository root alongside resolved constraint lockfiles in `config/` and PEP 621 metadata in [pyproject.toml](../pyproject.toml):

| Profile | Requirement File | Constraint File (Windows / Linux) | Target Venv | Contents & Purpose |
|---|---|---|---|---|
| **Shared Core** | [requirements.txt](../requirements.txt) | — | *(included by CPU/GPU)* | `paddleocr==3.3.2`, `paddlex[ocr]==3.3.13`, `opencv-contrib-python`, `Pillow`, `pydantic`, `rapidfuzz`, `psutil`, `requests`, `huggingface-hub`, `filelock`, version-gated `numpy` |
| **CPU Runtime** | [requirements-cpu.txt](../requirements-cpu.txt) | [config/windows-cpu.txt](../config/windows-cpu.txt) / [config/linux-cpu.txt](../config/linux-cpu.txt) | `.venv` | Shared core + `paddlepaddle==3.2.2` (CPU + oneDNN v3.6.2) |
| **GPU Runtime** | [requirements-gpu.txt](../requirements-gpu.txt) | [config/windows-cuda.txt](../config/windows-cuda.txt) / [config/linux-cuda.txt](../config/linux-cuda.txt) | `.venv-gpu` | Shared core + `paddlepaddle-gpu==3.2.2` (`cu126` wheel index) |
| **Gradio Demo** | [requirements-demo.txt](../requirements-demo.txt) | Layered over `.venv` or `.venv-gpu` | `.venv` / `.venv-gpu` | `gradio>=6.0,<7.0` and `gradio_client>=2.0,<3.0` for `app.py` / `run_app.bat` |
| **Optional VLM** | [requirements-vlm.txt](../requirements-vlm.txt) | [config/vlm-constraints.txt](../config/vlm-constraints.txt) | `.venv-vlm` | Isolated `torch==2.6.0`, `torchvision==0.21.0`, `transformers==4.51.3`, `accelerate==1.13.0` for `Qwen/Qwen2.5-VL-3B-Instruct` |
| **Development** | [requirements-dev.txt](../requirements-dev.txt) | Layered over `.venv` | `.venv` | `jsonschema`, `nbformat`, `ruff` for schema verification, notebook builds, and linting |

### Strict Environment Isolation Rules
1. **CPU and GPU Paddle distributions are never installed into the same virtual environment.** Installing `paddlepaddle` and `paddlepaddle-gpu` together overwrites shared `paddle/` namespaces and corrupts DLL loading. `src/runtime.py:check_paddle_exclusivity()` detects dual installations and blocks execution with remediation instructions.
2. **Optional PyTorch / Qwen2.5-VL weights run in an isolated worker environment (`.venv-vlm` locally or `/content/hda_vlm` on Colab).** Core OCR and layout dependencies never require `torch` or `transformers`.

---

## 3. Windows Automated Setup (`setup_environment.bat`)

Run from PowerShell, Command Prompt, or by double-clicking `setup_environment.bat`:

```powershell
# Recommended default: provisions/verifies .venv (CPU + Gradio demo) and automatically
# provisions .venv-gpu if a CUDA 12.6-capable GPU (CC >= 7.0, driver >= 550.54.14) is detected
.\setup_environment.bat

# Explicit profile selection
.\setup_environment.bat --profile cpu
.\setup_environment.bat --profile demo
.\setup_environment.bat --profile dev
.\setup_environment.bat --profile gpu
.\setup_environment.bat --profile vlm

# Non-interactive CI / scripted mode (suppresses pause on double-click)
.\setup_environment.bat --profile demo --no-pause
```

What `setup_environment.bat` verifies automatically:
1. Locates a compatible 64-bit Python `3.10–3.13` interpreter (preferring `3.12` when multiple versions are installed, and safely ignoring broken Windows Store `py.exe` aliases).
2. Reuses an existing healthy `.venv` / `.venv-gpu` offline whenever core pins and `pip check` already pass (zero unnecessary downloads).
3. Verifies CPU/GPU Paddle mutual exclusivity.
4. Executes a **real Paddle operator readiness probe** (`Conv2D + ReLU + MatMul`) via `src.runtime.verify_paddle_inference_readiness` rather than checking only `import paddle` or `nvidia-smi`.

---

## 4. GPU Readiness Verification vs. Hardware Detection

Many older workstations report an NVIDIA GPU in `nvidia-smi` that cannot execute CUDA 12.6 / cuDNN 9.5 kernels. `src/runtime.py` enforces three layered checks before selecting GPU execution:

1. **Driver & Compute Capability Gate**: Queries `nvidia-smi` for driver version (`>= 550.54.14`), CUDA Compute Capability (`>= 7.0`, Volta/Turing/Ampere/Ada/Hopper), and free VRAM. Pascal cards (e.g., `Quadro P1000`, `CC 6.1`) are automatically recognized as incompatible with `cu126` and safely routed to `.venv` CPU execution in `--device auto` mode without failing setup.
2. **Kernel Execution Probe**: Runs an actual `Conv2D + ReLU + MatMul` forward pass on `gpu:0` inside the selected Paddle environment to catch missing `cudnn64_9.dll` / `cublas64_12.dll` libraries or PTX mismatches before batch processing begins.
3. **Optional VLM VRAM Gate**: `Qwen/Qwen2.5-VL-3B-Instruct` requires `>= 10 GiB` currently free CUDA VRAM (`src/qwen_worker.py`). In `--device auto` mode, insufficient VRAM skips the optional `vlm` stage cleanly with an explicit warning while preserving baseline OCR.

---

## 5. Manual `pip` Installation (Windows or Linux)

If you prefer manual virtual-environment creation over the Windows launcher:

### CPU + Gradio Demo + Dev Tools (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt -c config\windows-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt -r requirements-dev.txt -c config\windows-cpu.txt
.\.venv\Scripts\python.exe -m src.launcher doctor --device cpu
```

### GPU (`cu126`, Compute Capability `>= 7.0`, Linux bash)
```bash
python3 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install --upgrade pip
.venv-gpu/bin/python -m pip install --extra-index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ -r requirements-gpu.txt -c config/linux-cuda.txt
.venv-gpu/bin/python -m src.launcher doctor --device gpu
```

---

## 6. Model Weight Caching & Offline Reuse

The pipeline uses four pinned `PaddlePaddle/*` inference models (`PP-DocLayout-L`, `PP-OCRv5_mobile_det`, `en_PP-OCRv5_mobile_rec`, `SLANet_plus`), verified by predictor identity and `inference.pdiparams` SHA-256 checksums:

- **Lookup priority**:
  1. `HDA_MODELS` environment variable
  2. `<repo_root>\.local\models` (configured automatically by `run_pipeline.bat`, `run_app.bat`, and `app.py` when present)
  3. `<workspace>\cache\models\<model_name>\<revision>`
- Once downloaded (~150 MB total), all four models run completely offline with `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`.

---

## 7. Troubleshooting

| Issue | Cause | Resolution |
|---|---|---|
| `No compatible 64-bit Python (3.10-3.13) found` | Only Python `3.14+`, `<=3.9`, or 32-bit Python is installed | Install 64-bit Python `3.12` (`winget install Python.Python.3.12` or `uv python install 3.12`) and rerun `setup_environment.bat` |
| `Dual Paddle installation detected` | Both `paddlepaddle` and `paddlepaddle-gpu` were installed into one venv | Keep `.venv` for CPU and `.venv-gpu` for GPU, or recreate the affected venv via `setup_environment.bat` |
| `CC 6.1 < 7.0 required by Paddle CUDA 12.6` | Pascal-generation NVIDIA GPU detected | Leave `--device auto` (default) to use oneDNN-accelerated CPU inference automatically |
| `Missing VCRUNTIME140.dll` on Windows `import cv2` / `paddle` | Missing Microsoft VC++ runtime | Install the latest x64 Visual C++ Redistributable and reopen your terminal |
