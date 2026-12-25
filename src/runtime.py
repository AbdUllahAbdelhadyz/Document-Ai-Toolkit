"""Environment compatibility, Paddle exclusivity, and GPU-first runtime selection."""

import argparse
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import psutil

SUPPORTED_PYTHON_MINORS: tuple[tuple[int, int], ...] = (
    (3, 10),
    (3, 11),
    (3, 12),
    (3, 13),
)
MIN_PADDLE_CUDA_DRIVER: tuple[int, int, int] = (550, 54, 14)
MIN_PADDLE_CUDA_COMPUTE_CAP: tuple[int, int] = (7, 0)
MIN_PADDLE_TOTAL_VRAM_MIB: float = 4096.0
MIN_PADDLE_FREE_VRAM_MIB: float = 2048.0
MIN_VLM_FREE_VRAM_MIB: float = 10 * 1024.0

PROFILE_REQUIREMENT_FILES: dict[str, tuple[str, ...]] = {
    "shared": ("requirements.txt",),
    "cpu": ("requirements-cpu.txt",),
    "gpu": ("requirements-gpu.txt",),
    "demo": ("requirements-cpu.txt", "requirements-demo.txt"),
    "gpu-demo": ("requirements-gpu.txt", "requirements-demo.txt"),
    "dev": ("requirements-cpu.txt", "requirements-demo.txt", "requirements-dev.txt"),
    "gpu-dev": ("requirements-gpu.txt", "requirements-demo.txt", "requirements-dev.txt"),
    "vlm": ("requirements-vlm.txt",),
}

_READINESS_CACHE: dict[str, dict] = {}


def canonicalize_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def is_supported_python(
    version_info: tuple[int, ...] | None = None,
    *,
    impl_name: str | None = None,
    is_64bit: bool | None = None,
) -> tuple[bool, str]:
    ver = tuple(version_info or sys.version_info[:3])
    impl = (impl_name or sys.implementation.name).lower()
    arch_64 = (sys.maxsize > 2**32) if is_64bit is None else bool(is_64bit)
    if impl != "cpython":
        return False, f"Unsupported Python implementation '{impl}' (64-bit CPython 3.10-3.13 required)."
    if not arch_64:
        return False, "32-bit Python detected (64-bit CPython 3.10-3.13 required)."
    if ver[:2] not in SUPPORTED_PYTHON_MINORS:
        supported_str = ", ".join(f"{a}.{b}" for a, b in SUPPORTED_PYTHON_MINORS)
        return (
            False,
            f"Python {ver[0]}.{ver[1]} is not supported by verified binary wheels "
            f"(supported CPython versions: {supported_str}; paddlepaddle==3.2.2 publishes wheels up to 3.13).",
        )
    return True, f"CPython {ver[0]}.{ver[1]} (64-bit)"


def installed_distributions() -> dict[str, str]:
    out: dict[str, str] = {}
    for dist in md.distributions():
        name = dist.metadata.get("Name") or getattr(dist, "name", "")
        if name:
            out[canonicalize_pkg_name(name)] = dist.version
    return out


def check_paddle_exclusivity(
    dists: dict[str, str] | None = None,
    *,
    expected_backend: str | None = None,
) -> str | None:
    """Verify CPU and GPU Paddle distributions are never mixed in the same environment."""
    pkgs = installed_distributions() if dists is None else {canonicalize_pkg_name(k): v for k, v in dists.items()}
    has_cpu = "paddlepaddle" in pkgs
    has_gpu = "paddlepaddle-gpu" in pkgs
    if has_cpu and has_gpu:
        raise RuntimeError(
            "Conflicting Paddle distributions installed in the same environment: "
            "both 'paddlepaddle' and 'paddlepaddle-gpu' are present. "
            "Keep CPU (.venv) and GPU (.venv-gpu) environments strictly separate."
        )
    if expected_backend == "cpu":
        if has_gpu:
            raise RuntimeError(
                "GPU package 'paddlepaddle-gpu' found in CPU environment (.venv). "
                "Refusing to mix CPU and GPU Paddle builds."
            )
        if not has_cpu:
            raise RuntimeError("Missing 'paddlepaddle' in CPU environment.")
        return "cpu"
    if expected_backend == "gpu":
        if has_cpu:
            raise RuntimeError(
                "CPU package 'paddlepaddle' found in GPU environment (.venv-gpu). "
                "Refusing to mix CPU and GPU Paddle builds."
            )
        if not has_gpu:
            raise RuntimeError("Missing 'paddlepaddle-gpu' in GPU environment.")
        return "gpu"
    if has_gpu:
        return "gpu"
    if has_cpu:
        return "cpu"
    return None


def _parse_driver_tuple(raw: str) -> tuple[int, ...]:
    parts = []
    for token in raw.strip().split("."):
        digits = re.match(r"^(\d+)", token.strip())
        if not digits:
            break
        parts.append(int(digits.group(1)))
    return tuple(parts)


def _parse_compute_cap(raw: str) -> tuple[int, int] | None:
    m = re.match(r"^\s*(\d+)\.(\d+)\s*$", raw or "")
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def probe_nvidia_gpu(timeout: int = 10) -> dict:
    """Query NVIDIA hardware, driver, VRAM, and CUDA compute capability."""
    info = {
        "detected": False,
        "name": None,
        "driver_version": None,
        "driver_tuple": None,
        "total_vram_mib": None,
        "free_vram_mib": None,
        "compute_capability": None,
        "compute_capability_tuple": None,
        "paddle_cu126_compatible": False,
        "paddle_cu126_reasons": [],
        "vlm_compatible": False,
        "vlm_reasons": [],
    }
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        info["paddle_cu126_reasons"].append("No NVIDIA GPU / nvidia-smi utility detected")
        info["vlm_reasons"].append("No NVIDIA GPU / nvidia-smi utility detected")
        return info

    if not smi:
        info["paddle_cu126_reasons"].append("nvidia-smi returned no GPU devices")
        info["vlm_reasons"].append("nvidia-smi returned no GPU devices")
        return info

    fields = [x.strip() for x in smi.splitlines()[0].split(",")]
    if len(fields) < 4:
        info["paddle_cu126_reasons"].append(f"Unexpected nvidia-smi output: {smi[:120]}")
        info["vlm_reasons"].append(f"Unexpected nvidia-smi output: {smi[:120]}")
        return info

    try:
        total_mib = float(fields[2])
        free_mib = float(fields[3])
    except ValueError:
        info["paddle_cu126_reasons"].append(f"Could not parse GPU memory from nvidia-smi: {fields[2:4]}")
        info["vlm_reasons"].append(f"Could not parse GPU memory from nvidia-smi: {fields[2:4]}")
        return info

    drv_tuple = _parse_driver_tuple(fields[1])
    cc_raw = fields[4] if len(fields) >= 5 else ""
    cc_tuple = _parse_compute_cap(cc_raw)

    info.update(
        detected=True,
        name=fields[0],
        driver_version=fields[1],
        driver_tuple=list(drv_tuple) if drv_tuple else None,
        total_vram_mib=total_mib,
        free_vram_mib=free_mib,
        compute_capability=cc_raw or None,
        compute_capability_tuple=list(cc_tuple) if cc_tuple else None,
    )

    paddle_reasons: list[str] = []
    vlm_reasons: list[str] = []

    # Compare driver version cleanly across 2-part Windows (582.42) and 3-part Linux (550.54.14) strings.
    min_drv_cmp = MIN_PADDLE_CUDA_DRIVER[: len(drv_tuple)] if drv_tuple else MIN_PADDLE_CUDA_DRIVER
    if not drv_tuple or drv_tuple < min_drv_cmp:
        msg = (
            f"NVIDIA driver '{fields[1]}' is older than {'.'.join(map(str, MIN_PADDLE_CUDA_DRIVER))} "
            "required for CUDA 12.6"
        )
        paddle_reasons.append(msg)
        vlm_reasons.append(msg)

    if cc_tuple is None:
        paddle_reasons.append("CUDA compute capability could not be determined from nvidia-smi")
        vlm_reasons.append("CUDA compute capability could not be determined from nvidia-smi")
    elif cc_tuple < MIN_PADDLE_CUDA_COMPUTE_CAP:
        cc_msg = (
            f"GPU '{fields[0]}' has CUDA compute capability {cc_raw} (< "
            f"{MIN_PADDLE_CUDA_COMPUTE_CAP[0]}.{MIN_PADDLE_CUDA_COMPUTE_CAP[1]} required by "
            "PaddlePaddle 3.2.2 CUDA 12.6 / cuDNN 9.5)"
        )
        paddle_reasons.append(cc_msg)
        vlm_reasons.append(cc_msg)

    if total_mib < MIN_PADDLE_TOTAL_VRAM_MIB:
        paddle_reasons.append(
            f"GPU '{fields[0]}' has {total_mib:.0f} MiB total VRAM (< {MIN_PADDLE_TOTAL_VRAM_MIB:.0f} MiB recommended)"
        )
    if free_mib < MIN_PADDLE_FREE_VRAM_MIB:
        paddle_reasons.append(
            f"GPU '{fields[0]}' has {free_mib:.0f} MiB free VRAM (< {MIN_PADDLE_FREE_VRAM_MIB:.0f} MiB required)"
        )
    if free_mib < MIN_VLM_FREE_VRAM_MIB:
        vlm_reasons.append(
            f"GPU '{fields[0]}' has {free_mib:.0f} MiB free VRAM ({total_mib:.0f} MiB total), "
            f"below {MIN_VLM_FREE_VRAM_MIB:.0f} MiB (10 GiB) required by Qwen2.5-VL-3B-Instruct"
        )

    info["paddle_cu126_reasons"] = paddle_reasons
    info["paddle_cu126_compatible"] = len(paddle_reasons) == 0
    info["vlm_reasons"] = vlm_reasons
    info["vlm_compatible"] = len(vlm_reasons) == 0
    return info


def expand_requirement_lines(project_root: Path, filenames: tuple[str, ...]) -> list[str]:
    """Expand -r includes across requirement files without external dependencies."""
    expanded: list[str] = []
    seen_files: set[Path] = set()

    def _visit(rel_or_path: Path) -> None:
        resolved = rel_or_path.resolve()
        if resolved in seen_files:
            return
        seen_files.add(resolved)
        for raw in resolved.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith(("-r ", "--requirement ")):
                target = line.split(None, 1)[1].strip()
                _visit(resolved.parent / target)
                continue
            if line.startswith(("-", "--")):
                continue
            expanded.append(line)

    for fname in filenames:
        _visit(Path(project_root) / fname)
    return expanded


def _evaluate_requirement_line(line: str, py_ver: str) -> tuple[str, str] | None:
    """Parse 'pkg[extra]==ver ; marker' using packaging if available, else stdlib regex."""
    try:
        from packaging.requirements import Requirement

        req = Requirement(line)
        if req.marker and not req.marker.evaluate({"python_version": py_ver, "sys_platform": sys.platform}):
            return None
        expected = str(req.specifier).lstrip("=") if "==" in str(req.specifier) else ""
        return canonicalize_pkg_name(req.name), expected
    except ImportError:
        body, _, marker = line.partition(";")
        if marker.strip():
            m_lt = re.search(r'python_version\s*<\s*["\'](\d+\.\d+)["\']', marker)
            m_eq = re.search(r'python_version\s*==\s*["\'](\d+\.\d+)["\']', marker)
            if m_lt and tuple(map(int, py_ver.split("."))) >= tuple(map(int, m_lt.group(1).split("."))):
                return None
            if m_eq and py_ver != m_eq.group(1):
                return None
        pkg_part, _, ver_part = body.strip().partition("==")
        pkg_name = pkg_part.split("[", 1)[0].strip()
        return canonicalize_pkg_name(pkg_name), ver_part.strip()


def check_profile_pins(
    project_root: Path,
    profile: str,
    *,
    dists: dict[str, str] | None = None,
    python_version: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify all pins for a profile are installed for the active Python minor version."""
    if profile not in PROFILE_REQUIREMENT_FILES:
        raise ValueError(f"Unknown dependency profile: {profile}")
    ok_py, msg_py = is_supported_python()
    if not ok_py and python_version is None:
        return False, [msg_py]

    backend = "gpu" if profile.startswith("gpu") else ("cpu" if profile in ("cpu", "demo", "dev") else None)
    installed = installed_distributions() if dists is None else {canonicalize_pkg_name(k): v for k, v in dists.items()}
    issues: list[str] = []
    if backend is not None:
        try:
            check_paddle_exclusivity(installed, expected_backend=backend)
        except RuntimeError as exc:
            issues.append(str(exc))

    py_ver = python_version or f"{sys.version_info[0]}.{sys.version_info[1]}"
    for line in expand_requirement_lines(Path(project_root), PROFILE_REQUIREMENT_FILES[profile]):
        parsed = _evaluate_requirement_line(line, py_ver)
        if parsed is None:
            continue
        pkg, expected = parsed
        actual = installed.get(pkg)
        if actual is None:
            issues.append(f"Missing package: {pkg}" + (f"=={expected}" if expected else ""))
        elif expected and actual != expected:
            issues.append(f"Version mismatch for {pkg}: installed {actual}, expected {expected}")
    return len(issues) == 0, issues


def _execute_paddle_kernel_probe(place: str) -> None:
    """Run deterministic Conv2D + ReLU + MatMul execution on target device to verify real inference readiness."""
    import paddle

    paddle.set_device(place)
    x = paddle.ones([1, 3, 16, 16], dtype="float32")
    w = paddle.ones([4, 3, 3, 3], dtype="float32")
    conv_out = paddle.nn.functional.relu(paddle.nn.functional.conv2d(x, w))
    mm_out = paddle.matmul(paddle.ones([8, 8], dtype="float32"), paddle.ones([8, 8], dtype="float32"))
    if place.startswith("gpu"):
        paddle.device.cuda.synchronize()
    conv_sum = float(conv_out.sum())
    mm_sum = float(mm_out.sum())
    if abs(conv_sum - 21168.0) > 1e-2 or abs(mm_sum - 512.0) > 1e-2:
        raise RuntimeError(f"Unexpected tensor verification sum on {place}: conv={conv_sum}, matmul={mm_sum}")


def verify_paddle_inference_readiness(
    requested_device: str = "auto",
    *,
    require_gradio: bool = False,
    use_cache: bool = True,
) -> dict:
    """Verify actual PaddleOCR imports, exclusivity, and real GPU/CPU kernel execution."""
    cache_key = f"{requested_device}:{int(require_gradio)}"
    if use_cache and cache_key in _READINESS_CACHE:
        return dict(_READINESS_CACHE[cache_key])

    ok_py, py_msg = is_supported_python()
    if not ok_py:
        raise RuntimeError(py_msg)

    backend = check_paddle_exclusivity()
    if backend is None:
        raise RuntimeError("Neither 'paddlepaddle' nor 'paddlepaddle-gpu' is installed.")

    if require_gradio and importlib.util.find_spec("gradio") is None:
        raise RuntimeError(
            "Gradio demo dependencies are not installed in this environment. "
            "Run: .\\setup_environment.bat --profile demo"
        )

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")

    import paddle
    import paddleocr
    import paddlex
    from paddleocr import LayoutDetection, PaddleOCR, TableStructureRecognition

    if not all((LayoutDetection, PaddleOCR, TableStructureRecognition, paddleocr, paddlex)):
        raise RuntimeError("Required PaddleOCR / PaddleX predictors failed to import.")

    cuda_compiled = bool(paddle.device.is_compiled_with_cuda())
    cuda_count = int(paddle.device.cuda.device_count()) if cuda_compiled else 0

    if requested_device in ("gpu", "gpu:0"):
        if backend != "gpu" or not cuda_compiled:
            raise RuntimeError(
                "GPU execution requested, but active environment has CPU-only PaddlePaddle installed. "
                "Use .venv-gpu or run: .\\setup_environment.bat --profile gpu"
            )
        if cuda_count <= 0:
            raise RuntimeError("GPU execution requested, but Paddle detected 0 CUDA devices.")
        gpu_hw = probe_nvidia_gpu()
        if gpu_hw["detected"] and gpu_hw["compute_capability_tuple"]:
            if tuple(gpu_hw["compute_capability_tuple"]) < MIN_PADDLE_CUDA_COMPUTE_CAP:
                raise RuntimeError("; ".join(gpu_hw["paddle_cu126_reasons"]))
        _execute_paddle_kernel_probe("gpu:0")
        result = {
            "ready": True,
            "requested_device": requested_device,
            "resolved_device": "gpu:0",
            "backend": backend,
            "fallback": False,
            "reason": "Verified CUDA Conv2D + MatMul kernel execution on gpu:0",
            "paddle_version": paddle.__version__,
            "paddleocr_version": paddleocr.__version__,
            "paddlex_version": paddlex.__version__,
            "cuda_version": paddle.version.cuda(),
        }
        _READINESS_CACHE[cache_key] = dict(result)
        return result

    if requested_device == "auto" and backend == "gpu" and cuda_compiled and cuda_count > 0:
        gpu_hw = probe_nvidia_gpu()
        hw_blocked = bool(
            gpu_hw["detected"]
            and gpu_hw["compute_capability_tuple"]
            and tuple(gpu_hw["compute_capability_tuple"]) < MIN_PADDLE_CUDA_COMPUTE_CAP
        )
        if not hw_blocked:
            try:
                _execute_paddle_kernel_probe("gpu:0")
                result = {
                    "ready": True,
                    "requested_device": "auto",
                    "resolved_device": "gpu:0",
                    "backend": backend,
                    "fallback": False,
                    "reason": "Verified CUDA Conv2D + MatMul kernel execution on gpu:0",
                    "paddle_version": paddle.__version__,
                    "paddleocr_version": paddleocr.__version__,
                    "paddlex_version": paddlex.__version__,
                    "cuda_version": paddle.version.cuda(),
                }
                _READINESS_CACHE[cache_key] = dict(result)
                return result
            except Exception as exc:
                fallback_msg = f"CUDA kernel readiness probe failed ({type(exc).__name__}: {exc}); falling back safely to CPU."
        else:
            fallback_msg = "; ".join(gpu_hw["paddle_cu126_reasons"]) + "; falling back safely to CPU."
    else:
        fallback_msg = (
            "Active Paddle build is CPU-only; using CPU."
            if requested_device == "auto"
            else "Explicit CPU execution requested."
        )

    _execute_paddle_kernel_probe("cpu")
    result = {
        "ready": True,
        "requested_device": requested_device,
        "resolved_device": "cpu",
        "backend": backend,
        "fallback": requested_device == "auto",
        "reason": fallback_msg,
        "paddle_version": paddle.__version__,
        "paddleocr_version": paddleocr.__version__,
        "paddlex_version": paddlex.__version__,
        "cuda_version": paddle.version.cuda(),
    }
    _READINESS_CACHE[cache_key] = dict(result)
    return result


def _venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _probe_interpreter_subprocess(
    python_exe: Path,
    project_root: Path,
    device_mode: str,
    require_gradio: bool = False,
    timeout: int = 45,
) -> tuple[bool, dict | str]:
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    env["DISABLE_MODEL_SOURCE_CHECK"] = "True"
    local_dir = project_root / ".local"
    if local_dir.is_dir():
        env.setdefault("PADDLE_PDX_CACHE_HOME", str((local_dir / "paddlex").resolve()))

    cmd = [
        str(python_exe),
        "-B",
        "-m",
        "src.runtime",
        "verify-env",
        "--device",
        device_mode,
        "--json",
    ]
    if require_gradio:
        cmd.append("--require-gradio")
    try:
        res = subprocess.run(
            cmd,
            cwd=str(project_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if res.returncode != 0:
        err_txt = (res.stderr or res.stdout or "").strip().splitlines()
        return False, err_txt[-1] if err_txt else f"probe exited with code {res.returncode}"
    try:
        lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip().startswith("{")]
        return True, json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        return False, f"Invalid probe JSON output: {exc}"


def select_runtime_environment(
    project_root: Path,
    requested_device: str = "auto",
    *,
    require_gradio: bool = False,
) -> dict:
    """Select GPU-first (.venv-gpu) or safe CPU fallback (.venv) with real readiness verification."""
    root = Path(project_root).resolve()
    if requested_device not in ("auto", "gpu", "cpu"):
        raise ValueError(f"Unsupported device mode: {requested_device}")

    gpu_py = _venv_python(root / ".venv-gpu")
    cpu_py = _venv_python(root / ".venv")
    current_py = Path(sys.executable).resolve()

    gpu_skip_reason = None
    if requested_device in ("auto", "gpu"):
        gpu_hw = probe_nvidia_gpu()
        if gpu_py.is_file():
            if not gpu_hw["detected"]:
                gpu_skip_reason = "No NVIDIA GPU detected via nvidia-smi"
            elif gpu_hw["compute_capability_tuple"] and tuple(gpu_hw["compute_capability_tuple"]) < MIN_PADDLE_CUDA_COMPUTE_CAP:
                gpu_skip_reason = "; ".join(gpu_hw["paddle_cu126_reasons"])
            else:
                if current_py == gpu_py.resolve():
                    try:
                        data = verify_paddle_inference_readiness("gpu", require_gradio=require_gradio)
                        return {
                            "python": str(gpu_py.resolve()),
                            "device": "gpu",
                            "fallback": False,
                            "reason": data["reason"],
                            "gpu_hardware": gpu_hw,
                        }
                    except Exception as exc:
                        gpu_skip_reason = f"GPU readiness check failed in .venv-gpu ({exc})"
                else:
                    ok, payload = _probe_interpreter_subprocess(
                        gpu_py, root, "gpu", require_gradio=require_gradio
                    )
                    if ok and isinstance(payload, dict):
                        return {
                            "python": str(gpu_py.resolve()),
                            "device": "gpu",
                            "fallback": False,
                            "reason": payload.get("reason", "Verified GPU readiness in .venv-gpu"),
                            "gpu_hardware": gpu_hw,
                        }
                    gpu_skip_reason = f"GPU readiness check failed in .venv-gpu ({payload})"
        else:
            # Also allow running directly inside an externally activated GPU virtualenv (e.g. Colab /content/hda_cuda).
            try:
                if current_py != (cpu_py.resolve() if cpu_py.exists() else None):
                    data = verify_paddle_inference_readiness("gpu", require_gradio=require_gradio)
                    return {
                        "python": str(current_py),
                        "device": "gpu",
                        "fallback": False,
                        "reason": data["reason"],
                        "gpu_hardware": gpu_hw,
                    }
            except Exception:
                pass
            if not gpu_hw["detected"]:
                gpu_skip_reason = "No NVIDIA GPU detected; .venv-gpu not provisioned"
            elif not gpu_hw["paddle_cu126_compatible"]:
                gpu_skip_reason = "; ".join(gpu_hw["paddle_cu126_reasons"])
            else:
                gpu_skip_reason = (
                    "Compatible GPU detected, but isolated GPU environment (.venv-gpu) is not installed "
                    "(run .\\setup_environment.bat --profile gpu to enable CUDA inference)"
                )

        if requested_device == "gpu":
            raise RuntimeError(
                f"GPU inference unavailable: {gpu_skip_reason}. "
                "Install a compatible GPU environment with '.\\setup_environment.bat --profile gpu' "
                "or use '--device auto' / '--device cpu'."
            )

    # CPU selection (explicit --device cpu or safe fallback from --device auto)
    target_cpu_py = cpu_py.resolve() if cpu_py.is_file() else current_py
    if not target_cpu_py.is_file():
        raise RuntimeError("Project Python environment (.venv) is missing. Run .\\setup_environment.bat first.")

    if current_py == target_cpu_py:
        data = verify_paddle_inference_readiness("cpu", require_gradio=require_gradio)
    else:
        ok, payload = _probe_interpreter_subprocess(
            target_cpu_py, root, "cpu", require_gradio=require_gradio
        )
        if not ok:
            raise RuntimeError(f"CPU environment verification failed: {payload}")
        data = payload if isinstance(payload, dict) else {}

    reason = (
        f"{gpu_skip_reason} -> safely using verified CPU environment ({target_cpu_py.parent.parent.name})."
        if requested_device == "auto" and gpu_skip_reason
        else data.get("reason", "Verified CPU inference readiness.")
    )
    return {
        "python": str(target_cpu_py),
        "device": "cpu",
        "fallback": requested_device == "auto",
        "reason": reason,
    }


def format_hardware_summary() -> str:
    """Produce a concise hardware and inference readiness summary for setup logs and console."""
    cpu_name = platform.processor() or "x86_64 CPU"
    if os.name == "nt":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass

    vm = psutil.virtual_memory()
    gpu = probe_nvidia_gpu()
    backend = check_paddle_exclusivity()
    lines = [
        f"Python: CPython {sys.version.split()[0]} (64-bit) | Active Paddle backend: {backend or 'none'}",
        f"CPU: {cpu_name} | physical cores: {psutil.cpu_count(logical=False)} | logical cores: {psutil.cpu_count(logical=True)}",
        f"RAM: {vm.total / 2**30:.1f} GiB total, {vm.available / 2**30:.1f} GiB available",
    ]
    if gpu["detected"]:
        cc_str = f", compute capability {gpu['compute_capability']}" if gpu["compute_capability"] else ""
        lines.append(
            f"NVIDIA GPU: {gpu['name']} (driver {gpu['driver_version']}, "
            f"{gpu['total_vram_mib']:.0f} MiB total / {gpu['free_vram_mib']:.0f} MiB free VRAM{cc_str})"
        )
        if gpu["paddle_cu126_compatible"]:
            lines.append("CUDA 12.6 GPU compatibility: compatible hardware detected.")
        else:
            lines.append("CUDA 12.6 GPU compatibility: " + "; ".join(gpu["paddle_cu126_reasons"]))
    else:
        lines.append("NVIDIA GPU: not detected (CPU execution supported).")
    return "\n".join(lines)


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pins = sub.add_parser("check-pins")
    p_pins.add_argument("--profile", required=True, choices=list(PROFILE_REQUIREMENT_FILES))
    p_pins.add_argument("--root", default=".")

    p_ver = sub.add_parser("verify-env")
    p_ver.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
    p_ver.add_argument("--require-gradio", action="store_true")
    p_ver.add_argument("--json", action="store_true")

    p_gpu = sub.add_parser("gpu-report")
    p_gpu.add_argument("--json", action="store_true")
    p_gpu.add_argument("--require-paddle-gpu", action="store_true")
    p_gpu.add_argument("--require-vlm-gpu", action="store_true")

    p_hw = sub.add_parser("hardware-summary")
    p_hw.add_argument("--output")

    args = parser.parse_args()
    if args.cmd == "check-pins":
        ok, issues = check_profile_pins(Path(args.root), args.profile)
        if ok:
            print(f"Profile '{args.profile}' pins already satisfied.")
            return 0
        for item in issues:
            print(item, file=sys.stderr)
        return 1

    if args.cmd == "verify-env":
        try:
            res = verify_paddle_inference_readiness(
                args.device, require_gradio=args.require_gradio, use_cache=False
            )
        except Exception as exc:
            print(f"Environment readiness check failed: {exc}", file=sys.stderr)
            return 5
        if args.json:
            print(json.dumps(res))
        else:
            print(
                f"Verified {res['resolved_device']} inference readiness "
                f"(Paddle {res['paddle_version']}, PaddleOCR {res['paddleocr_version']}, PaddleX {res['paddlex_version']})."
            )
        return 0

    if args.cmd == "gpu-report":
        info = probe_nvidia_gpu()
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(format_hardware_summary())
        if args.require_paddle_gpu and not info["paddle_cu126_compatible"]:
            return 1
        if args.require_vlm_gpu and not info["vlm_compatible"]:
            return 1
        return 0

    if args.cmd == "hardware-summary":
        txt = format_hardware_summary() + "\n"
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(txt, encoding="utf-8")
        print(txt, end="")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
