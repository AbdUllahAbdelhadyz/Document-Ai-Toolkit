"""Unified launcher driver for run_pipeline.bat and run_app.bat."""

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

from .runtime import (
    check_paddle_exclusivity,
    check_profile_pins,
    is_supported_python,
    select_runtime_environment,
    verify_paddle_inference_readiness,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _stop(code: int, message: str) -> None:
    print(f"ERROR. {message}", file=sys.stderr)
    raise SystemExit(code)


def _caller_cwd() -> Path:
    raw = os.environ.get("HDA_CALLER_CWD")
    if raw:
        try:
            return Path(raw).resolve()
        except OSError:
            pass
    return Path.cwd().resolve()


def _resolve_user_path(raw: str, base: Path) -> Path:
    cleaned = raw.strip().strip('"').strip("'")
    if not cleaned:
        raise ValueError("Empty path")
    p = Path(cleaned)
    return (p if p.is_absolute() else (base / p)).resolve()


def _is_interactive_console() -> bool:
    if os.environ.get("HDA_NONINTERACTIVE") == "1":
        return False
    if os.environ.get("HDA_FORCE_INTERACTIVE") == "1":
        return True
    try:
        return bool(sys.stdin and sys.stdin.isatty())
    except Exception:
        return False


def _reexec_if_needed(target_python: str, resolved_device: str, argv_tail: list[str]) -> None:
    target = Path(target_python).resolve()
    current = Path(sys.executable).resolve()
    if target == current:
        return
    env = os.environ.copy()
    env["HDA_RESOLVED_DEVICE"] = resolved_device
    res = subprocess.run(
        [str(target), "-u", "-m", "src.launcher", *argv_tail],
        cwd=str(PROJECT_ROOT),
        env=env,
        check=False,
    )
    raise SystemExit(res.returncode)


def print_pipeline_help() -> None:
    print(
        "Historical Document AI - Batch Pipeline Launcher\n"
        "Usage:\n"
        '  run_pipeline.bat "DATASET_PATH" ["OUTPUT_PATH"] [options]\n'
        '  run_pipeline.bat "DATASET_PATH" "OUTPUT_PATH" --export-only\n'
        '  run_pipeline.bat "DATASET_PATH" "OUTPUT_PATH" --validate-only\n'
        "  run_pipeline.bat                      (interactive guided mode in console/double-click)\n"
        "  run_pipeline.bat --help\n\n"
        "Options:\n"
        "  --input-dir PATH         Input folder of JPG, JPEG, PNG, or WEBP images\n"
        "  --output-dir PATH        Output workspace (default: DATASET_PATH\\Document_AI_Output)\n"
        "  --mode {full,fast,sample} Processing mode (default: full)\n"
        "  --fast                   Fast single-variant OCR preset (gray, region_limit=0)\n"
        "  --sample-limit N         Number of images in sample mode (default: 2)\n"
        "  --device {auto,gpu,cpu}  GPU-first auto selection with CPU fallback (default: auto)\n"
        "  --resume / --no-resume   Reuse completed checkpoints (default: --resume)\n"
        "  --force                  Reprocess all selected pages ignoring cache\n"
        "  --export-only            Refresh simplified JSONL & handover ZIP without inference\n"
        "  --validate-only          Validate saved outputs\\pages.jsonl against input dataset\n"
        "  --no-package-handover    Skip building DATA_ENGINEERING_HANDOVER.zip\n\n"
        "Exit codes:\n"
        "  0 complete/help | 1 runtime error | 2 usage/path | 3 environment | 4 partial/failed pages | 5 workspace lock/mismatch"
    )


def _interactive_pipeline_prompt(base_cwd: Path) -> dict:
    print("===== Historical Document AI - Interactive Batch Launcher =====")
    default_sample = PROJECT_ROOT / "data_sample"
    sample_hint = f' [Enter for "{default_sample}"]' if default_sample.is_dir() else ""
    try:
        raw_in = input(f"1. Input scans folder{sample_hint}: ").strip()
    except EOFError:
        _stop(2, "No dataset path provided.")
    if not raw_in:
        if default_sample.is_dir():
            source = default_sample.resolve()
        else:
            _stop(2, "A dataset directory path is required.")
    else:
        try:
            source = _resolve_user_path(raw_in, base_cwd)
        except (OSError, ValueError) as exc:
            _stop(2, f"Invalid dataset path: {exc}")

    default_out = (
        (PROJECT_ROOT / "runs" / "interactive_sample")
        if source == default_sample.resolve()
        else (source / "Document_AI_Output")
    )
    try:
        raw_out = input(f'2. Output workspace [Enter for "{default_out}"]: ').strip()
        out = _resolve_user_path(raw_out, base_cwd) if raw_out else default_out.resolve()
        raw_mode = input(
            "3. Mode [1=Full Reconciliation (default), 2=Fast Single-Variant, 3=Sample (2 pages), 4=Export-Only, 5=Validate-Only]: "
        ).strip().lower()
        raw_dev = input("4. Device [auto (default) / gpu / cpu]: ").strip().lower() or "auto"
    except (EOFError, OSError, ValueError) as exc:
        _stop(2, f"Invalid interactive input: {exc}")

    mode_map = {
        "": ("full", False, False, False),
        "1": ("full", False, False, False),
        "full": ("full", False, False, False),
        "2": ("full", True, False, False),
        "fast": ("full", True, False, False),
        "3": ("sample", False, False, False),
        "sample": ("sample", False, False, False),
        "4": ("full", False, True, False),
        "export": ("full", False, True, False),
        "export-only": ("full", False, True, False),
        "5": ("full", False, False, True),
        "validate": ("full", False, False, True),
        "validate-only": ("full", False, False, True),
    }
    if raw_mode not in mode_map:
        _stop(2, f"Unrecognized mode selection: {raw_mode}")
    if raw_dev not in ("auto", "gpu", "cpu"):
        _stop(2, f"Unrecognized device selection '{raw_dev}' (expected auto, gpu, or cpu).")

    mode, fast, export_only, validate_only = mode_map[raw_mode]
    return {
        "source": source,
        "out": out,
        "mode": mode,
        "fast": fast,
        "sample_limit": None,
        "device": raw_dev,
        "resume": True,
        "force": False,
        "export_only": export_only,
        "validate_only": validate_only,
        "no_package_handover": False,
    }


def _parse_pipeline_args(argv: list[str], base_cwd: Path) -> dict:
    if any(a in ("-h", "--help", "/?") for a in argv):
        print_pipeline_help()
        raise SystemExit(0)

    if not argv:
        if _is_interactive_console():
            return _interactive_pipeline_prompt(base_cwd)
        print("ERROR. Supply a dataset path and check the order of the arguments.", file=sys.stderr)
        print_pipeline_help()
        raise SystemExit(2)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("positional", nargs="*")
    parser.add_argument("--input-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--mode", choices=["full", "fast", "sample"], default="full")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--sample-limit", type=int)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--no-package-handover", action="store_true")

    try:
        ns, unknown = parser.parse_known_args(argv)
    except SystemExit as exc:
        print_pipeline_help()
        raise SystemExit(2) from exc

    if unknown or len(ns.positional) > 2:
        print("ERROR. Unrecognized or misplaced arguments.", file=sys.stderr)
        print_pipeline_help()
        raise SystemExit(2)

    if ns.export_only and ns.validate_only:
        _stop(2, "Choose either --export-only or --validate-only, not both.")
    if ns.sample_limit is not None and ns.sample_limit < 1:
        _stop(2, "--sample-limit must be >= 1.")

    pos_in = ns.positional[0] if len(ns.positional) >= 1 else None
    pos_out = ns.positional[1] if len(ns.positional) >= 2 else None
    if pos_in and ns.input_dir:
        _stop(2, "Specify dataset path either positionally or via --input-dir, not both.")
    if pos_out and ns.output_dir:
        _stop(2, "Specify output path either positionally or via --output-dir, not both.")

    raw_in = ns.input_dir or pos_in
    raw_out = ns.output_dir or pos_out
    if not raw_in:
        print("ERROR. Missing dataset directory path.", file=sys.stderr)
        print_pipeline_help()
        raise SystemExit(2)
    if (ns.export_only or ns.validate_only) and not raw_out:
        _stop(2, "--export-only and --validate-only require an explicit output workspace path.")

    try:
        source = _resolve_user_path(raw_in, base_cwd)
        out = _resolve_user_path(raw_out, base_cwd) if raw_out else (source / "Document_AI_Output").resolve()
    except (OSError, ValueError) as exc:
        _stop(2, f"Invalid dataset or output path: {exc}")

    fast = bool(ns.fast or ns.mode == "fast")
    eff_mode = "sample" if ns.mode == "sample" else "full"
    return {
        "source": source,
        "out": out,
        "mode": eff_mode,
        "fast": fast,
        "sample_limit": ns.sample_limit,
        "device": ns.device,
        "resume": ns.resume,
        "force": ns.force,
        "export_only": ns.export_only,
        "validate_only": ns.validate_only,
        "no_package_handover": ns.no_package_handover,
    }


def _acquire_workspace_lock(lock_file: Path):
    """Acquire non-blocking cross-platform workspace lock using filelock (with msvcrt fallback)."""
    try:
        from filelock import FileLock, Timeout

        fl = FileLock(str(lock_file), timeout=0)
        try:
            fl.acquire(timeout=0)
        except Timeout:
            return None
        return fl
    except ImportError:
        if os.name == "nt":
            import msvcrt

            fh = lock_file.open("a+b")
            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                fh.close()
                return None

            class _WinLock:
                def release(self):
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    finally:
                        fh.close()

            return _WinLock()
        raise


def run_pipeline_cmd(argv: list[str]) -> int:
    base_cwd = _caller_cwd()
    opts = _parse_pipeline_args(argv, base_cwd)
    source: Path = opts["source"]
    out: Path = opts["out"]
    export_only: bool = opts["export_only"]
    validate_only: bool = opts["validate_only"]

    if not source.is_dir():
        _stop(2, f"Dataset directory not found: {source}")
    if source == out or source.is_relative_to(out):
        _stop(2, "Use a separate output folder. It cannot contain or equal the dataset.")

    # Environment & Python compatibility check
    ok_py, py_msg = is_supported_python()
    if not ok_py:
        _stop(3, f"{py_msg} Run setup_environment.bat.")

    # For inference runs, select GPU-first or safe CPU fallback across .venv-gpu / .venv.
    resolved_device = os.environ.get("HDA_RESOLVED_DEVICE")
    selection_reason = None
    if not (export_only or validate_only):
        if not resolved_device:
            try:
                sel = select_runtime_environment(PROJECT_ROOT, opts["device"], require_gradio=False)
            except Exception as exc:
                _stop(3, f"{exc}")
            resolved_device = sel["device"]
            selection_reason = sel["reason"]
            _reexec_if_needed(
                sel["python"],
                resolved_device,
                [
                    "pipeline",
                    "--input-dir",
                    str(source),
                    "--output-dir",
                    str(out),
                    "--device",
                    resolved_device,
                    "--mode",
                    "sample" if opts["mode"] == "sample" else ("fast" if opts["fast"] else "full"),
                    *(["--sample-limit", str(opts["sample_limit"])] if opts["sample_limit"] else []),
                    *(["--no-resume"] if not opts["resume"] else []),
                    *(["--force"] if opts["force"] else []),
                    *(["--no-package-handover"] if opts["no_package_handover"] else []),
                ],
            )
        profile_to_check = "gpu" if resolved_device == "gpu" else "cpu"
    else:
        try:
            backend = check_paddle_exclusivity()
        except RuntimeError as exc:
            _stop(3, f"{exc} Run setup_environment.bat.")
        profile_to_check = "gpu" if backend == "gpu" else "cpu"
        resolved_device = backend or "cpu"

    pins_ok, pin_issues = check_profile_pins(PROJECT_ROOT, profile_to_check)
    if not pins_ok:
        _stop(3, f"{'; '.join(pin_issues[:3])}. Run setup_environment.bat.")

    try:
        from .cli import main as cli_main
        from .schema import Config, load, save
    except Exception as exc:
        _stop(3, f"{exc}. Run setup_environment.bat.")

    settings = load(PROJECT_ROOT / "config/default.json")
    settings.update(
        input_dir=str(source),
        output_dir=str(out),
        device=resolved_device,
        mode=opts["mode"],
        resume=bool(opts["resume"]),
        force=bool(opts["force"]),
        enable_vlm=False,
    )
    if opts["sample_limit"] is not None:
        settings["sample_limit"] = opts["sample_limit"]
    if opts["fast"]:
        settings["variants"] = ["gray"]
        settings["region_limit"] = 0
    if opts["no_package_handover"]:
        settings["package_handover"] = False

    config = Config.model_validate(settings)
    count = 0
    if not export_only:
        try:
            count = len(config.discover())
        except OSError as exc:
            _stop(2, f"{exc}. Expected JPG, JPEG, PNG or WEBP files directly in the dataset.")

    run_file = out / "config/run.json"
    if (export_only or validate_only) and not (run_file.is_file() and (out / "outputs/pages.jsonl").is_file()):
        _stop(
            2,
            "Export-only and validate-only require an existing workspace with config/run.json and outputs/pages.jsonl.",
        )

    lock_file = out / ".windows.lock"
    if out.exists() and not out.is_dir():
        _stop(2, f"Output path is not a directory: {out}")
    try:
        out.mkdir(parents=True, exist_ok=True)
        if not run_file.exists() and any(p != lock_file for p in out.iterdir()):
            _stop(5, "Unrecognized nonempty output. Choose an empty folder or this dataset's existing workspace.")
    except OSError as exc:
        _stop(2, f"Cannot create or write output directory {out}: {exc}")

    lock = _acquire_workspace_lock(lock_file)
    if lock is None:
        _stop(5, f"Workspace busy or unavailable: {out}")

    try:
        if run_file.exists():
            try:
                previous = Config.model_validate(load(run_file))
            except (OSError, ValueError) as exc:
                _stop(5, f"Cannot verify workspace ownership: {exc}")
            if not previous.input_dir or Path(previous.input_dir).resolve() != source:
                _stop(5, f"Output belongs to a different dataset. Choose a separate folder: {out}")
            if previous.root.resolve() == out:
                config.input_dir, config.output_dir = previous.input_dir, previous.output_dir

        if export_only:
            print(
                f"Historical Document AI | export-only | no inference needed\nInput: {source}\nOutput: {out}",
                flush=True,
            )
            sys.argv = [
                "src.cli",
                "--config",
                str(run_file),
                "--command",
                "export",
                "--input-dir",
                str(source),
                "--output-dir",
                str(out),
            ]
            cli_main()
            summary = load(out / "outputs/extraction_summary.json")
            return 4 if summary["failed"] or summary["partial"] else 0

        if validate_only:
            print(
                f"Historical Document AI | validate-only\nInput: {source}\nOutput: {out}",
                flush=True,
            )
            sys.argv = [
                "src.cli",
                "--config",
                str(run_file),
                "--command",
                "validate",
                "--input-dir",
                str(source),
                "--output-dir",
                str(out),
            ]
            try:
                cli_main()
            except Exception as exc:
                _stop(1, f"Workspace validation failed: {exc}")
            return 0

        preset_label = "fast (single-variant)" if opts["fast"] else f"{config.mode} ({','.join(config.variants)})"
        resume_label = "enabled" if (config.resume and not config.force) else "disabled (--force)" if config.force else "disabled"
        print(
            f"Historical Document AI | device: {resolved_device.upper()} | mode: {preset_label} | resume: {resume_label}\n"
            f"Input: {source}\nOutput: {out}\nDiscovered images: {count}",
            flush=True,
        )
        if selection_reason:
            print(f"Runtime readiness: {selection_reason}", flush=True)

        try:
            verify_paddle_inference_readiness(resolved_device)
        except Exception as exc:
            _stop(3, f"{exc}. Run setup_environment.bat.")

        save(run_file, config.model_dump())
        cli_argv = [
            "src.cli",
            "--config",
            str(run_file),
            "--mode",
            config.mode,
            "--device",
            resolved_device,
        ]
        if config.force:
            cli_argv.append("--force")
        sys.argv = cli_argv
        cli_main()

        summary = load(out / "reports/processing_report.json")
        if summary["pages"] != count:
            _stop(1, "Input file count changed during processing. Rerun to refresh the export.")
        if summary["failed"] or summary["partial"]:
            _stop(
                4,
                f"Export preserved. Failed: {summary['failed']}, partial: {summary['partial']}. See logs/processing.log.",
            )
        return 0
    finally:
        lock.release()


def print_app_help() -> None:
    print(
        "Historical Document AI - Interactive Gradio Application Launcher\n"
        "Usage:\n"
        "  run_app.bat [--host 127.0.0.1] [--port 7860] [--device auto|gpu|cpu] [--samples-dir PATH] [--no-browser]\n"
        "  run_app.bat --help\n\n"
        "Options:\n"
        "  --host HOST              Bind address (default: 127.0.0.1, local-only)\n"
        "  --port PORT              Local port (default: 7860; auto-selects free port if default is busy)\n"
        "  --device {auto,gpu,cpu}  GPU-first auto selection with CPU fallback (default: auto)\n"
        "  --samples-dir PATH       Precomputed gallery samples folder (default: assets\\samples)\n"
        "  --no-browser             Do not automatically open the local web browser when ready\n"
    )


def _find_available_port(host: str, preferred: int, explicit: bool) -> int:
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    candidates = [preferred] if explicit else list(range(preferred, preferred + 30))
    for port in candidates:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((probe_host, port))
                return port
            except OSError:
                continue
    if explicit:
        _stop(2, f"Port {preferred} on {host} is already in use. Choose another port with --port.")
    _stop(1, f"No available port found in range {preferred}..{preferred + 29}.")
    return preferred


def _open_browser_when_ready(url: str, timeout_sec: float = 40.0) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with opener.open(url, timeout=1.5) as resp:
                if 200 <= resp.status < 400:
                    print(f"Gradio server is ready — opening browser at {url}", flush=True)
                    webbrowser.open(url)
                    return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.25)


def run_app_cmd(argv: list[str]) -> int:
    if any(a in ("-h", "--help", "/?") for a in argv):
        print_app_help()
        return 0

    base_cwd = _caller_cwd()
    explicit_port = any(a == "--port" or a.startswith("--port=") for a in argv)
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=["auto", "gpu", "cpu"], default="auto")
    parser.add_argument("--samples-dir", default=str(PROJECT_ROOT / "assets" / "samples"))
    parser.add_argument("--no-browser", action="store_true")

    try:
        ns, unknown = parser.parse_known_args(argv)
    except SystemExit:
        print_app_help()
        return 2
    if unknown:
        print(f"ERROR. Unrecognized arguments: {' '.join(unknown)}", file=sys.stderr)
        print_app_help()
        return 2
    if not (1 <= ns.port <= 65535):
        _stop(2, "--port must be between 1 and 65535.")

    try:
        samples_path = _resolve_user_path(ns.samples_dir, base_cwd)
    except (OSError, ValueError) as exc:
        _stop(2, f"Invalid --samples-dir path: {exc}")

    resolved_device = os.environ.get("HDA_RESOLVED_DEVICE")
    selection_reason = None
    if not resolved_device:
        try:
            sel = select_runtime_environment(PROJECT_ROOT, ns.device, require_gradio=True)
        except Exception as exc:
            _stop(3, f"{exc}")
        resolved_device = sel["device"]
        selection_reason = sel["reason"]
        _reexec_if_needed(
            sel["python"],
            resolved_device,
            [
                "app",
                "--host",
                ns.host,
                "--port",
                str(ns.port),
                "--device",
                resolved_device,
                "--samples-dir",
                str(samples_path),
                *(["--no-browser"] if ns.no_browser else []),
            ],
        )

    chosen_port = _find_available_port(ns.host, ns.port, explicit=explicit_port)
    if chosen_port != ns.port:
        print(f"Note: Port {ns.port} is busy; automatically selected port {chosen_port}.", flush=True)

    browser_host = "127.0.0.1" if ns.host in ("0.0.0.0", "::") else ns.host
    url = f"http://{browser_host}:{chosen_port}/"
    print(
        f"Historical Document AI | Gradio Demo | device: {resolved_device.upper()} | URL: {url}\n"
        f"Samples directory: {samples_path}",
        flush=True,
    )
    if selection_reason:
        print(f"Runtime readiness: {selection_reason}", flush=True)

    if not ns.no_browser:
        watcher = threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True)
        watcher.start()

    sys.path.insert(0, str(PROJECT_ROOT))
    import app as gradio_app

    sys.argv = [
        "app.py",
        "--host",
        ns.host,
        "--port",
        str(chosen_port),
        "--samples-dir",
        str(samples_path),
        "--device",
        resolved_device,
    ]
    gradio_app.main()
    return 0


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("pipeline", "app"):
        print("Usage: python -m src.launcher {pipeline|app} [options]", file=sys.stderr)
        return 2
    subcmd = sys.argv[1]
    tail = sys.argv[2:]
    if subcmd == "pipeline":
        return run_pipeline_cmd(tail)
    return run_app_cmd(tail)


if __name__ == "__main__":
    raise SystemExit(main())
