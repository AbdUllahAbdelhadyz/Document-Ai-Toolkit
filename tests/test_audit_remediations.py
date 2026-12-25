"""Regression tests covering Phases 1–5 audit remediations and runtime improvements."""

import hashlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PIL import Image

from src import imaging as im
from src import objects, optional, refinement, runtime, text
from src.engines import ocr
from src.evaluation import Truth, metrics
from src.handover import diagnostic
from src.pipeline import attempt, check_deadline, deadline, run_pipeline
from src.schema import Block, Config, Layout, Line, Page, load, records, validate

ROOT = Path(__file__).resolve().parent.parent
HAS_GRADIO = importlib.util.find_spec("gradio") is not None and importlib.util.find_spec("app") is not None
if HAS_GRADIO:
    import app


class RuntimeAndLauncherTests(unittest.TestCase):
    """Phase 1: Multi-Python gating, Paddle exclusivity, GPU readiness, and launchers."""

    def test_python_version_matrix_gating(self):
        for minor in (10, 11, 12, 13):
            ok, _ = runtime.is_supported_python((3, minor, 0), is_64bit=True)
            self.assertTrue(ok, f"3.{minor} x64 should be compatible")
        self.assertFalse(runtime.is_supported_python((3, 9, 18), is_64bit=True)[0])
        self.assertFalse(runtime.is_supported_python((3, 14, 0), is_64bit=True)[0])
        self.assertFalse(runtime.is_supported_python((3, 12, 0), is_64bit=False)[0])

    def test_paddle_cpu_gpu_mutual_exclusivity(self):
        self.assertEqual(runtime.check_paddle_exclusivity({"paddlepaddle": "3.2.2"}, expected_backend="cpu"), "cpu")
        self.assertEqual(runtime.check_paddle_exclusivity({"paddlepaddle-gpu": "3.2.2"}, expected_backend="gpu"), "gpu")
        with self.assertRaises(RuntimeError) as ctx:
            runtime.check_paddle_exclusivity({"paddlepaddle": "3.2.2", "paddlepaddle-gpu": "3.2.2"})
        self.assertIn("Conflicting Paddle distributions", str(ctx.exception))

    def test_gpu_compute_capability_and_auto_fallback(self):
        pascal_hw = {
            "detected": True,
            "name": "Quadro P1000",
            "driver_version": "582.42",
            "driver_tuple": (582, 42, 0),
            "compute_capability": (6, 1),
            "vram_total_mib": 4096.0,
            "vram_free_mib": 3200.0,
            "cuda126_compatible": False,
            "cuda126_reasons": ["CUDA Compute Capability 6.1 is below 7.0 required by Paddle CUDA 12.6"],
            "vlm_compatible": False,
            "vlm_reasons": ["Free VRAM 3200 MiB is below 10240 MiB"],
        }
        with patch.object(runtime, "probe_nvidia_gpu", return_value=pascal_hw):
            auto_res = runtime.verify_paddle_inference_readiness("auto", use_cache=False)
            self.assertEqual(auto_res["resolved_device"], "cpu")
            self.assertTrue(auto_res["ready"])
            with self.assertRaises(RuntimeError):
                runtime.verify_paddle_inference_readiness("gpu", use_cache=False)

    def test_dependency_profiles_and_windows_batch_hygiene(self):
        required_files = [
            "pyproject.toml",
            "requirements.txt",
            "requirements-cpu.txt",
            "requirements-gpu.txt",
            "requirements-demo.txt",
            "requirements-vlm.txt",
            "requirements-dev.txt",
            "config/windows-cpu.txt",
            "config/windows-cuda.txt",
            "config/linux-cpu.txt",
            "config/linux-cuda.txt",
            "config/vlm-constraints.txt",
        ]
        for rel in required_files:
            self.assertTrue((ROOT / rel).is_file(), f"Missing profile file: {rel}")

        if os.name == "nt":
            for bat_name in ("setup_environment.bat", "run_pipeline.bat", "run_app.bat"):
                bat_path = ROOT / bat_name
                self.assertTrue(bat_path.is_file(), f"Missing launcher: {bat_name}")
                raw = bat_path.read_bytes()
                raw.decode("ascii")  # Enforce pure ASCII for cmd.exe label offsets
                self.assertIn(b"\r\n", raw, f"{bat_name} must use CRLF line endings")
                self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), f"{bat_name} contains bare LF")
                proc = subprocess.run(
                    ["cmd.exe", "/c", str(bat_path), "--help"],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(proc.returncode, 0, f"{bat_name} --help failed: {proc.stderr}")

    def test_launcher_pipeline_validation_and_space_paths(self):
        env = {**os.environ, "HDA_NONINTERACTIVE": "1"}
        proc_no_args = subprocess.run(
            [sys.executable, "-B", "-m", "src.launcher", "pipeline"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc_no_args.returncode, 2)
        with tempfile.TemporaryDirectory(prefix="hda space dir ") as tmp:
            in_dir = Path(tmp) / "Input Folder With Spaces"
            out_dir = Path(tmp) / "Output Folder With Spaces"
            in_dir.mkdir()
            proc_empty = subprocess.run(
                [sys.executable, "-B", "-m", "src.launcher", "pipeline", str(in_dir), str(out_dir)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc_empty.returncode, 2)


class BugAndReliabilityTests(unittest.TestCase):
    """Phase 2: Slash truncation, portable paths, CLI validation, timeouts, and notebook sync."""

    def test_handover_diagnostic_preserves_slashes_and_redacts_paths(self):
        self.assertEqual(
            diagnostic("t6: cell (0,1) / span ratio 1 / 2 (/100) https://example.org/a/b"),
            "t6: cell (0,1) / span ratio 1 / 2 (/100) https://example.org/a/b",
        )
        redacted_win = diagnostic(r"Failed reading D:\Users\secret\book_scans\page_01.jpg")
        self.assertNotIn("secret", redacted_win)
        self.assertIn("[local path]", redacted_win)

        redacted_posix = diagnostic("Failed reading /content/drive/MyDrive/book_image/scan_01.jpg")
        self.assertNotIn("MyDrive", redacted_posix)
        self.assertIn("[local path]", redacted_posix)

    def test_portable_config_defaults_and_no_hardcoded_user_paths(self):
        cfg = Config()
        self.assertEqual(cfg.output_dir, "runs/output")
        self.assertIsNone(cfg.vlm_python)
        self.assertIsNone(cfg.kraken_bin)
        self.assertIsInstance(cfg.resolve_vlm_python(ROOT), Path)
        self.assertIsInstance(cfg.resolve_kraken_bin(ROOT), Path)

        checked_paths = [
            *ROOT.glob("src/*.py"),
            *ROOT.glob("scripts/*.py"),
            ROOT / "app.py",
            ROOT / "bootstrap.py",
            ROOT / "build_notebook.py",
            ROOT / "config/default.json",
        ]
        local_user = (os.environ.get("USERNAME") or os.environ.get("USER") or "").strip()
        for path in checked_paths:
            if not path.is_file():
                continue
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("C:\\Users\\", content, f"Hardcoded user profile path in {path.name}")
            if len(local_user) >= 4 and local_user.lower() not in {"user", "root", "runner", "admin"}:
                self.assertNotIn(local_user.lower(), content.lower(), f"Hardcoded username in {path.name}")

    def test_cli_argument_validation_rejects_invalid_combinations(self):
        cases = [
            ["--command", "diagnose"],
            ["--config", "nonexistent_config_12345.json"],
            ["--command", "export", "--output-dir", str(ROOT / "runs/nonexistent_ws_999")],
            ["--command", "run", "--filename", "only_valid_for_debug.jpg"],
        ]
        for cli_args in cases:
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "src.cli", *cli_args],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 2, f"Expected exit 2 for {cli_args}, got {proc.returncode}")

    def test_cooperative_stage_deadline_no_triple_retry_burn(self):
        calls = 0

        def slow_stage():
            nonlocal calls
            calls += 1
            for _ in range(10):
                time.sleep(0.015)
                check_deadline()

        cfg = Config(timeout=1, max_retries=2)
        with self.assertRaises(TimeoutError):
            with deadline(0.03):
                slow_stage()
        self.assertEqual(calls, 1)

        # attempt() must not retry TimeoutError across max_retries
        retry_calls = 0

        def always_times_out():
            nonlocal retry_calls
            retry_calls += 1
            raise TimeoutError("stage budget exceeded")

        with self.assertRaises(TimeoutError):
            attempt(always_times_out, cfg, "ocr")
        self.assertEqual(retry_calls, 1)

    def test_notebook_embedded_archive_is_synchronized(self):
        if importlib.util.find_spec("nbformat") is None or not (ROOT / "build_notebook.py").is_file():
            self.skipTest("build_notebook.py or nbformat unavailable in unpacked sub-bundle")
        import build_notebook

        ok, diffs = build_notebook.verify_notebook_sync()
        self.assertTrue(ok, f"Colab notebook embedded archive is out of sync: {diffs}")
        self.assertEqual(diffs, [])


class ComputerVisionCorrectnessTests(unittest.TestCase):
    """Phase 3: Python 3.10 digest fallback, EXIF transpose, facing-page isolation, and skew."""

    def test_checksum_python310_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.bin"
            payload = b"historical document ai digest check" * 500
            f.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(im.checksum(f), expected)
            with patch.object(hashlib, "file_digest", None):
                self.assertEqual(im.checksum(f), expected)

    def test_exif_orientation_normalization_and_crop_alignment(self):
        upright = np.full((600, 420, 3), 245, dtype=np.uint8)
        upright[50:190, 70:230] = [12, 24, 210]  # Blue illustration top-left in upright view
        stored_rot = np.rot90(upright, k=1)  # 420x600 stored raster needing 90 CW (EXIF=6)

        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            out_dir = Path(td) / "out"
            in_dir.mkdir()
            jpg = in_dir / "rotated.jpg"
            pil = Image.fromarray(stored_rot)
            exif = pil.getexif()
            exif[274] = 6
            pil.save(jpg, exif=exif.tobytes(), quality=95)

            self.assertEqual(im.exif_orientation(jpg), 6)
            rgb = im.read(jpg)
            self.assertEqual(rgb.shape, (600, 420, 3))

            eng = MagicMock()
            eng.cost, eng.verified, eng.disabled = {}, {}, {}
            eng.loaded = {"layout": True, "ocr": True}
            eng.predict.side_effect = lambda key, arr, p, tag: (
                {"boxes": [{"label": "figure", "score": 0.95, "cls_id": 1, "coordinate": [70, 50, 230, 190]}]}
                if key == "layout"
                else {"rec_texts": ["Fig. 1"], "rec_scores": [0.98], "rec_polys": [[[80, 200], [160, 200], [160, 225], [80, 225]]]}
            )
            cfg = Config(
                input_dir=str(in_dir),
                output_dir=str(out_dir),
                variants=["gray"],
                region_limit=0,
                table_model=None,
                package_handover=False,
            )
            pages = run_pipeline(cfg, engine=eng)
            self.assertEqual(pages[0].status, "complete")
            self.assertEqual((pages[0].width, pages[0].height), (420, 600))
            self.assertEqual(pages[0].metadata.get("exif_orientation"), 6)
            ext = records(out_dir / "outputs/extracted_pages.jsonl")[0]
            crop_img = im.read(out_dir / "outputs" / ext["figures"][0]["crop"])
            self.assertGreater(float(crop_img[:, :, 2].mean()), 150.0)

    def test_two_page_spread_excludes_facing_figures_tables_and_symbols(self):
        spread = np.full((900, 960, 3), 235, dtype=np.uint8)
        spread[:, 148:158] = 100  # Gutter valley
        cv2.rectangle(spread, (340, 120), (620, 330), (25, 25, 25), 3)
        cv2.circle(spread, (480, 225), 65, (25, 25, 25), 3)
        for hy in range(135, 320, 14):
            cv2.line(spread, (355, hy), (605, hy), (30, 30, 30), 2)

        raw_lines = []
        cid = 0
        for iy, y in enumerate([100, 160, 220, 380, 440, 500, 560, 620, 680, 740]):
            raw_lines.append(
                Line(
                    id=f"gray:{cid}",
                    bbox=(0, y, 72, y + 36),
                    polygon=[(0, y), (72, y), (72, y + 36), (0, y + 36)],
                    text=f"end{iy}",
                    score=0.92,
                    source="gray",
                )
            )
            cid += 1
            if y >= 380:
                raw_lines.append(
                    Line(
                        id=f"gray:{cid}",
                        bbox=(240, y, 820, y + 36),
                        polygon=[(240, y), (820, y), (820, y + 36), (240, y + 36)],
                        text=f"Dominant right target page printed line number {iy}",
                        score=0.96,
                        source="gray",
                    )
                )
                cid += 1
        prov_lines = [l.model_copy(update={"id": f"l{k + 1}"}) for k, l in enumerate(raw_lines)]

        with tempfile.TemporaryDirectory() as td:
            cfg = Config(output_dir=td)
            cfg.initialize()
            p = Page(
                page_id="p_spread12345678901234",
                filename="spread.png",
                width=960,
                height=900,
                status="partial",
                raw_lines=raw_lines,
                lines=prov_lines,
                layout=[
                    Layout(id="r1", bbox=(12, 120, 136, 330), label="figure", score=0.93, cls_id=1, coordinate=(12.0, 120.0, 136.0, 330.0)),
                    Layout(id="r2", bbox=(12, 420, 136, 700), label="table", score=0.91, cls_id=5, coordinate=(12.0, 420.0, 136.0, 700.0)),
                ],
            )
            p.figures = objects.figures(spread, p, cfg)
            self.assertEqual(len(p.figures), 2)
            left_fig = next(f for f in p.figures if f.bbox[2] < 148)
            right_fig = next(f for f in p.figures if f.bbox[0] > 160)
            refinement.refine(spread, p, cfg)

            self.assertEqual(p.target_page.side, "right")
            self.assertEqual([f.id for f in p.figures], [right_fig.id])
            self.assertFalse((cfg.root / left_fig.crop).exists())
            self.assertEqual(len(p.metadata.get("excluded_adjacent_figures", [])), 1)
            table_cands = text.table_candidates(spread, p, [])
            self.assertTrue(all(b[0] >= p.target_page.gutter[0] for b, _ in table_cands))
            self.assertTrue(all(s.bbox[0] >= p.target_page.gutter[0] for s in objects.symbols(spread, p, cfg)))
            validate(p)

    def test_skewed_ruled_table_detection_and_polygon_unwarping(self):
        upright = np.full((800, 800, 3), 245, dtype=np.uint8)
        for ry in range(220, 521, 60):
            upright[ry : ry + 3, 150:650] = 20
        for rx in range(150, 651, 125):
            upright[220:520, rx : rx + 3] = 20
        m_skew = cv2.getRotationMatrix2D((400, 400), -4.2, 1.0)
        skewed = cv2.warpAffine(upright, m_skew, (800, 800), borderValue=(245, 245, 245))

        p = Page(page_id="p_skew1234567890123456", filename="skew.png", width=800, height=800, status="partial", metadata={"angle": 4.2})
        cands = text.table_candidates(skewed, p, [])
        self.assertTrue(any(m == "ruled grid" for _, m in cands))
        tb = next(b for b, m in cands if m == "ruled grid")
        tbl = text.Table(id="t1", bbox=tb, method="ruled grid + spatial", cells=[])
        eng = MagicMock()
        eng.c = Config(table_model="SLANet_plus")
        eng.predict.return_value = {
            "structure": ["<table>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</table>"],
            "structure_score": 0.96,
            "bbox": [[12, 12, 200, 70], [205, 12, 420, 70]],
        }
        text.recognize_table(skewed, tbl, p, eng)
        self.assertEqual(len(tbl.cells), 2)
        self.assertTrue(all(c.bbox is not None for c in tbl.cells))
        p.tables = [tbl]
        validate(p)


class OptionalWorkerTests(unittest.TestCase):
    """Phase 2 & 4: VLM fence stripping, auto-skip, advisory malformed warnings, and daemon reuse."""

    def test_markdown_fence_stripping_in_suggestion_parser(self):
        fenced = '```json\n{"description": "Brass gauge.", "transcription": null, "observation": null, "uncertain": false}\n```'
        parsed = optional.parse_suggestion(fenced)
        self.assertEqual(parsed["description"], "Brass gauge.")
        self.assertFalse(parsed["uncertain"])

    def test_vlm_auto_mode_skips_cleanly_without_gpu(self):
        no_gpu = {
            "detected": False,
            "vlm_compatible": False,
            "vlm_reasons": ["No NVIDIA GPU detected"],
        }
        rgb = np.full((200, 200, 3), 245, dtype=np.uint8)
        p = Page(page_id="p_vlm_auto", filename="a.png", width=200, height=200, status="complete")
        cfg = Config(device="auto", enable_vlm=True, vlm_python="nonexistent_vlm_python.exe")
        with patch.object(optional, "probe_nvidia_gpu", return_value=no_gpu):
            optional.vlm(rgb, p, cfg)
        self.assertEqual(p.errors, [])
        self.assertEqual(p.metadata.get("vlm_status", {}).get("status"), "skipped")
        self.assertTrue(any("VLM skipped in auto mode" in w for w in p.warnings))

    def test_persistent_qwen_worker_client_reuse_crash_and_timeout(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            script = td_path / "mock_daemon.py"
            script.write_text(
                """import json, pathlib, sys, time
print(json.dumps({"status": "ready", "model": "mock-qwen"}), flush=True)
n = 0
for line in sys.stdin:
    req = json.loads(line.strip())
    if req.get("cmd") == "shutdown":
        print(json.dumps({"status": "bye"}), flush=True)
        break
    root = pathlib.Path(req["root"])
    n += 1
    action = (root / "act.txt").read_text() if (root / "act.txt").exists() else "ok"
    if action == "crash":
        (root / "act.txt").write_text("ok")
        sys.exit(7)
    if action == "hang":
        time.sleep(10)
    jobs = json.loads((root / "jobs.json").read_text())
    ans = [json.dumps({"description": f"d{n}", "transcription": None, "observation": None, "uncertain": False}) for _ in jobs]
    (root / "answers.json").write_text(json.dumps({"model": {"name": "mock"}, "answers": ans}))
    print(json.dumps({"status": "ok"}), flush=True)
""",
                encoding="utf-8",
            )
            client = optional.QwenWorkerClient(Path(sys.executable), worker_script=script)
            self.addCleanup(client.close)

            for i in (1, 2):
                jdir = td_path / f"j{i}"
                jdir.mkdir()
                (jdir / "jobs.json").write_text(json.dumps([{"id": "f1"}]), encoding="utf-8")
                client.run_jobs(jdir, 96, 1, timeout_sec=10.0)
            self.assertEqual(client.starts, 1)

            cdir = td_path / "j_crash"
            cdir.mkdir()
            (cdir / "jobs.json").write_text(json.dumps([{"id": "f1"}]), encoding="utf-8")
            (cdir / "act.txt").write_text("crash", encoding="utf-8")
            client.run_jobs(cdir, 96, 1, timeout_sec=10.0)
            self.assertEqual(client.starts, 2)

            hdir = td_path / "j_hang"
            hdir.mkdir()
            (hdir / "jobs.json").write_text(json.dumps([{"id": "f1"}]), encoding="utf-8")
            (hdir / "act.txt").write_text("hang", encoding="utf-8")
            with self.assertRaises(TimeoutError):
                client.run_jobs(hdir, 96, 1, timeout_sec=0.25)
            client.close()
            self.assertIsNone(client._proc)


class ApplicationAndPerformanceTests(unittest.TestCase):
    """Phase 4: CPU threads, optional fast-exit, and Gradio security/temp/schema checks."""

    def test_cpu_thread_resolution_and_optional_fast_exit(self):
        self.assertEqual(Config(cpu_threads=5).resolve_cpu_threads(use_mkldnn=True), 5)
        self.assertEqual(Config().resolve_cpu_threads(use_mkldnn=False), 4)

        rgb = np.full((200, 320, 3), 245, dtype=np.uint8)
        tags = []
        eng = MagicMock()
        eng.predict.side_effect = lambda key, arr, p, tag: (
            tags.append(tag)
            or {
                "rec_texts": ["A", "B", "C"],
                "rec_scores": [0.98, 0.99, 0.97],
                "rec_polys": [
                    [[10, 20], [80, 20], [80, 40], [10, 40]],
                    [[10, 60], [80, 60], [80, 80], [10, 60]],
                    [[10, 100], [80, 100], [80, 120], [10, 100]],
                ],
            }
        )
        p1 = Page(page_id="p1", filename="a.png", width=320, height=200, metadata={"angle": 0.0})
        ocr(rgb, p1, Config(region_limit=0, save_intermediate=False), eng)
        self.assertEqual(tags, ["gray", "normalized", "denoised"])

        tags.clear()
        p2 = Page(page_id="p2", filename="a.png", width=320, height=200, metadata={"angle": 0.0})
        ocr(rgb, p2, Config(region_limit=0, save_intermediate=False, fast_exit_threshold=0.95), eng)
        self.assertEqual(tags, ["gray"])
        self.assertEqual(p2.metadata.get("fast_exit_variant"), "gray")

    @unittest.skipUnless(HAS_GRADIO, "Optional gradio dependency not installed")
    def test_gradio_xss_escaping_temp_eviction_and_api_schema(self):
        row = {
            "page_id": "p_<script>x()</script>",
            "filename": "bad`<img onerror=1>.png",
            "status": "complete",
            "width": 400,
            "height": 500,
            "blank": "nonblank",
            "printed_page_number": "1<2>",
            "review_required": True,
            "review_reason": "<10 psi",
            "lines": [{"id": "l1", "score": 0.95, "review": False}],
            "text_blocks": [{"order": 1, "type": "paragraph", "review": False, "text": "<script>1</script> | a", "normalized": "<b>2</b>"}],
            "figures": [{"id": "f1", "reference": "1", "description_source": "generated", "review": True, "description": "<svg onload=1>", "caption": "<cap>", "crop": None}],
            "tables": [{"id": "t1", "method": "SLANet_plus", "bbox": [0, 0, 50, 50], "score": 0.9, "cells": [{"row": 0, "column": 0, "rowspan": 1, "colspan": 1, "bbox": [0, 0, 20, 20], "text": "<td>x</td>"}]}],
            "catalog_entries": [{"id": "e1", "item_number": "1", "product_name": "<script>", "measurements": [{"text": "<5 in."}], "price_text": "$1.00", "currency": "$", "currency_source": "printed", "figure_reference": "1"}],
            "price_lists": [],
            "symbols": [],
            "unresolved": {},
            "warnings": ["<script>warn</script>"],
            "errors": ["<img src=x onerror=2>"],
        }
        for md_out in (
            app.format_summary_markdown(row),
            app.format_text_blocks_markdown(row),
            app.format_figures_view(row, ROOT)[1],
            app.format_tables_and_entries_markdown(row),
        ):
            self.assertNotIn("<script>", md_out)
            self.assertNotIn("<img", md_out)
            self.assertNotIn("<svg", md_out)
            self.assertIn("&lt;", md_out)

        # Bounded temp-dir eviction
        app._cleanup_temp_dirs()
        d1 = Path(tempfile.mkdtemp(prefix="hda_gradio_unit_"))
        d2 = Path(tempfile.mkdtemp(prefix="hda_gradio_unit_"))
        d3 = Path(tempfile.mkdtemp(prefix="hda_gradio_unit_"))
        app._register_temp_dir(d1, max_active=2)
        app._register_temp_dir(d2, max_active=2)
        app._register_temp_dir(d3, max_active=2)
        self.assertFalse(d1.exists())
        self.assertTrue(d2.exists() and d3.exists())
        app._cleanup_temp_dirs()
        self.assertFalse(d2.exists() or d3.exists())

        # Valid OpenAPI / Dropdown enum schema & session-isolated root logger
        demo = app.build_app()
        handlers_before = list(logging.getLogger().handlers)
        api_json = json.dumps(demo.get_api_info())
        self.assertNotIn('"enum": []', api_json)
        self.assertEqual(list(logging.getLogger().handlers), handlers_before)


class EvaluationAndSyntheticFixtureTests(unittest.TestCase):
    """Phase 5: Evaluation reading-order sort, empty ground-truth handling, and synthetic fixture."""

    def test_unsorted_text_blocks_are_ordered_before_cer_wer(self):
        p = Page(
            page_id="p_ord",
            filename="ord.png",
            width=400,
            height=400,
            status="complete",
            lines=[
                Line(id="l1", bbox=(10, 20, 120, 40), polygon=[], text="First line", score=0.98, source="gray"),
                Line(id="l2", bbox=(10, 60, 120, 80), polygon=[], text="Second line", score=0.98, source="gray"),
            ],
            text_blocks=[
                Block(id="b2", bbox=(10, 60, 120, 80), type="paragraph", text="Second line", normalized="Second line", line_ids=["l2"], order=2),
                Block(id="b1", bbox=(10, 20, 120, 40), type="paragraph", text="First line", normalized="First line", line_ids=["l1"], order=1),
            ],
        )
        gt = Truth(page_id="p_ord", filename="ord.png", sha256="abc", reviewed=True, text="First line\nSecond line")
        m = metrics([(gt, p)])
        self.assertEqual(m["CER"]["value"], 0.0)
        self.assertEqual(m["WER"]["value"], 0.0)

    def test_empty_ground_truth_text_and_empty_region_lists(self):
        p_blank = Page(page_id="p_blk", filename="blank.png", width=300, height=300, status="complete", blank="blank")
        gt_blank = Truth(
            page_id="p_blk",
            filename="blank.png",
            sha256="blk",
            reviewed=True,
            text="",
            figures=[],
            tables=[],
        )
        m_exact = metrics([(gt_blank, p_blank)])
        self.assertNotIn("CER", m_exact)
        self.assertEqual(m_exact["empty_text_exact_match"]["value"], 1.0)
        self.assertEqual(m_exact["empty_text_hallucinated_chars"]["value"], 0.0)
        self.assertEqual(m_exact["figures_empty_exact"]["value"], 1.0)
        self.assertEqual(m_exact["tables_empty_exact"]["value"], 1.0)

        p_halluc = Page(
            page_id="p_blk",
            filename="blank.png",
            width=300,
            height=300,
            status="complete",
            lines=[Line(id="l1", bbox=(10, 10, 50, 30), polygon=[], text="Noise", score=0.7, source="gray")],
            text_blocks=[Block(id="b1", bbox=(10, 10, 50, 30), type="other_text", text="Noise", normalized="Noise", line_ids=["l1"], order=1)],
        )
        m_halluc = metrics([(gt_blank, p_halluc)])
        self.assertEqual(m_halluc["empty_text_exact_match"]["value"], 0.0)
        self.assertEqual(m_halluc["empty_text_hallucinated_chars"]["value"], 5.0)

    def test_synthetic_demo_ground_truth_fixture_evaluation(self):
        gt_path = ROOT / "assets/samples/synthetic_demo/synthetic_ground_truth.json"
        ext_path = ROOT / "assets/samples/synthetic_demo/extracted_page.json"
        if not (gt_path.is_file() and ext_path.is_file()):
            self.skipTest("Synthetic demo fixture not present in unpacked bundle")

        gt = Truth.model_validate(load(gt_path))
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION FIXTURE ONLY", gt.notes)
        ext = load(ext_path)
        # Convert simplified ExtractedPage record into a Page-compatible structure for metrics()
        page = Page(
            schema_version="1.0",
            page_id=ext["page_id"],
            filename=ext["filename"],
            width=ext["width"],
            height=ext["height"],
            printed_page_number=ext["printed_page_number"],
            status=ext["status"],
            blank=ext["blank"],
            lines=[
                Line(id=l["id"], bbox=tuple(l["bbox"]), polygon=[], text=l["text"], score=l["score"], source="saved", review=l["review"])
                for l in ext["lines"]
            ],
            text_blocks=ext["text_blocks"],
            tables=ext["tables"],
            catalog_entries=ext["catalog_entries"],
            price_lists=ext["price_lists"],
            figures=[{**f, "method": f.get("method", "connected ink")} for f in ext["figures"]],
            symbols=ext["symbols"],
            relationships=ext["relationships"],
        )
        res = metrics([(gt, page)])
        self.assertEqual(res["figure_reference_accuracy"]["value"], 1.0)
        self.assertEqual(res["table_structure_exact"]["value"], 1.0)
        self.assertEqual(res["numeric_exact"]["value"], 1.0)
        self.assertEqual(res["block_class_accuracy"]["value"], 1.0)
        self.assertEqual(res["pairwise_order_accuracy"]["value"], 1.0)
        self.assertEqual(res["relationship_recall"]["value"], 1.0)
        self.assertLess(res["CER"]["value"], 0.05)


if __name__ == "__main__":
    unittest.main()
