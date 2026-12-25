"""Unit tests for the controlled OCR and optional VLM benchmark harness."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts import benchmark_vlm_vs_ocr as bench
from src.engines import Engines
from src.schema import save


class BenchmarkHarnessTests(unittest.TestCase):
    def test_environment_probe_and_dry_run_graceful_gpu_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / "manifest.json"
            save(
                manifest_path,
                {
                    "manifest_version": "1.0",
                    "name": "unit_manifest",
                    "pages": [{"page_id": "p_1", "filename": "a.png", "sha256": None, "stratum": "test"}],
                },
            )
            fake_env = {
                "timestamp_utc": "2026-12-22T00:00:00+00:00",
                "os": "Windows 11",
                "python": "3.12.10",
                "cpu_logical_cores": 12,
                "cpu_physical_cores": 6,
                "ram_total_gib": 15.7,
                "ram_available_gib": 6.0,
                "packages": {"paddlepaddle": "3.2.2", "paddleocr": "3.3.2", "paddlex": "3.3.13"},
                "paddle_cuda_available": False,
                "gpu": {
                    "detected": True,
                    "name": "Quadro P1000",
                    "driver_version": "582.42",
                    "total_vram_mib": 4096.0,
                    "free_vram_mib": 2900.0,
                },
                "qwen_vlm_ready": False,
                "qwen_vlm_skip_reasons": ["Insufficient VRAM (< 10 GiB free)"],
            }
            with patch.object(bench, "probe_environment", return_value=fake_env):
                report = bench.run_benchmark(
                    manifest_path,
                    ["A", "B1", "B2", "C"],
                    dry_run=True,
                )
            self.assertEqual(report["mode"], "dry_run")
            self.assertEqual(report["configurations"]["A"]["status"], "ready_to_measure")
            self.assertEqual(report["configurations"]["B1"]["status"], "ready_to_measure")
            self.assertEqual(report["configurations"]["B2"]["status"], "ready_to_measure")
            self.assertEqual(report["configurations"]["C"]["status"], "would_skip_unsupported_hardware")

    def test_measured_ablation_separates_variants_from_regional_and_skips_vlm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "scans"
            in_dir.mkdir()
            img = Image.new("RGB", (320, 240), (245, 245, 245))
            for x in range(30, 220):
                img.putpixel((x, 60), (20, 20, 20))
            scan_file = in_dir / "doc1.png"
            img.save(scan_file)
            sha = hashlib.sha256(scan_file.read_bytes()).hexdigest()

            manifest_path = root / "manifest.json"
            save(
                manifest_path,
                {
                    "manifest_version": "1.0",
                    "name": "ablation_test",
                    "pages": [{"page_id": "p_doc1", "filename": "doc1.png", "sha256": sha, "stratum": "fixture"}],
                },
            )

            def fake_get(self_eng, key):
                self_eng.loaded[key] = object()
                self_eng.cost[key] = 0.01
                return self_eng.loaded[key]

            def fake_predict(self_eng, key, arr, p, tag):
                if key == "layout":
                    return {"res": {"boxes": [{"label": "figure_title", "coordinate": [20, 95, 240, 145], "score": 0.55}]}}
                if key == "ocr":
                    if tag == "gray":
                        return {
                            "res": {
                                "rec_texts": ["10a. Valve"],
                                "rec_scores": [0.95],
                                "rec_polys": [[[25, 45], [160, 45], [160, 65], [25, 65]]],
                            }
                        }
                    if tag in ("normalized", "denoised"):
                        return {
                            "res": {
                                "rec_texts": ["10a. Valve", "$15.00"],
                                "rec_scores": [0.95, 0.94],
                                "rec_polys": [
                                    [[25, 45], [160, 45], [160, 65], [25, 65]],
                                    [[220, 45], [290, 45], [290, 65], [220, 65]],
                                ],
                            }
                        }
                    # Regional crop tag ("crop1"...) only fires when region_limit > 0 (Config B2)!
                    return {
                        "res": {
                            "rec_texts": ["Fig. 10 Caption"],
                            "rec_scores": [0.92],
                            "rec_polys": [[[5, 5], [180, 5], [180, 30], [5, 30]]],
                        }
                    }
                return {"res": {"structure": [], "bbox": []}}

            fake_env = bench.probe_environment()
            fake_env["qwen_vlm_ready"] = False
            fake_env["qwen_vlm_skip_reasons"] = ["Test CPU environment (< 10 GiB CUDA VRAM)"]

            out_json = root / "report.json"
            out_md = root / "REPORT.md"
            with (
                patch.object(bench, "probe_environment", return_value=fake_env),
                patch.object(Engines, "get", autospec=True, side_effect=fake_get),
                patch.object(Engines, "predict", autospec=True, side_effect=fake_predict),
            ):
                report = bench.run_benchmark(
                    manifest_path,
                    ["A", "B1", "B2", "C"],
                    input_dir=in_dir,
                    fallback_workspace=None,
                    output_dir=root / "runs",
                    report_json=out_json,
                    report_md=out_md,
                )

            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            # A has 1 line; B1 adds "$15.00" from multi-variant (2 lines); B2 adds "Fig. 10 Caption" from regional crop (3 lines)!
            self.assertEqual(report["configurations"]["A"]["quality_and_coverage"]["total_accepted_lines"], 1)
            self.assertEqual(report["configurations"]["B1"]["quality_and_coverage"]["total_accepted_lines"], 2)
            self.assertEqual(report["configurations"]["B2"]["quality_and_coverage"]["total_accepted_lines"], 3)
            self.assertIsNone(report["configurations"]["B2"]["ground_truth_accuracy_metrics"])
            self.assertEqual(report["configurations"]["C"]["status"], "skipped_unsupported_hardware")

            ab = report["ablation_comparisons"]
            self.assertEqual(ab["pure_multi_variant_effect_B1_minus_A"]["delta_accepted_lines"], 1)
            self.assertEqual(ab["pure_regional_refinement_effect_B2_minus_B1"]["delta_accepted_lines"], 1)
            self.assertGreater(
                ab["pure_regional_refinement_effect_B2_minus_B1"]["regional_crop_raw_detections_added"],
                0,
            )
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Factor Attribution: Multi-Variant OCR Reconciliation vs. Regional Refinement", md_text)
            self.assertIn("Reproducible Google Colab GPU Execution Commands", md_text)


if __name__ == "__main__":
    unittest.main()
