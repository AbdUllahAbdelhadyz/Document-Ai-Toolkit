"""Unit tests for the interactive Gradio Document AI application (app.py)."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.engines import Engines
from src.handover import ExtractedPage

HAS_GRADIO = importlib.util.find_spec("gradio") is not None and importlib.util.find_spec("app") is not None
if HAS_GRADIO:
    import app


@unittest.skipUnless(HAS_GRADIO, "Optional gradio dependency (requirements-demo.txt) not installed")
class GradioAppTests(unittest.TestCase):
    def setUp(self):
        app.reset_shared_engines()

    def tearDown(self):
        app.reset_shared_engines()

    def test_empty_gallery_and_clean_clone_fallback_without_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty_samples"
            empty_dir.mkdir()
            with patch.object(Engines, "get", side_effect=AssertionError("Models must not load in gallery")):
                self.assertEqual(app.discover_gallery_samples(empty_dir), [])
                res = app.load_gallery_sample(None, None, empty_dir)
                self.assertIn("No Precomputed Gallery Samples Available", res[3])
                self.assertIsNone(res[9])
                demo = app.build_app(empty_dir)
                self.assertIsNotNone(demo)

            # Simulate a fresh git clone containing ONLY synthetic_demo (no private local/ folder).
            synth_src = app.DEFAULT_SAMPLES_DIR / "synthetic_demo"
            if synth_src.is_dir():
                clone_samples = Path(tmp) / "clone_samples"
                shutil.copytree(synth_src, clone_samples / "synthetic_demo")
                with patch.object(Engines, "get", side_effect=AssertionError("Models must not load in gallery")):
                    found = app.discover_gallery_samples(clone_samples)
                    self.assertEqual(len(found), 1)
                    self.assertTrue(found[0]["is_synthetic"])
                    loaded = app.load_gallery_sample(found[0]["bundle_id"], "ocr", clone_samples)
                    self.assertTrue(Path(loaded[2]).is_file())
                    self.assertIn("not** verified transcription accuracy", loaded[3])
                    parsed = json.loads(loaded[8])
                    ExtractedPage.model_validate(parsed)
                    self.assertTrue(Path(loaded[9]).is_file())

    def test_live_inference_error_handling(self):
        # 1. Missing upload
        res = app.run_live_inference(None, "Fast Mode (Single-Variant OCR)")
        self.assertIn("Upload Required", res[3])
        self.assertIsNone(res[9])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 2. Nonexistent file
            res = app.run_live_inference(str(root / "missing.png"), "Fast Mode (Single-Variant OCR)")
            self.assertIn("Upload Error", res[3])

            # 3. Unsupported format
            bad_ext = root / "doc.txt"
            bad_ext.write_text("hello", encoding="utf-8")
            res = app.run_live_inference(str(bad_ext), "Fast Mode (Single-Variant OCR)")
            self.assertIn("Unsupported File Format", res[3])

            # 4. Corrupt image bytes
            corrupt = root / "corrupt.jpg"
            corrupt.write_bytes(b"not-a-valid-jpeg")
            res = app.run_live_inference(str(corrupt), "Fast Mode (Single-Variant OCR)")
            self.assertIn("Invalid or Corrupt Image", res[3])

            # 5. Tiny image below minimum dimensions
            tiny = root / "tiny.png"
            Image.new("RGB", (8, 8), "white").save(tiny)
            res = app.run_live_inference(str(tiny), "Fast Mode (Single-Variant OCR)")
            self.assertIn("Invalid or Corrupt Image", res[3])

            # 6. Unavailable model failure handled gracefully
            valid_img = root / "doc.png"
            img = Image.new("RGB", (240, 180), (245, 245, 245))
            img.putpixel((40, 40), (10, 10, 10))
            img.save(valid_img)
            with patch.object(Engines, "predict", side_effect=RuntimeError("weights unavailable")):
                res = app.run_live_inference(str(valid_img), "Fast Mode (Single-Variant OCR)")
                # Pipeline catches stage errors and records failed page cleanly without crashing UI.
                self.assertIn("`failed`", res[3])
                self.assertIn("weights unavailable", res[3])

    def test_live_inference_fast_and_full_modes_with_lazy_engine_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "sample upload.png"
            img = Image.new("RGB", (320, 240), (248, 248, 248))
            for x in range(30, 180):
                img.putpixel((x, 50), (15, 15, 15))
            img.save(img_path)

            def fake_predict(self_eng, key, arr, p, tag):
                if key == "layout":
                    return {"res": {"boxes": [{"label": "text", "coordinate": [25, 40, 220, 75], "score": 0.94}]}}
                if key == "ocr":
                    return {
                        "res": {
                            "rec_texts": ["Invoice Total $42.50"],
                            "rec_scores": [0.965],
                            "rec_polys": [[[28, 44], [210, 44], [210, 68], [28, 68]]],
                        }
                    }
                return {"res": {"structure": [], "bbox": []}}

            progress_events = []

            def track_progress(frac, desc=""):
                progress_events.append((frac, desc))

            self.assertIsNone(app._SHARED_ENGINES)
            with patch.object(Engines, "predict", autospec=True, side_effect=fake_predict):
                fast_res = app.run_live_inference(
                    str(img_path),
                    "Fast Mode (Single-Variant OCR)",
                    timeout_seconds=120,
                    progress=track_progress,
                )
                first_engine = app._SHARED_ENGINES
                self.assertIsNotNone(first_engine)
                first_ws = first_engine.c.root

                full_res = app.run_live_inference(
                    str(img_path),
                    "Full Reconciliation Mode (Multi-Variant + Regional Verification)",
                    timeout_seconds=120,
                    progress=track_progress,
                )
                second_engine = app._SHARED_ENGINES
                self.assertIs(first_engine, second_engine)
                self.assertNotEqual(first_ws, second_engine.c.root)

            # Verify progress events, confidence reporting, overlays, and downloadable JSON.
            self.assertTrue(any("Executing pipeline stage:" in d for _, d in progress_events))
            for result in (fast_res, full_res):
                overlay_map = result[1]
                self.assertIn("ocr", overlay_map)
                self.assertTrue(Path(result[2]).is_file())
                self.assertIn("`0.9650`", result[3])
                self.assertIn("not** verified transcription accuracy", result[3])
                parsed = json.loads(result[8])
                ExtractedPage.model_validate(parsed)
                self.assertEqual(parsed["status"], "complete")
                self.assertTrue(Path(result[9]).is_file())


if __name__ == "__main__":
    unittest.main()
