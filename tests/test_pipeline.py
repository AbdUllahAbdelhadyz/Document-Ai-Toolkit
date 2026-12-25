import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from pydantic import ValidationError

from src import imaging as im
from src import objects, text
from src.engines import Engines, merge, parse_layout, parse_lines
from src.evaluation import Annotation, Truth, choose, evaluate, metrics
from src.optional import parse_suggestion
from src.pipeline import attempt, diagnose, run_pipeline
from src.schema import Config, Figure, Line, Page, encode, load, records, save, validate


def line(i, b, t):
    return Line(id=i, bbox=b, text=t, polygon=[], score=0.96, source="unit")


class Fixtures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.c = Config(
            input_dir=str(self.dir),
            output_dir=str(self.dir / "out"),
            mode="full",
            max_retries=0,
            visualize=False,
            variants=["gray"],
            region_limit=0,
        )
        self.rgb = np.full((300, 400, 3), 255, np.uint8)
        self.page = Page(page_id="p", filename="p.png", width=400, height=300)

    def image(self, name="b.png", value=255):
        Image.new("RGB", (400, 300), (value,) * 3).save(self.dir / name)

    def test_config(self):
        self.assertEqual(Config.model_validate(load("config/default.json")), Config())
        with self.assertRaises(ValidationError):
            Config(sample_limit=0)
        with self.assertRaises(ValidationError):
            Config(layout_model="obsolete")

    def test_discovery(self):
        self.c.initialize()
        for name in ["a.JPEG", "b.png", "c.WEBP", "d.jpg"]:
            self.image(name)
        im.write(self.c.root / "outputs/figures/test.png", self.rgb)
        self.assertEqual(len(self.c.discover()), 4)
        self.c.mode = "sample"
        self.assertEqual([f.name for f in self.c.discover()], ["a.JPEG", "b.png"])

    def test_io_variants(self):
        a = self.rgb
        a[10, 10] = (230, 231, 232)
        im.write(self.dir / "x.png", a)
        np.testing.assert_array_equal(im.read(self.dir / "x.png"), a)
        for name in [
            "rgb",
            "gray",
            "normalized",
            "denoised",
            "clahe",
            "otsu",
            "adaptive",
        ]:
            self.assertEqual(im.variant(a, name).shape[:2], (300, 400))
        self.assertFalse(im.analyze(a)["uniform_white"])

    def test_roundtrip(self):
        m, size = im.rotation(400, 300, 4)
        pts = np.array([[0.0, 0.0], [400, 0], [400, 300], [0, 300]])
        rotated = pts @ m[:, :2].T + m[:, 2]
        self.assertTrue(
            np.all(rotated >= -1e-6) and np.all(rotated <= np.array(size) + 1e-6)
        )
        got, b = im.project(rotated, cv2.invertAffineTransform(m), 400, 300)
        np.testing.assert_allclose(pts, got, atol=1e-5)
        self.assertEqual(b, (0, 0, 400, 300))

    def test_bad_boxes(self):
        with self.assertRaises(ValueError):
            im.clip([5, 7, 4, 9], 100, 100)
        with self.assertRaises(ValidationError):
            line("a", (0, 0, 0, 2), "x")
        self.page.lines = [line("a", (1, 2, 555, 20), "ſü")]
        with self.assertRaises(ValueError):
            validate(self.page)
        self.assertAlmostEqual(im.iou((0, 0, 3, 3), (0, 0, 1, 1)), 1 / 9)

    def test_native(self):
        with self.assertRaises(ValueError):
            parse_layout(
                {"type": "figure", "bbox": [], "res": [], "img_idx": 0}, self.page
            )
        raw = {
            "res": {
                "boxes": [
                    {
                        "label": "image",
                        "coordinate": [0, 0, 100, 100],
                        "cls_id": 42,
                        "score": 0.999891,
                    },
                    {"label": "text", "coordinate": [50, 60, 90, 80]},
                ]
            }
        }
        a, b = parse_layout(raw, self.page)
        self.assertEqual((a.cls_id, a.score), (42, 0.999891))
        self.assertIsNone(b.score)
        self.assertIsNone(a.native_order)
        self.assertEqual(len(self.page.metadata["overlaps"]), 1)
        with self.assertRaises(RuntimeError):
            Engines(self.c).confirm(
                "layout",
                SimpleNamespace(config={"Global": {"model_name": "wrong"}}),
                "right",
            )

    def test_ocr_parser(self):
        raw = {
            "rec_polys": [[[0, 0], [20, 0], [20, 20], [0, 20]]],
            "rec_texts": ["ſign ±"],
        }
        lines = parse_lines(
            raw, np.array([[0.5, 0, 10], [0, 0.5, 40]]), self.page, "gray", self.c
        )
        self.assertEqual(lines[0].bbox, (10, 40, 20, 50))
        self.assertIsNone(lines[0].score)
        self.page.lines = lines
        b = text.blocks(self.page)[0]
        self.assertEqual((b.text, b.normalized), ("ſign ±", "sign ±"))
        self.assertIn("ſign", encode(b.model_dump()))
        raw["rec_scores"] = [0.8, 0.1]
        with self.assertRaises(ValueError):
            parse_lines(raw, np.eye(2, 3), self.page, "gray", self.c)

    def test_merge_watermark(self):
        lines = [line("x", (0, 0, 100, 100), "imprint")]
        merge(lines, [line("y", (30, 30, 50, 40), "81")])
        merge(lines, [line("z", (29, 29, 51, 41), "81")])
        self.assertEqual([l.text for l in lines], ["imprint", "81"])

    def test_resume_corruption_duplicates_and_blank(self):
        (self.dir / "a.jpg").write_bytes(b"corrupt")
        self.image()
        self.image("c.png")
        pages = run_pipeline(self.c)
        self.assertEqual([p.status for p in pages], ["failed", "complete", "complete"])
        self.assertEqual(pages[1].blank, "blank")
        self.assertEqual(pages[2].metadata["duplicate_of"], pages[1].page_id)
        self.assertTrue(diagnose(self.c, pages[0].page_id)["errors"])
        root = self.c.root
        self.assertEqual(len(list((root / "checkpoints").glob("*.json"))), 3)
        run_pipeline(self.c)
        self.assertEqual(load(root / "reports/processing_report.json")["resumed"], 2)
        data = records(root / "outputs/pages.jsonl")
        self.assertEqual(len({p["page_id"] for p in data}), len(data))
        self.assertFalse(records(root / "outputs/finetuning.jsonl"))
        self.c.force = True
        run_pipeline(self.c)
        self.assertEqual(load(root / "reports/processing_report.json")["resumed"], 0)

    def test_invalidate_and_restore(self):
        self.image()
        p = run_pipeline(self.c)[0]
        path = self.c.root / f"checkpoints/{p.page_id}.json"
        path.write_text("{")
        self.assertEqual(run_pipeline(self.c)[0].status, "complete")
        self.image(value=250)
        self.assertNotEqual(
            run_pipeline(self.c)[0].metadata["sha256"], p.metadata["sha256"]
        )

    def test_initialization_failure(self):
        self.image(value=150)
        self.image("c.png")
        with patch.object(
            Engines, "get", side_effect=RuntimeError("model init failure")
        ):
            a, b = run_pipeline(self.c)
        self.assertEqual((a.status, b.status), ("failed", "complete"))
        self.assertIn("model init failure", a.errors[0])

    def test_timeout_then_resume_partial(self):
        self.image(value=150)
        with patch.object(
            Engines, "predict", side_effect=[{"boxes": []}, TimeoutError("too slow")]
        ):
            p = run_pipeline(self.c)[0]
        self.assertEqual(p.status, "partial")
        self.assertIn("TimeoutError", p.errors[0])
        with patch.object(
            Engines, "predict", return_value={"rec_texts": [], "rec_polys": []}
        ) as call:
            p = run_pipeline(self.c)[0]
        self.assertEqual(call.call_count, 1)
        self.assertEqual(p.status, "complete")
        self.assertTrue(p.warnings)

    def test_deadline(self):
        with self.assertRaises(TimeoutError):
            attempt(
                lambda: time.sleep(0.05),
                SimpleNamespace(timeout=0.01, max_retries=0),
                "timeout",
            )

    def test_oom(self):
        with self.assertRaises(MemoryError):
            attempt(lambda: (_ for _ in ()).throw(MemoryError()), self.c, "oom")

    def test_json(self):
        for bad in ["{", "{}", "[]", '{"uncertain":false,"fake":5}']:
            with self.assertRaises(ValueError):
                parse_suggestion(bad)
        self.assertTrue(
            parse_suggestion(
                json.dumps(
                    dict(
                        description="a",
                        transcription=None,
                        observation=None,
                        uncertain=True,
                    )
                )
            )["uncertain"]
        )

    def test_table(self):
        tags = [
            "<tr>",
            "<td",
            ' colspan="2"',
            "></td>",
            "</tr>",
            "<tr>",
            "<td></td>",
            "<td></td>",
        ]
        cells = text.structure(
            dict(
                structure=tags,
                bbox=[[0, 0, 100, 20], [0, 20, 50, 40], [50, 20, 100, 40]],
            ),
            (10, 10, 110, 50),
            [line("x", (12, 12, 33, 24), "A")],
        )
        self.assertEqual(
            (cells[0].colspan, cells[0].text, cells[1].text, cells[2].column),
            (2, "A", None, 1),
        )
        with self.assertRaises(ValueError):
            text.structure(dict(structure=tags, bbox=[]), (10, 10, 110, 50), [])

    def test_catalog(self):
        self.page.lines = [
            line("a", (10, 30, 180, 45), "11a. Brass, 3 in."),
            line("b", (60, 50, 190, 63), "with scale"),
            line("c", (310, 50, 375, 63), "£02.50"),
        ]
        e = text.catalog(self.page)[0]
        self.assertEqual((e.item_number, e.price, e.currency), ("11a", "02.50", "£"))
        self.assertIn("with scale", e.text)

    def test_figure(self):
        a = self.rgb
        cv2.rectangle(a, (50, 100), (90, 220), (0, 0, 0), 4)
        cv2.rectangle(a, (156, 100), (196, 220), (0, 0, 0), 4)
        cv2.line(a, (90, 210), (156, 210), (0, 0, 0), 3)
        self.page.lines = [line("x", (109, 229, 134, 242), "42")]
        figures = objects.figures(a, self.page, self.c)
        self.assertEqual(len(figures), 1)
        self.assertEqual(figures[0].reference, "42")
        self.assertTrue((self.c.root / figures[0].crop).exists())

    def test_symbol(self):
        self.page.lines = [
            line("a", (30, 30, 46, 45), "Ω"),
            line("b", (50, 30, 100, 45), "Ohm"),
            line("c", (30, 70, 45, 85), "ſ"),
        ]
        symbols = objects.symbols(self.rgb, self.page, self.c)
        self.assertEqual([(s.unicode, s.word) for s in symbols], [("Ω", "Ohm")])

    def test_approval(self):
        self.image()
        p = run_pipeline(self.c)[0]
        key = records(self.c.root / "outputs/review_queue/index.jsonl")[0][
            "target_hash"
        ]
        save(self.c.root / "config/approved.json", {p.page_id: key})
        run_pipeline(self.c)
        self.assertEqual(len(records(self.c.root / "outputs/finetuning.jsonl")), 1)
        self.image(value=248)
        run_pipeline(self.c)
        self.assertFalse(records(self.c.root / "outputs/finetuning.jsonl"))

    def test_evaluation(self):
        self.image()
        self.c.mode = "sample"
        p = run_pipeline(self.c)[0]
        self.assertIsNone(evaluate(self.c, [p])["manual_metrics"])
        p.figures = [
            Figure(
                id="x",
                bbox=(10, 10, 50, 50),
                crop="x.png",
                reference="8",
                method="test",
            )
        ]
        gt = Truth(
            page_id=p.page_id,
            filename=p.filename,
            sha256=p.metadata["sha256"],
            figures=[Annotation(id="a", bbox=(10, 10, 50, 50), reference="9")],
            reviewed=True,
            text="ab",
        )
        m = metrics([(gt, p)])
        self.assertEqual(m["figures_precision"]["value"], 1)
        self.assertEqual(m["figure_reference_accuracy"]["value"], 0)
        self.assertEqual(m["CER"]["numerator"], 2)
        self.assertEqual(choose([p], [gt.sha256]), [])
        candidates = [
            p.model_copy(update={"page_id": str(i), "metadata": {"sha256": str(i)}})
            for i in range(12)
        ]
        self.assertEqual(len(choose(candidates, [])), 10)


if __name__ == "__main__":
    unittest.main()
