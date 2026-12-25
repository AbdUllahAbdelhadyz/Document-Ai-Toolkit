"""Synthetic evidence checks independent of the development scans."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from pydantic import ValidationError

from src import imaging, objects, pipeline, refinement, text
from src.schema import Config, Figure, Line, Page, load, save, validate


def line(i, b, t, score=0.97, source="gray"):
    return Line(
        id=i, bbox=b, polygon=[], text=t, score=score, source=source, review=False
    )


class Quality(unittest.TestCase):
    def setUp(self):
        self.page = Page(filename="leaf.jpg", page_id="p", width=480, height=450)
        self.rgb = np.full((450, 480, 3), 220, np.uint8)

    def test_both_gutters_and_uncertainty(self):
        lines = []
        for y in range(50, 400, 30):
            lines.extend(
                [
                    line("a" + str(y), (0, y, 36, y + 20), "end"),
                    line("b" + str(y), (120, y, 390, y + 20), "long printed sentence"),
                ]
            )
        g = imaging.gray(self.rgb)
        self.assertEqual(refinement.isolate(g, lines, 20).side, "uncertain")
        g[:, 74:79] = 100
        right = refinement.isolate(g, lines, 20)
        self.assertEqual(right.side, "right")
        for l in lines:
            x, y, r, s = l.bbox
            l.bbox = 480 - r, y, 480 - x, s
        left = refinement.isolate(g[:, ::-1], lines, 20)
        self.assertEqual(left.side, "left")
        self.assertEqual(left.bbox[2], 480 - right.bbox[0])
        self.page.raw_lines = lines
        refinement.refine(self.rgb, self.page)
        self.assertEqual(len(self.page.lines), len(lines))
        self.assertTrue(self.page.warnings)

    def test_reconcile_fragments_and_parallel_lines(self):
        raw = [
            line("full", (25, 30, 310, 52), "First word and a complete line", 0.93),
            line("part", (25, 31, 100, 51), "First word", 0.99, "crop1"),
            line("thin", (30, 44, 165, 51), "nonsense", 0.35, "crop2"),
            line("next", (25, 48, 310, 70), "First word and a complete line"),
        ]
        result = refinement.reconcile(raw)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].text, raw[0].text)
        self.assertEqual(len(result[0].alternatives), 2)
        self.assertTrue(all(a["reason"] for a in result[0].alternatives))
        self.assertFalse(raw[0].alternatives)

    def test_symbols_and_unresolved_illustration(self):
        p = self.page
        p.raw_lines = [
            line("a", (80, 80, 95, 102), "Ω"),
            line("b", (170, 85, 190, 105), "A"),
            line("c", (55, 160, 120, 280), "Q", 0.23),
            line("d", (20, 370, 355, 390), "a normal line of text"),
        ]
        p.figures = [
            Figure(id="f", bbox=(45, 60, 310, 330), crop="f.png", method="test")
        ]
        refinement.refine(self.rgb, p)
        p.text_blocks = text.blocks(p)
        p.relationships = objects.relationships(p)
        self.assertEqual(
            {b.text for b in p.text_blocks if b.type == "annotation"}, {"Ω", "A"}
        )
        self.assertEqual(p.excluded_ocr[0].line.text, "Q")
        self.assertIsNone(p.figures[0].description)
        self.assertTrue(p.figures[0].needs_vlm)
        validate(p)
        with self.assertRaises(ValidationError):
            p.excluded_ocr.clear()
            validate(p)

    def test_fraction_and_conflicting_currencies(self):
        p = self.page
        for i, price in enumerate(["£02.50", "3.00", "$4.00"]):
            y = 50 + i * 26
            p.lines.extend(
                [
                    line(
                        f"i{i}",
                        (20, y, 310, y + 20),
                        f"{i + 20}b. Rule, 2½ × 1/4 in., 3 1/2 ft.",
                    ),
                    line(f"p{i}", (380, y, 440, y + 20), price),
                ]
            )
        p.catalog_entries = text.catalog(p)
        p.price_lists = text.price_lists(p)
        self.assertEqual(len(p.price_lists[0].cells), 9)
        self.assertEqual(
            [m.value for m in p.catalog_entries[0].measurements], ["2½ × 1/4", "3 1/2"]
        )
        self.assertIsNone(p.catalog_entries[1].currency)
        self.assertEqual(p.catalog_entries[0].price_text, "£02.50")
        p.catalog_entries.pop()
        text.price_lists(p)
        self.assertEqual(p.catalog_entries[1].currency_source, "inferred_column")
        self.assertEqual(p.catalog_entries[1].currency_evidence, ["p0"])
        self.assertEqual(p.catalog_entries[1].price_text, "3.00")

    def test_classification_and_historical_alternative(self):
        p = self.page
        a = line("a", (50, 55, 390, 80), "ſame fentence")
        a.alternatives = [dict(source="crop", text="same sentence", score=0.97)]
        p.lines = [
            a,
            line("b", (50, 350, 270, 365), "* marked note"),
            line("c", (158, 418, 187, 438), "Z 8"),
            line("d", (325, 418, 390, 438), "more"),
        ]
        blocks = text.blocks(p)
        self.assertEqual(
            [b.type for b in blocks],
            ["paragraph", "footnote", "signature", "catchword"],
        )
        self.assertEqual(blocks[0].normalized, "same sentence")
        self.assertEqual(blocks[0].text, a.text)

    def test_cache_and_history(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            Image.new("RGB", (100, 100), "white").save(root / "a.png")
            c = Config(input_dir=d, output_dir=str(root / "out"), visualize=False)
            a = pipeline.run_pipeline(c)[0]
            approvals = c.root / "config/approved.json"
            save(approvals, {"unrelated": "unchanged"})
            report = c.root / "reports/processing_report.json"
            previous = report.read_bytes()
            pipeline.run_pipeline(c)
            self.assertEqual(load(report)["resumed"], 1)
            self.assertIn(
                previous,
                [
                    f.read_bytes()
                    for f in report.parent.glob("history/*/processing_report.json")
                ],
            )
            c.review_threshold = 0.72
            b = pipeline.run_pipeline(c)[0]
            self.assertNotEqual(a.metadata["cache_key"], b.metadata["cache_key"])
            checksum = imaging.checksum
            with patch.object(
                imaging,
                "checksum",
                side_effect=lambda f: (
                    "changed" if f.name == "refinement.py" else checksum(f)
                ),
            ):
                updated = pipeline.run_pipeline(c)[0]
            self.assertNotEqual(updated.metadata["cache_key"], b.metadata["cache_key"])
            self.assertEqual(load(report)["resumed"], 0)
            self.assertEqual(load(approvals), {"unrelated": "unchanged"})


@unittest.skipUnless(
    all(
        Path(folder, "outputs/pages.jsonl").exists()
        for folder in ("development", "development_quality")
    ),
    "Local comparison workspaces required",
)
class DevelopmentComparison(unittest.TestCase):
    def test_preservation_and_provenance(self):
        from src.schema import records

        baseline, current = Path("development"), Path("development_quality")
        before, after = [
            {
                p.page_id: p
                for p in map(Page.model_validate, records(root / "outputs/pages.jsonl"))
            }
            for root in (baseline, current)
        ]
        self.assertEqual(before.keys(), after.keys())
        for key, p in after.items():
            old = before[key]
            self.assertEqual(p.status, "complete")
            self.assertEqual(p.metadata["sha256"], old.metadata["sha256"])
            for kind in ("ocr", "layout"):
                for raw in (baseline / "outputs" / kind).glob(key + "_*.json"):
                    self.assertEqual(
                        raw.read_bytes(),
                        (current / raw.relative_to(baseline)).read_bytes(),
                    )
            self.assertCountEqual(
                [(f.reference, f.bbox) for f in old.figures],
                [(f.reference, f.bbox) for f in p.figures],
            )
            for f in p.figures:
                self.assertEqual(
                    (baseline / f.crop).read_bytes(), (current / f.crop).read_bytes()
                )
                self.assertTrue(f.description and f.description_entry)
                self.assertEqual(f.description_source, "linked_catalog_text")
                self.assertTrue(
                    any(
                        b.type == "figure_reference" and f.reference_line in b.line_ids
                        for b in p.text_blocks
                    )
                )
            self.assertEqual(
                [(e.item_number, e.price) for e in old.catalog_entries],
                [(e.item_number, e.price) for e in p.catalog_entries],
            )
            self.assertEqual(
                [i for t in p.price_lists for i in t.entry_ids],
                [e.id for e in p.catalog_entries],
            )
            self.assertCountEqual(
                [i for b in p.text_blocks for i in b.line_ids], [l.id for l in p.lines]
            )
            self.assertTrue(all(b.reason for b in p.text_blocks))
            self.assertTrue(all(e.reason for e in p.excluded_ocr))
            self.assertEqual(
                [b.order for b in p.text_blocks], list(range(1, len(p.text_blocks) + 1))
            )
            self.assertFalse(any(b.type == "footnote" for b in p.text_blocks))
            for view in (
                "target",
                "raw_ocr",
                "ocr",
                "suppressed",
                "blocks",
                "figures",
                "catalog",
                "order",
            ):
                with Image.open(
                    current / f"outputs/visualizations/{key}_{view}.png"
                ) as img:
                    img.verify()
