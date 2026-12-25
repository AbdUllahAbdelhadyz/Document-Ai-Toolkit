"""Critical decisions on unrelated geometry, digits, item series and currencies."""

import unittest
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np

from src import critical, imaging, objects, text
from src.measurements import measurements, parse
from src.pipeline import target
from src.schema import (
    Config,
    Entry,
    Figure,
    Line,
    Page,
    digest,
    load,
    records,
    validate,
)


def reading(key, t, y=30, x=15, right=245, alternatives=()):
    return Line(
        id=key,
        bbox=(x, y, right, y + 18),
        polygon=[],
        source="test",
        text=t,
        score=0.99,
        review=True,
        alternatives=[
            dict(id=f"alt{i}", source="variant", text=v, score=0.99)
            for i, v in enumerate(alternatives)
        ],
    )


class Critical(unittest.TestCase):
    def setUp(self):
        self.p = Page(page_id="p", filename="leaf.png", width=420, height=360)
        self.img = np.full((360, 420, 3), 240, np.uint8)
        self.c = Config(visualize=False)

    def test_numeric_forms(self):
        row = reading(
            "a",
            "2⅝ × 3/4in., 6-1/8 ft., 7³⁄₈ inches, 1.250 psi, 9 lbs. per square inch",
        )
        ms = measurements([row])
        self.assertEqual(
            [m.value for m in ms], ["2⅝ × 3/4", "6-1/8", "7³⁄₈", "1.250", "9"]
        )
        self.assertEqual(ms[-1].unit, "lbs. per square inch")
        self.assertEqual(parse(ms[0].value)["exact"], ["21/8", "3/4"])
        self.assertEqual(parse(ms[2].value)["normalized"], "7 3/8")
        self.assertEqual(parse(ms[3].value)["exact"], ["5/4"])
        self.assertTrue(all(m.review for m in ms))

    def test_damaged_and_ambiguous(self):
        rows = [
            reading("a", "6//3 in., 7x? in., 9/0 ft., 3x ft., 8¹ in., 2g in."),
            reading("b", "8.6 lb.", alternatives=["8.9 lb."]),
        ]
        ms = measurements(rows)
        self.assertEqual(len(ms), 7)
        self.assertTrue(all(m.value is None and m.review for m in ms))
        self.assertEqual(ms[-1].alternatives, ["8.9 lb."])

    def test_synthetic_stack_and_missing_denominator(self):
        # One baseline digit, two small glyphs sharing x, and a central rule.
        self.img[32:42, 55:60] = 0
        self.img[32:37, 63:66] = 0
        self.img[38, 62:67] = 0
        self.img[40:46, 63:66] = 0
        for lower, expected in [("8", "7 3/8"), ("?", None)]:
            p = self.p.model_copy(deep=True)
            p.lines = [reading("a", "7q ft.", right=108)]
            engine = Mock()
            engine.recognize_region.side_effect = [
                (v, 0.99) for v in ["7 ft."] * 4 + ["3"] * 2 + [lower] * 2
            ]
            critical.verify(self.img, p, self.c, engine)
            rec = p.metadata["critical_fields"]["a"]["measurements"]["0"]
            self.assertEqual(rec["stack_boxes"], [(62, 32, 67, 46)])
            self.assertEqual(
                measurements(p.lines, p.metadata["critical_fields"])[0].value, expected
            )
            self.assertEqual(p.quality["critical_probes"], 8)
            self.assertTrue(p.lines[0].review)
            self.assertEqual(p.metadata["critical_fields"]["a"]["original"], "7q ft.")
            validate(p)

    def test_approval_key_and_boundary_propagation(self):
        p = self.p
        p.lines = [
            reading(
                "a",
                "007z. Link-barand cable of8 feet",
                alternatives=["007z. Link-barand cable of 8 feet"],
            ),
            reading("b", "£01.70", x=330, right=394),
        ]
        prior = digest(target(p))
        critical.verify(self.img, p, self.c, None)
        self.assertNotEqual(prior, digest(target(p)))
        self.assertTrue(p.lines[0].review)
        self.assertIn("007z. Link-barand cable of 8 feet", p.lines[0].text)
        p.catalog_entries = text.catalog(p)
        p.text_blocks = text.blocks(p)
        self.assertEqual(p.catalog_entries[0].item_number, "007z")
        self.assertEqual(p.text_blocks[0].normalized, p.lines[0].text)
        self.assertEqual(p.catalog_entries[0].measurements[0].text, "8 feet")

    def test_price_conflicts_and_competing_rows(self):
        p = self.p
        p.lines = [
            reading("a", "31b. Rule", alternatives=["38b. Rule"]),
            reading("b", "$12.00", x=300, right=359),
            reading("c", "32b. Reel", 60),
            reading("d", "4.10", 60, 300, 359, ["4.70"]),
            reading("e", "33b. Lid", 90),
            reading("f", "£1.10", 90, 300, 359, ["$1.10"]),
            reading("g", "34b. Twin", 120),
            reading("h", "3.10", 120, 250, 290),
            reading("i", "3.80", 120, 300, 359),
        ]
        entries = text.catalog(p)
        self.assertEqual(len(entries), 4)
        self.assertTrue(all(e.price is None and e.review for e in entries))
        self.assertIsNone(entries[0].item_number)
        self.assertEqual(len(p.warnings), 4)

    def test_multiline_and_column(self):
        p = self.p
        p.lines = [
            reading("a", "82n. Case", 60),
            reading("b", "with lid ....", 82, 55),
            reading("c", "£03.50", 82, 300, 366),
            reading("d", "83n. Band", 104),
            reading("e", "5.06", 104, 312, 365),
            reading("f", "84n. Rod", 126),
            reading("g", "2.87", 126, 257, 300),
        ]
        p.catalog_entries = text.catalog(p)
        p.price_lists = text.price_lists(p)
        a, b, c = p.catalog_entries
        self.assertEqual((a.price, a.currency_source), ("03.50", "printed"))
        self.assertEqual((b.price_text, b.currency_evidence), ("5.06", ["c"]))
        self.assertEqual(p.price_lists[0].cells[1].line_ids, ["a", "b"])
        self.assertIsNone(c.price)
        self.assertIsNone(c.currency)
        validate(p)

    def test_figure_series_and_duplicate_labels(self):
        p = self.p
        for i, n in enumerate(["41", "42"]):
            p.figures.append(
                Figure(
                    id=f"f{i}",
                    bbox=(i * 100, 5, 90 + i * 100, 55),
                    reference=n,
                    method="test",
                    crop="fixture.png",
                )
            )
        for i, n in enumerate(["41m", "41p", "42m", "42p"]):
            p.catalog_entries.append(
                Entry(
                    id=f"e{i}",
                    item_number=n,
                    text=n,
                    bbox=(30, 90 + i * 25, 300, 110 + i * 25),
                    line_ids=[],
                )
            )
        self.assertFalse(objects.relationships(p))
        p.catalog_entries.pop()
        links = objects.relationships(p)
        self.assertEqual([a.target for a in links], ["e0", "e2"])
        self.assertIsNone(p.catalog_entries[1].figure_reference)
        p.figures[1].reference = "41"
        self.assertFalse(objects.relationships(p))

    def test_no_probe_for_clean_line_and_budget(self):
        engine = Mock()
        engine.recognize_region.return_value = ("?", 0.1)
        self.img[30:45:2] = 0
        self.p.lines = [reading("a", "a clear line")]
        critical.verify(self.img, self.p, self.c, engine)
        engine.recognize_region.assert_not_called()
        self.p.lines = [reading("a", "3? in., 5? ft., 6? cm")]
        self.c.region_limit = 1
        critical.verify(self.img, self.p, self.c, engine)
        self.assertLessEqual(engine.recognize_region.call_count, 6)
        self.assertTrue(all(m.value is None for m in measurements(self.p.lines)))


ROOT = Path("critical_comparison")
OUT = ROOT / "outputs"
BASE = Path("development_quality/outputs")


@unittest.skipUnless(
    (OUT / "pages.jsonl").exists() and (BASE / "pages.jsonl").exists(),
    "Local sample comparison required",
)
class SampleRegression(unittest.TestCase):
    def test_sample_artifacts(self):
        old = records(BASE / "pages.jsonl")
        new = records(OUT / "pages.jsonl")
        rows = records(OUT / "extracted_pages.jsonl")
        self.assertEqual(rows, records(OUT / "review_required.jsonl"))
        self.assertEqual(len(rows), 2)
        self.assertEqual(records(OUT / "finetuning.jsonl"), [])
        with ZipFile(ROOT / "DATA_ENGINEERING_HANDOVER.zip") as z:
            self.assertIsNone(z.testzip())
            for name in z.namelist():
                if name.startswith("outputs/"):
                    self.assertEqual(z.read(name), (ROOT / name).read_bytes())
        for a, b, row in zip(old, new, rows, strict=True):
            p = Page.model_validate(b)
            self.assertEqual(p.status, "complete")
            self.assertEqual(row, load(OUT / "pages" / (p.page_id + ".json")))
            self.assertEqual(b, load(ROOT / "checkpoints" / (p.page_id + ".json")))
            for field in [
                "raw_lines",
                "excluded_ocr",
                "target_page",
                "page_id",
                "filename",
            ]:
                self.assertEqual(a[field], b[field])
            self.assertEqual(
                [(l["id"], l["evidence_ids"]) for l in a["lines"]],
                [(l.id, l.evidence_ids) for l in p.lines],
            )
            self.assertTrue(
                all(
                    not u["review"] or v.review
                    for u, v in zip(a["lines"], p.lines, strict=True)
                )
            )
            for folder in ["ocr", "layout"]:
                for path in (BASE / folder).glob(p.page_id + "_*.json"):
                    self.assertEqual(
                        path.read_bytes(), (OUT / folder / path.name).read_bytes()
                    )
            for field in [
                "catalog_entries",
                "price_lists",
                "text_blocks",
                "relationships",
                "tables",
            ]:
                self.assertEqual(b[field], row[field])
            self.assertEqual(
                [l["text"] for l in row["lines"]], [l.text for l in p.lines]
            )
            if not a["catalog_entries"]:
                self.assertEqual(
                    digest(target(Page.model_validate(a))), digest(target(p))
                )
                self.assertEqual(p.quality["critical_probes"], 0)
                continue
            self.assertNotEqual(
                digest(target(Page.model_validate(a))), digest(target(p))
            )
            self.assertEqual(
                [
                    (e.item_number, e.price_text, e.figure_reference)
                    for e in p.catalog_entries
                ],
                [
                    ("116t", "$125.00", "116"),
                    ("116a", "5.00", None),
                    ("117t", "35.00", "117"),
                    ("118t", "50.00", "118"),
                    ("119t", "30.00", "119"),
                    ("120t", "35.00", "120"),
                ],
            )
            self.assertEqual(len(p.price_lists), 1)
            self.assertEqual(
                [e.currency_source for e in p.catalog_entries],
                ["printed"] + ["inferred_column"] * 5,
            )
            self.assertEqual(
                [(m.value, m.unit) for m in p.catalog_entries[-1].measurements],
                [("4", "feet")],
            )
            self.assertEqual(len(p.figures), 5)
            self.assertEqual(sum(l.kind == "catalog" for l in p.relationships), 5)
            rgb = imaging.read(OUT / row["image"])
            for f, original in zip(p.figures, a["figures"], strict=True):
                self.assertEqual(list(f.bbox), original["bbox"])
                self.assertEqual(f.description_source, "linked_catalog_text")
                self.assertTrue(f.needs_vlm and f.review)
                np.testing.assert_array_equal(
                    imaging.crop(rgb, f.bbox), imaging.read(ROOT / f.crop)
                )
                self.assertEqual(
                    (ROOT / f.crop).read_bytes(), (BASE.parent / f.crop).read_bytes()
                )
                self.assertFalse(
                    any(imaging.intersect(f.bbox, l.bbox) for l in p.lines)
                )
            for e in p.catalog_entries:
                self.assertTrue(all(m.review for m in e.measurements))
                for m in e.measurements:
                    self.assertIn(m.text, e.text)
                    self.assertIn(
                        m.text,
                        next(b.text for b in p.text_blocks if m.line_id in b.line_ids),
                    )
