"""Regression tests for coordinate sanitization and scan_071 table recovery."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import handover, text
from src import imaging as im
from src.engines import parse_layout, parse_lines
from src.pipeline import do_stage
from src.schema import Config, Line, Page, Table, valid_box, validate

# Exact raw SLANet_plus payload from scan_071.jpg (p_7f49d2f71bdaa92d7370) table t6.
SCAN_071_T6_BBOX = (269, 1399, 1226, 1473)
SCAN_071_T6_RAW = {
    "res": {
        "bbox": [
            [3, 1, 478, 1, 494, 25, 4, 25],
            [436, 1, 578, 1, 601, 33, 458, 33],
            [614, 3, 944, 3, 945, 47, 629, 46],
            [847, 7, 953, 7, 953, 50, 847, 50],
            [3, 26, 459, 26, 470, 40, 3, 40],
            [1, 42, 400, 41, 413, 72, 1, 73],
            [212, 43, 482, 42, 487, 63, 214, 63],
            [495, 41, 588, 40, 589, 66, 497, 66],
            [568, 39, 940, 39, 941, 63, 575, 63],
            [871, 40, 953, 40, 953, 58, 874, 59],
            [2, 60, 402, 59, 413, 79, 2, 79],
            [258, 60, 510, 59, 521, 74, 266, 74],
            [496, 57, 588, 57, 592, 79, 501, 79],
            [555, 57, 916, 57, 918, 79, 564, 80],
            [882, 58, 953, 58, 954, 73, 885, 73],
            [2, 75, 388, 75, 394, 95, 2, 95],
            [242, 73, 494, 72, 503, 87, 247, 87],
            [484, 70, 589, 70, 595, 93, 490, 93],
            [559, 71, 928, 70, 930, 96, 565, 96],
            [888, 70, 954, 70, 954, 88, 890, 88],
        ],
        "structure": [
            "<html>",
            "<body>",
            "<table>",
            "<tbody>",
            "<tr>",
            "<td></td>",
            "<td",
            ' rowspan="2"',
            ">",
            "</td>",
            "<td",
            ' rowspan="2"',
            ">",
            "</td>",
            "<td",
            ' rowspan="2"',
            ">",
            "</td>",
            "</tr>",
            "<tr>",
            "<td",
            ' colspan="2"',
            ">",
            "</td>",
            "</tr>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "<tr>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "<td></td>",
            "</tr>",
            "</tbody>",
            "</table>",
            "</body>",
            "</html>",
        ],
        "structure_score": 0.9443161487579346,
    }
}


def make_line(lid, bbox, txt):
    return Line(id=lid, bbox=bbox, polygon=[], text=txt, score=0.95, source="unit")


class BoundingBoxSanitizationTests(unittest.TestCase):
    def test_valid_coordinates_and_strict_schema_preserved(self):
        box, notes, err = im.sanitize_box([10, 20, 110, 50], 200, 150)
        self.assertEqual(box, (10, 20, 110, 50))
        self.assertEqual(notes, [])
        self.assertIsNone(err)

        fbox, fnotes, ferr = im.sanitize_box([10.2, 20.8, 109.1, 49.4], 200, 150)
        self.assertEqual(fbox, (10, 20, 110, 50))
        self.assertEqual(fnotes, [])
        self.assertIsNone(ferr)

        # Strict schema and im.clip contracts remain untouched.
        with self.assertRaises(ValueError):
            valid_box((10, 20, 10, 50))
        with self.assertRaises(ValueError):
            valid_box((50, 20, 10, 50))
        with self.assertRaises(ValueError):
            valid_box((-1, 0, 10, 10))
        with self.assertRaises(ValueError):
            im.clip([271, 1474, 663, 1494], 1226, 1473)

    def test_recoverable_and_unrecoverable_box_categories(self):
        # 1. Inverted coordinates -> normalized and flagged.
        inv, notes, err = im.sanitize_box([120, 90, 30, 15], 200, 150)
        self.assertEqual(inv, (30, 15, 120, 90))
        self.assertIn("inverted coordinates normalized", notes)
        self.assertIsNone(err)

        # 2. Partially negative / partially out-of-bounds -> clamped and flagged.
        neg, notes, err = im.sanitize_box([-12.5, -4.0, 80.0, 180.0], 100, 150)
        self.assertEqual(neg, (0, 0, 80, 150))
        self.assertIn("negative coordinates clamped", notes)
        self.assertIn("out-of-bounds coordinates clamped", notes)
        self.assertIsNone(err)

        # 3. Completely negative / completely out-of-bounds -> unrecoverable.
        for bad in ([-50, -40, -5, -1], [200, 10, 260, 40], [10, 150, 60, 190]):
            box, _, err = im.sanitize_box(bad, 200, 150)
            self.assertIsNone(box)
            self.assertEqual(err, "out-of-bounds bounding box")

        # 4. Zero-area boxes (including fractional floats that floor/ceil must NOT inflate).
        for zero in ([40, 20, 40, 80], [10, 33.5, 90, 33.5], [15.7, 22.3, 15.7, 22.3]):
            box, _, err = im.sanitize_box(zero, 200, 150)
            self.assertIsNone(box)
            self.assertEqual(err, "zero-area bounding box")

        pbox, _, perr = im.sanitize_polygon_box(
            [12, 40.5, 80, 40.5, 80, 40.5, 12, 40.5], 200, 150
        )
        self.assertIsNone(pbox)
        self.assertEqual(perr, "zero-area bounding box")

        # 5. Non-finite coordinates (NaN, +Inf, -Inf).
        for nf in (
            [0, 0, math.nan, 20],
            [0, -math.inf, 40, 20],
            [0, 0, 40, math.inf],
        ):
            box, _, err = im.sanitize_box(nf, 200, 150)
            self.assertIsNone(box)
            self.assertEqual(err, "non-finite coordinates")
            pbox, _, perr = im.sanitize_polygon_box(nf, 200, 150)
            self.assertIsNone(pbox)
            self.assertEqual(perr, "non-finite coordinates")

        # 6. Malformed bounding boxes and polygons.
        for malformed in (
            None,
            "10,20,30,40",
            {"x": 1},
            [1, 2, 3],
            [1, 2],
            [True, 0, 10, 10],
        ):
            box, _, err = im.sanitize_box(malformed, 200, 150)
            self.assertIsNone(box)
            self.assertEqual(err, "malformed bounding box")
        for bad_poly in (None, "poly", [], [1, 2, 3], [[1, 2], [3]], [[True, 0], [5, 5]]):
            pbox, _, perr = im.sanitize_polygon_box(bad_poly, 200, 150)
            self.assertIsNone(pbox)
            self.assertEqual(perr, "malformed bounding box")

    def test_exact_scan_071_t6_polygon_and_subsequent_cells(self):
        warnings = []
        lines = [
            make_line("l1", (275, 1402, 450, 1420), "Header A"),
            make_line("l2", (1188, 1470, 1198, 1473), "Bottom cell 18"),
        ]
        cells = text.structure(
            SCAN_071_T6_RAW["res"],
            SCAN_071_T6_BBOX,
            lines,
            warnings=warnings,
            table_id="t6",
        )
        self.assertEqual(len(cells), 20)

        # Index 15 is the exact scan_071 failing polygon [2, 75, 388, 75, 394, 95, 2, 95]
        # on the 74px-tall crop (1473 - 1399 = 74): logical structure stays intact with null bbox.
        self.assertEqual((cells[15].row, cells[15].column), (4, 0))
        self.assertIsNone(cells[15].bbox)
        self.assertEqual(len(warnings), 1)
        self.assertIn("t6: cell (4,0) index 15 bbox set to null", warnings[0])
        self.assertIn("out-of-bounds bounding box", warnings[0])

        # Subsequent cells 16..19 are NOT interrupted and retain clipped valid boxes.
        self.assertEqual(cells[16].bbox, (511, 1471, 772, 1473))
        self.assertEqual(cells[17].bbox, (753, 1469, 864, 1473))
        self.assertEqual(cells[18].bbox, (828, 1469, 1199, 1473))
        self.assertEqual(cells[19].bbox, (1157, 1469, 1223, 1473))
        self.assertEqual(cells[0].text, "Header A")
        self.assertEqual(cells[18].text, "Bottom cell 18")

        # Validate full Page and ExtractedPage projection with null-bbox cell.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(input_dir=tmp, output_dir=str(Path(tmp) / "out"))
            cfg.initialize()
            page = Page(
                page_id="p_7f49d2f71bdaa92d7370",
                filename="scan_071.jpg",
                width=1511,
                height=2000,
                status="complete",
                blank="nonblank",
                lines=lines,
                tables=[
                    Table(
                        id="t6",
                        bbox=SCAN_071_T6_BBOX,
                        method="aligned columns + SLANet_plus",
                        cells=cells,
                        structure=SCAN_071_T6_RAW["res"]["structure"],
                        score=SCAN_071_T6_RAW["res"]["structure_score"],
                        review=True,
                    )
                ],
                warnings=warnings,
            )
            validated = validate(page)
            self.assertIsNone(validated.tables[0].cells[15].bbox)
            exported = handover.project(cfg, validated)
            self.assertEqual(exported.status, "complete")
            self.assertTrue(exported.review_required)
            self.assertIsNone(exported.tables[0].cells[15].bbox)

    def test_invalid_cells_do_not_interrupt_subsequent_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(
                input_dir=tmp,
                output_dir=str(Path(tmp) / "out"),
                visualize=False,
            )
            cfg.initialize()
            rgb = np.full((2000, 1511, 3), 255, np.uint8)
            lines = [
                make_line("l1", (280, 350, 420, 370), "Table 1 cell"),
                make_line("l2", (1188, 1470, 1198, 1473), "Table 6 tail"),
                make_line("l3", (280, 1500, 450, 1525), "Table 7 cell"),
                make_line("l4", (900, 1670, 1150, 1700), "Table 8 cell"),
            ]
            page = Page(
                page_id="p_7f49d2f71bdaa92d7370",
                filename="scan_071.jpg",
                width=1511,
                height=2000,
                status="complete",
                blank="nonblank",
                lines=lines,
                tables=[
                    Table(
                        id="t1",
                        bbox=(271, 340, 1392, 445),
                        method="aligned columns + spatial",
                        cells=[],
                    ),
                    Table(
                        id="t6",
                        bbox=SCAN_071_T6_BBOX,
                        method="aligned columns + spatial",
                        cells=[],
                    ),
                    Table(
                        id="t7",
                        bbox=(267, 1485, 1426, 1562),
                        method="aligned columns + spatial",
                        cells=[],
                    ),
                    Table(
                        id="t8",
                        bbox=(269, 1649, 1414, 1743),
                        method="aligned columns + spatial",
                        cells=[],
                    ),
                ],
            )
            mock_payloads = {
                "t1": {
                    "res": {
                        "structure": ["<tr>", "<td></td>", "<td></td>", "</tr>"],
                        "bbox": [[0, 0, 300, 50], [300, 0, 600, 50]],
                        "structure_score": 0.98,
                    }
                },
                "t6": SCAN_071_T6_RAW,
                "t7": {
                    "res": {
                        "structure": [
                            "<tr>",
                            "<td></td>",
                            "<td></td>",
                            "<td></td>",
                            "<td></td>",
                            "</tr>",
                        ],
                        # Mix zero-area, NaN, inverted recoverable, and valid cells.
                        "bbox": [
                            [10, 10, 10, 40],
                            [0, math.nan, 100, 40],
                            [250, 55, 5, 10],
                            [5, 10, 250, 55],
                        ],
                        "structure_score": 0.91,
                    }
                },
                "t8": {
                    "res": {
                        "structure": ["<tr>", "<td></td>", "<td></td>", "</tr>"],
                        "bbox": [[0, 0, 400, 70], [600, 10, 950, 75]],
                        "structure_score": 0.96,
                    }
                },
            }

            class StubEngine:
                def __init__(self, c):
                    self.c = c

                def predict(self, key, arr, p, tag):
                    self.last_key = key
                    return mock_payloads[tag]

            do_stage("structure", page, rgb, cfg, StubEngine(cfg))
            validated = validate(page)

            # Every table t1, t6, t7, t8 completed SLANet_plus structure extraction.
            self.assertEqual(
                [t.method for t in validated.tables],
                ["aligned columns + SLANet_plus"] * 4,
            )
            self.assertEqual(validated.tables[0].cells[0].text, "Table 1 cell")
            self.assertIsNone(validated.tables[1].cells[15].bbox)
            self.assertEqual(validated.tables[1].cells[18].text, "Table 6 tail")

            # t7 retained null for zero-area & NaN, normalized inverted cell[2], and matched l3.
            self.assertIsNone(validated.tables[2].cells[0].bbox)
            self.assertIsNone(validated.tables[2].cells[1].bbox)
            self.assertEqual(validated.tables[2].cells[2].bbox, (272, 1495, 517, 1540))
            self.assertTrue(validated.tables[2].review)
            self.assertIn("Table 7 cell", [c.text for c in validated.tables[2].cells])

            # t8 after t6 and t7 completed cleanly and matched l4.
            self.assertEqual(validated.tables[3].cells[1].text, "Table 8 cell")
            self.assertEqual(len(validated.warnings), 4)

    def test_all_null_cell_bboxes_and_layout_line_sanitization(self):
        # All cells unrecoverable -> logical grid preserved, line assignment safely skipped.
        warnings = []
        cells = text.structure(
            {
                "structure": ["<tr>", "<td></td>", '<td colspan="2"></td>', "</tr>"],
                "bbox": [[0, 90, 50, 110], "malformed"],
            },
            (10, 10, 100, 60),
            [make_line("l1", (15, 15, 45, 30), "orphan")],
            warnings=warnings,
            table_id="t_empty",
        )
        self.assertEqual(len(cells), 2)
        self.assertTrue(all(c.bbox is None for c in cells))
        self.assertEqual((cells[1].column, cells[1].colspan), (1, 2))
        self.assertEqual(len(warnings), 2)

        # Layout sanitization: inverted recovered with warning+review; zero-area & NaN rejected.
        p = Page(page_id="p", filename="p.png", width=200, height=150)
        regions = parse_layout(
            {
                "boxes": [
                    {"label": "text", "coordinate": [120, 80, 20, 10], "score": 0.95},
                    {"label": "text", "coordinate": [40.5, 10, 40.5, 80], "score": 0.95},
                    {"label": "text", "coordinate": [0, 0, math.nan, 50], "score": 0.95},
                ]
            },
            p,
        )
        self.assertEqual(len(regions), 1)
        self.assertEqual(regions[0].bbox, (20, 10, 120, 80))
        self.assertTrue(regions[0].review)
        self.assertEqual(len(p.warnings), 3)

        # OCR line projection rejects fractional zero-area collinear polygons without fabricating 1px height.
        p2 = Page(page_id="p2", filename="p2.png", width=200, height=150)
        parsed = parse_lines(
            {
                "rec_polys": [
                    [[10, 30.5], [80, 30.5], [80, 30.5], [10, 30.5]],
                    [[10, 40], [80, 40], [80, 58], [10, 58]],
                ],
                "rec_texts": ["flat", "valid"],
                "rec_scores": [0.9, 0.95],
            },
            np.eye(2, 3),
            p2,
            "gray",
            Config(),
        )
        self.assertEqual([l.text for l in parsed], ["valid"])
        self.assertEqual(len(p2.warnings), 1)


if __name__ == "__main__":
    unittest.main()
