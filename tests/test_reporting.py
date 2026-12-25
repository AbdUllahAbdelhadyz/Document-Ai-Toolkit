"""Additional checks for scored annotations, exports and run isolation."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.engines import parse_layout
from src.evaluation import Annotation, Truth, evaluate
from src.imaging import iou
from src.pipeline import attempt, target
from src.schema import Block, Config, Figure, Line, Link, Page, jsonl, records


class Reporting(unittest.TestCase):
    def test_ten_reviewed_fixtures(self):
        with tempfile.TemporaryDirectory() as d:
            c = Config(output_dir=d, mode="full")
            c.initialize()
            pages = []
            truth = []
            for n in range(10):
                key = "synthetic-" + str(n)
                a = (0, 0, 60, 30)
                b = (0, 30, 60, 60)
                f = Figure(
                    id="f1",
                    bbox=a,
                    method="test",
                    crop="a.png",
                    reference="2",
                    description="unprinted",
                    description_source="generated",
                )
                line = Line(
                    id="l1", bbox=b, source="test", polygon=[], text="2", score=None
                )
                t = Block(
                    id="b1",
                    bbox=b,
                    type="caption",
                    order=1,
                    text="2",
                    normalized="2",
                    line_ids=["l1"],
                )
                p = Page(
                    page_id=key,
                    filename=key + ".png",
                    width=80,
                    height=80,
                    metadata={"sha256": key},
                    figures=[f],
                    lines=[line],
                    text_blocks=[t],
                    status="complete",
                    relationships=[
                        Link(
                            source="f1",
                            target="l1",
                            kind="printed_reference",
                            evidence="test",
                        )
                    ],
                )
                self.assertNotIn("unprinted", str(target(p)))
                pages.append(p.model_dump())
                gt = Truth(
                    page_id=key,
                    filename=p.filename,
                    sha256=key,
                    reviewed=True,
                    text="2",
                    figures=[Annotation(id="F", bbox=a, reference="2")],
                    lines=[Annotation(id="L", bbox=b)],
                    relationships=[("F", "printed_reference", "L")],
                )
                truth.append(gt.model_dump())
            jsonl(c.root / "outputs/pages.jsonl", pages)
            jsonl(c.root / "evaluation/ground_truth.jsonl", truth)
            report = evaluate(c)
            self.assertEqual(report["reviewed"], 10)
            self.assertEqual(
                report["manual_metrics"]["relationship_recall"]["numerator"], 10
            )
            self.assertEqual(report["manual_metrics"]["WER"]["numerator"], 0)
            self.assertEqual(
                len(records(c.root / "evaluation/ground_truth_template.jsonl")), 10
            )
            with (c.root / "outputs/pages.jsonl").open("a") as f:
                f.write("malformed\n")
            self.assertAlmostEqual(evaluate(c)["automated"]["schema_validity"], 10 / 11)

    def test_bounded_retry(self):
        with patch("time.sleep") as sleep:
            with patch(
                "builtins.input",
                side_effect=[RuntimeError("429"), RuntimeError("429"), "ready"],
            ) as op:
                self.assertEqual(attempt(op, Config(max_retries=2), "test"), "ready")
                self.assertEqual(op.call_count, 3)
                self.assertEqual([x.args[0] for x in sleep.call_args_list], [5, 10])

    def test_rejected_outside_native_box(self):
        p = Page(page_id="p", filename="p.png", width=200, height=200)
        regions = parse_layout(
            {"boxes": [dict(label="text", coordinate=[300, 300, 500, 500])]}, p
        )
        self.assertFalse(regions)
        self.assertTrue(p.warnings)
        self.assertEqual(iou((10, 10, 20, 20), (20, 20, 30, 30)), 0)

    def test_resolved_constraints(self):
        for tag in ["cpu", "cuda"]:
            versions = Path(f"config/linux-{tag}.txt").read_text().splitlines()
            for line in Path("requirements.txt").read_text().splitlines():
                if line and not line.startswith("#"):
                    self.assertIn(line.replace("[ocr]", ""), versions)
