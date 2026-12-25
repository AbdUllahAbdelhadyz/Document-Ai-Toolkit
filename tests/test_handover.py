"""Offline contract tests for the data engineering export."""

import hashlib
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from src import cli
from src.handover import PACKAGE, ExtractedPage, export_existing, page_schema
from src.objects import UNAVAILABLE
from src.pipeline import export, run_pipeline
from src.schema import (
    Block,
    Cell,
    Config,
    Entry,
    Figure,
    Line,
    Link,
    Page,
    Symbol,
    Table,
    jsonl,
    load,
    records,
    save,
)


class Handover(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.c = Config(input_dir=tmp.name, output_dir=str(self.folder / "result"))
        self.c.initialize()
        self.out = self.c.root / "outputs"
        self.raw = self.out / "pages.jsonl"
        self.combined = self.out / "extracted_pages.jsonl"
        self.subset = self.out / "review_required.jsonl"

    def test_figure_descriptions_in_both_exports(self):
        box = (0, 0, 10, 10)
        figures = [
            Figure(
                id=f"f{i}",
                bbox=box,
                method="test",
                crop=f"outputs/figures/f{i}.png",
                needs_vlm=False,
            )
            for i in range(4)
        ]
        figures[0].reference = "1"
        figures[1].caption = "Fig. 2. A wheel on a stand."
        figures[2].caption = "Fig. 3"
        figures[2].reference = "3"
        figures[2].description = "  "
        figures[3].description = "An upright cylinder."
        figures[3].description_source = "generated"
        figures[3].review = False
        p = Page(
            page_id="p",
            filename="page.png",
            width=20,
            height=20,
            figures=figures,
            catalog_entries=[
                Entry(
                    id="e",
                    bbox=box,
                    text="Pump",
                    line_ids=[],
                    product_name="Pump",
                    figure_reference="1",
                )
            ],
            relationships=[
                Link(source="f0", target="e", kind="catalog", evidence="test")
            ],
        )
        jsonl(self.raw, [p.model_dump()])
        original = self.raw.read_bytes()
        export_existing(self.c)
        self.assertEqual(self.raw.read_bytes(), original)
        saved = records(self.combined)[0]
        export([p], self.c, 0, 0, Mock(cost={}))
        self.assertEqual(records(self.combined)[0], saved)
        self.assertIn("f2", saved["unresolved"]["figures"])
        for path in (self.raw, self.combined):
            catalog, caption, missing, existing = records(path)[0]["figures"]
            self.assertEqual(catalog["description"], "Pump.")
            self.assertEqual(catalog["description_source"], "linked_catalog_text")
            self.assertEqual(catalog["description_entry"], "e")
            self.assertIn("printed caption", caption["description"])
            self.assertIn("wheel on a stand", caption["description"])
            self.assertEqual(missing["description"], UNAVAILABLE)
            self.assertTrue(missing["review"])
            self.assertEqual(existing["description"], "An upright cylinder.")
            self.assertFalse(existing["review"])

    def test_pipeline_and_status_counts(self):
        Image.new("RGB", (40, 30), "white").save(self.folder / "white.png")
        with patch(
            "src.pipeline.Engines.predict", side_effect=AssertionError
        ) as predict:
            blank = run_pipeline(self.c)[0]
            predict.assert_not_called()
        self.assertFalse(records(self.subset))
        self.assertFalse(records(self.out / "finetuning.jsonl"))
        self.assertEqual(records(self.combined)[0]["blank"], "blank")
        failed = Page(page_id="failed", filename="bad.jpg", errors=["decode"])
        partial = blank.model_copy(
            update={
                "page_id": "partial",
                "status": "partial",
                "errors": ["timeout"],
                "blank": "candidate",
            }
        )
        jsonl(self.raw, [p.model_dump() for p in (failed, blank, partial)])
        result = export_existing(self.c)
        self.assertEqual(
            result,
            {
                "pages": 3,
                "complete": 1,
                "failed": 1,
                "partial": 1,
                "blank": 1,
                "blank_candidates": 1,
                "review_required": 2,
                "asset_issues": 1,
            },
        )
        self.assertEqual(result, load(self.out / "extraction_summary.json"))
        self.assertEqual(
            [p["page_id"] for p in records(self.subset)], ["failed", "partial"]
        )
        self.assertIsNone(records(self.subset)[0]["width"])
        jsonl(self.raw, [blank.model_dump()])
        export_existing(self.c)
        self.assertEqual(
            [p.stem for p in (self.out / "pages").glob("*.json")], [blank.page_id]
        )

    def test_full_delivery_resume_and_package_selection(self):
        for i in range(4):
            Image.new("RGB", (40 + i, 32), "white").save(self.folder / f"{i}.png")
        (self.folder / "broken.jpg").write_bytes(b"bad")
        self.c.visualize = False
        archive = self.c.root / PACKAGE
        with patch("src.pipeline.Engines.predict") as inference:
            pages = run_pipeline(self.c)
            self.assertEqual(len(pages), 5)
            rows = records(self.combined)
            self.assertEqual([r["filename"] for r in rows], [p.filename for p in pages])
            self.assertEqual(rows[-1]["status"], "failed")
            self.assertNotIn(str(self.folder), rows[-1]["errors"][0])
            with ZipFile(archive) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("README.md", z.namelist())
                self.assertNotIn("outputs/finetuning.jsonl", z.namelist())
                self.assertNotIn("config/approved.json", z.namelist())
                for r in rows:
                    self.assertIn("outputs/" + r["image"], z.namelist())
                self.assertEqual(z.read("outputs/pages.jsonl"), self.raw.read_bytes())
            self.c.mode = "sample"
            run_pipeline(self.c)
            export_existing(self.c)
            with ZipFile(archive) as z:
                self.assertIn(b"differs from current full input", z.read("README.md"))
                self.assertNotIn("outputs/" + rows[2]["image"], z.namelist())
                self.assertEqual(
                    len(z.read("outputs/extracted_pages.jsonl").splitlines()), 2
                )
            self.c.mode = "full"
            self.c.package_handover = False
            run_pipeline(self.c)
            self.assertEqual(
                load(self.c.root / "reports/processing_report.json")["resumed"], 4
            )
            self.assertFalse(archive.exists())
            self.assertEqual(len(records(self.combined)), 5)
            inference.assert_not_called()

    def test_bad_pixels_are_reported_without_altering_evidence(self):
        src = self.folder / "page.png"
        Image.new("RGB", (20, 20), "white").save(src)
        crop = self.out / "figures/f.png"
        Image.new("RGB", (10, 10), "black").save(crop)
        p = Page(
            page_id="p",
            filename=src.name,
            width=20,
            height=20,
            metadata={"sha256": hashlib.sha256(src.read_bytes()).hexdigest()},
            figures=[
                Figure(
                    id="f",
                    bbox=(0, 0, 10, 10),
                    method="test",
                    crop="outputs/figures/f.png",
                )
            ],
            errors=[
                "decode /content/drive/MyDrive/scan",
                r"failed D:\Personal Folder\scan.jpg",
            ],
        )
        jsonl(self.raw, [p.model_dump()])
        export_existing(self.c)
        row = records(self.combined)[0]
        self.assertIsNone(row["figures"][0]["crop"])
        self.assertTrue(row["unresolved"]["asset_issues"])
        self.assertEqual(row["errors"], ["decode [local path]", "failed [local path]"])
        self.assertEqual(records(self.raw)[0]["errors"], p.errors)
        with ZipFile(self.c.root / PACKAGE) as z:
            self.assertNotIn("outputs/figures/f.png", z.namelist())

    def test_order_unicode_links_and_missing_assets(self):
        file = self.folder / "ورقة.png"
        Image.new("RGB", (20, 30), "white").save(file)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        box = (0, 1, 10, 11)
        crop = self.out / "symbols/s.png"
        Image.new("RGB", (10, 10), "white").save(crop)
        p = Page(
            page_id="p",
            filename=file.name,
            width=20,
            height=30,
            status="complete",
            blank="nonblank",
            review=False,
            metadata={"sha256": digest},
            lines=[
                Line(
                    id="l",
                    bbox=box,
                    polygon=[],
                    text="ſign",
                    source="test",
                    score=None,
                    alternatives=[{"text": "sign"}],
                )
            ],
            text_blocks=[
                Block(
                    id="b0",
                    bbox=box,
                    order=None,
                    text=None,
                    normalized=None,
                    line_ids=[],
                    type="other_text",
                ),
                Block(
                    id="b2",
                    bbox=box,
                    order=2,
                    text="ſign",
                    normalized="sign",
                    line_ids=["l"],
                    type="paragraph",
                ),
                Block(
                    id="b1",
                    bbox=box,
                    order=1,
                    text=None,
                    normalized=None,
                    line_ids=[],
                    type="heading",
                ),
            ],
            tables=[
                Table(
                    id="t",
                    bbox=box,
                    method="test",
                    cells=[Cell(row=0, column=0, bbox=box, line_ids=["l"])],
                )
            ],
            symbols=[
                Symbol(
                    id="s",
                    bbox=box,
                    unicode="Ω",
                    word="ſign",
                    word_line="l",
                    method="test",
                    crop=r"outputs\symbols\s.png",
                )
            ],
            figures=[
                Figure(
                    id="f", bbox=box, method="test", crop="outputs/figures/missing.png"
                )
            ],
            relationships=[Link(source="s", target="l", kind="word", evidence="test")],
        )
        jsonl(self.raw, [p.model_dump()])
        file.write_bytes(b"changed")
        export_existing(self.c)
        row = records(self.subset)[0]
        self.assertFalse(row["review"])
        self.assertTrue(row["review_required"])
        self.assertIsNone(row["image"])
        self.assertIsNone(row["figures"][0]["crop"])
        self.assertEqual(len(row["unresolved"]["asset_issues"]), 2)
        self.assertEqual(row["unresolved"]["unordered_blocks"], ["b0"])
        self.assertEqual(row["lines"][0]["alternative_count"], 1)
        self.assertEqual([b["id"] for b in row["text_blocks"]], ["b1", "b2", "b0"])
        self.assertEqual(row["text_blocks"][1]["normalized"], "sign")
        self.assertEqual(row["symbols"][0]["crop"], "symbols/s.png")
        self.assertEqual(row["symbols"][0]["word"], "ſign")
        self.assertIn("Ω".encode(), self.combined.read_bytes())
        for field in ["tables", "relationships", "filename"]:
            self.assertEqual(row[field], p.model_dump(mode="json")[field])

    def test_reject_invalid_evidence_before_replacing_export(self):
        p = Page(page_id="p", filename="a.png").model_dump()
        jsonl(self.raw, [p])
        export_existing(self.c)
        previous = self.combined.read_bytes()
        for bad in (
            [p, p],
            [dict(p, page_id="../escape")],
            [dict(p, status="unknown")],
        ):
            jsonl(self.raw, bad)
            with self.assertRaises(ValueError):
                export_existing(self.c)
            self.assertEqual(self.combined.read_bytes(), previous)

    @unittest.skipUnless(
        Path("development_quality/outputs/pages.jsonl").exists(),
        "Local processed pages required",
    )
    def test_two_saved_pages_and_export_only_cli(self):
        source = Path("development_quality/outputs")
        shutil.copyfile(source / "pages.jsonl", self.raw)
        original = records(self.raw)
        self.assertEqual(len(original), 2)
        for p in original:
            path = Path("data_sample") / p["filename"]
            if not path.exists():
                path = source / "originals" / (p["metadata"]["sha256"] + ".jpg")
            shutil.copyfile(path, self.folder / p["filename"])
            for obj in p["figures"] + p["symbols"]:
                shutil.copyfile(source.parent / obj["crop"], self.c.root / obj["crop"])
        approvals = self.c.root / "config/approved.json"
        training = self.out / "finetuning.jsonl"
        save(approvals, {"unrelated": "sentinel"})
        jsonl(training, [{"sentinel": True}])
        run = self.c.root / "config/run.json"
        saved = {
            path: path.read_bytes() for path in [self.raw, approvals, training, run]
        }
        with (
            patch.object(
                sys, "argv", ["src.cli", "--config", str(run), "--command", "export"]
            ),
            patch.object(cli, "run_pipeline") as inference,
            patch.object(cli, "verify") as probe,
        ):
            cli.main()
            inference.assert_not_called()
            probe.assert_not_called()
        self.assertEqual(saved, {path: path.read_bytes() for path in saved})
        rows = records(self.combined)
        self.assertEqual(len(rows), 2)
        self.assertEqual(records(self.subset), rows)
        self.assertEqual(load(self.out / "extracted_page.schema.json"), page_schema())
        for raw, row in zip(original, rows, strict=True):
            ExtractedPage.model_validate(row)
            self.assertEqual(row, load(self.out / "pages" / (row["page_id"] + ".json")))
            for key in (
                "filename",
                "width",
                "height",
                "printed_page_number",
                "status",
                "blank",
                "text_blocks",
                "tables",
                "price_lists",
                "catalog_entries",
                "relationships",
            ):
                self.assertEqual(raw[key], row[key])
            self.assertEqual(
                [e["line"]["id"] for e in raw["excluded_ocr"]],
                [e["id"] for e in row["excluded_ocr"]],
            )
            image = self.out / row["image"]
            self.assertEqual(
                hashlib.sha256(image.read_bytes()).hexdigest(),
                raw["metadata"]["sha256"],
            )
            with Image.open(image) as scan:
                self.assertEqual(scan.size, (row["width"], row["height"]))
                for obj in row["figures"] + row["symbols"]:
                    with Image.open(self.out / obj["crop"]) as crop:
                        self.assertEqual(crop.size, scan.crop(obj["bbox"]).size)
                        self.assertEqual(
                            crop.tobytes(), scan.crop(obj["bbox"]).tobytes()
                        )
        # Rebuilding from a relocated package can reuse verified originals.
        self.c.input_dir = str(self.folder / "absent")
        self.assertEqual(export_existing(self.c)["asset_issues"], 0)
        self.assertEqual(rows, records(self.combined))
