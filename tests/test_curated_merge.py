"""Unit tests for curated dataset recovery merge and figure rejection preservation."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from scripts.merge_curated_recovery import merge_curated_workspace
from src import handover
from src.schema import Cell, Config, Figure, Line, Link, Page, Table, jsonl, records, save


def _make_scan(path: Path, color=(245, 244, 240)) -> str:
    img = Image.new("RGB", (200, 200), color)
    # Draw two distinct blocks so figure crops have distinct SHA-256 digests.
    for x in range(20, 70):
        for y in range(20, 70):
            img.putpixel((x, y), (20, 20, 20))
    for x in range(110, 170):
        for y in range(110, 170):
            img.putpixel((x, y), (90, 40, 20))
    img.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CuratedMergeTests(unittest.TestCase):
    def test_merge_preserves_rejections_even_with_renumbered_figure_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "scans"
            in_dir.mkdir()
            sha1 = _make_scan(in_dir / "page1.png")
            sha2 = _make_scan(in_dir / "page2.png", (235, 235, 235))

            base = root / "base_ws"
            cfg = Config(input_dir=str(in_dir), output_dir=str(base), visualize=False)
            cfg.initialize()
            (base / "outputs/originals").mkdir(parents=True, exist_ok=True)
            (base / "outputs/originals" / f"{sha1}.png").write_bytes((in_dir / "page1.png").read_bytes())
            (base / "outputs/originals" / f"{sha2}.png").write_bytes((in_dir / "page2.png").read_bytes())

            # Page 1 is already complete with 1 retained figure.
            img1 = Image.open(in_dir / "page1.png")
            img1.crop((20, 20, 70, 70)).save(base / "outputs/figures/p1_f1.png", format="PNG")
            p1 = Page(
                page_id="p1",
                filename="page1.png",
                width=200,
                height=200,
                status="complete",
                blank="nonblank",
                metadata={"sha256": sha1, "path": str(in_dir / "page1.png")},
                lines=[Line(id="l1", bbox=(10, 10, 80, 18), polygon=[], text="Hello", score=0.95, source="gray")],
                figures=[
                    Figure(
                        id="f1",
                        bbox=(20, 20, 70, 70),
                        crop="outputs/figures/p1_f1.png",
                        method="connected ink",
                        description="Figure description unavailable. Manual review required.",
                    )
                ],
            )

            # Page 2 in pre-cleanup backup had 2 figures (f1 kept, f2 rejected), and status="partial".
            img2 = Image.open(in_dir / "page2.png")
            keep_crop = img2.crop((20, 20, 70, 70))
            rej_crop = img2.crop((110, 110, 170, 170))
            keep_crop.save(base / "outputs/figures/p2_f1.png", format="PNG")

            bak_dir = base / "figure_cleanup_backup_test"
            (bak_dir / "figures").mkdir(parents=True)
            rej_crop.save(bak_dir / "figures/p2_f2.png", format="PNG")

            p2_pre_cleanup = Page(
                page_id="p2",
                filename="page2.png",
                width=200,
                height=200,
                status="partial",
                blank="nonblank",
                errors=["structure: ValueError: Invalid XYXY box"],
                metadata={"sha256": sha2, "path": str(in_dir / "page2.png")},
                lines=[Line(id="l1", bbox=(10, 180, 90, 195), polygon=[], text="1", score=0.9, source="gray")],
                figures=[
                    Figure(
                        id="f1",
                        bbox=(20, 20, 70, 70),
                        crop="outputs/figures/p2_f1.png",
                        method="connected ink",
                        description="Figure description unavailable. Manual review required.",
                    ),
                    Figure(
                        id="f2",
                        bbox=(110, 110, 170, 170),
                        crop="outputs/figures/p2_f2.png",
                        method="connected ink",
                        reference="1",
                        reference_line="l1",
                        description="Figure description unavailable. Manual review required.",
                    ),
                ],
                relationships=[Link(source="f2", target="l1", kind="printed_reference", evidence="near drawing edge")],
            )
            jsonl(bak_dir / "pages.jsonl", [p1.model_dump(), p2_pre_cleanup.model_dump()])

            p2_curated = p2_pre_cleanup.model_copy(
                update={"figures": [p2_pre_cleanup.figures[0]], "relationships": []}
            )
            jsonl(base / "outputs/pages.jsonl", [p1.model_dump(), p2_curated.model_dump()])
            save(base / "checkpoints/p1.json", p1.model_dump())
            # Simulate stale pre-cleanup checkpoint in base workspace (like the real 300-page output).
            save(base / "checkpoints/p2.json", p2_pre_cleanup.model_dump())
            handover.write_handover(cfg, [p1, p2_curated])

            # Isolated recovery workspace for p2: status="complete", AND figure IDs intentionally swapped!
            # Rejected figure (110,110,170,170) is now named "f1" and kept figure (20,20,70,70) is named "f2"!
            rec = root / "rec_ws"
            rec_cfg = Config(input_dir=str(in_dir), output_dir=str(rec), visualize=False)
            rec_cfg.initialize()
            rej_crop.save(rec / "outputs/figures/p2_f1.png", format="PNG")
            keep_crop.save(rec / "outputs/figures/p2_f2.png", format="PNG")
            p2_recovered = Page(
                page_id="p2",
                filename="page2.png",
                width=200,
                height=200,
                status="complete",
                blank="nonblank",
                warnings=["t1: cell (1,0) index 1 bbox set to null (out-of-bounds bounding box)"],
                metadata={
                    "sha256": sha2,
                    "path": str(in_dir / "page2.png"),
                    "refined_regions": [{"layout_id": "r1", "text_ids": [], "figure_ids": ["f1", "f2"], "entry_ids": []}],
                },
                lines=[Line(id="l1", bbox=(10, 180, 90, 195), polygon=[], text="1", score=0.9, source="gray")],
                tables=[
                    Table(
                        id="t1",
                        bbox=(10, 80, 100, 105),
                        method="aligned columns + SLANet_plus",
                        cells=[
                            Cell(row=0, column=0, bbox=(10, 80, 95, 100)),
                            Cell(row=1, column=0, bbox=None),
                        ],
                    )
                ],
                figures=[
                    Figure(
                        id="f1",
                        bbox=(110, 110, 170, 170),
                        crop="outputs/figures/p2_f1.png",
                        method="connected ink",
                        reference="1",
                        reference_line="l1",
                        description="Figure description unavailable. Manual review required.",
                    ),
                    Figure(
                        id="f2",
                        bbox=(20, 20, 70, 70),
                        crop="outputs/figures/p2_f2.png",
                        method="connected ink",
                        description="Figure description unavailable. Manual review required.",
                    ),
                ],
                relationships=[Link(source="f1", target="l1", kind="printed_reference", evidence="near drawing edge")],
            )
            jsonl(rec / "outputs/pages.jsonl", [p2_recovered.model_dump()])

            target = root / "corrected_ws"
            manifest = merge_curated_workspace(base, rec, target)
            v = manifest["verification"]
            self.assertEqual(v["pages"], 2)
            self.assertEqual(v["complete"], 2)
            self.assertEqual(v["partial"], 0)
            self.assertEqual(v["failed"], 0)
            self.assertEqual(v["asset_issues"], 0)
            self.assertEqual(v["retained_figures"], 2)
            self.assertEqual(v["untouched_pages_byte_identical"], 1)

            # Verify base workspace remained untouched (still 1 complete, 1 partial).
            base_summary = records(base / "outputs/pages.jsonl")
            self.assertEqual(base_summary[1]["status"], "partial")

            # Verify rejected figure (now named f1 in recovery!) was removed by crop/bbox correspondence,
            # while kept figure (now named f2 in recovery!) was preserved, including inside handover ZIP.
            merged_p2 = records(target / "outputs/pages.jsonl")[1]
            self.assertEqual(len(merged_p2["figures"]), 1)
            self.assertEqual(merged_p2["figures"][0]["bbox"], [20, 20, 70, 70])
            self.assertEqual(merged_p2["relationships"], [])
            self.assertEqual(merged_p2["metadata"]["refined_regions"][0]["figure_ids"], ["f2"])
            with ZipFile(target / "DATA_ENGINEERING_HANDOVER.zip") as zf:
                self.assertIsNone(zf.testzip())
                fig_files = [n for n in zf.namelist() if n.startswith("outputs/figures/")]
                self.assertEqual(len(fig_files), 2)


if __name__ == "__main__":
    unittest.main()
