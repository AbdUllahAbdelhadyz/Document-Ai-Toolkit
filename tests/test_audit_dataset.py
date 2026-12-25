"""Unit tests for the read-only dataset quality auditor (scripts/audit_dataset.py)."""

import hashlib
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from scripts.audit_dataset import format_audit_markdown, run_full_audit
from src import handover
from src.schema import Config, Figure, Line, Page, jsonl, save


class DatasetAuditTests(unittest.TestCase):
    def test_read_only_audit_verifies_assets_curation_and_does_not_mutate_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_dir = root / "scans"
            in_dir.mkdir()
            img = Image.new("RGB", (160, 120), (245, 245, 245))
            for x in range(20, 60):
                for y in range(20, 60):
                    img.putpixel((x, y), (25, 25, 25))
            scan = in_dir / "doc.png"
            img.save(scan, format="PNG")
            sha = hashlib.sha256(scan.read_bytes()).hexdigest()

            ws = root / "ws"
            cfg = Config(input_dir=str(in_dir), output_dir=str(ws), visualize=False)
            cfg.initialize()
            (ws / "outputs/originals").mkdir(parents=True, exist_ok=True)
            (ws / "outputs/originals" / f"{sha}.png").write_bytes(scan.read_bytes())
            img.crop((20, 20, 60, 60)).save(ws / "outputs/figures/p1_f1.png", format="PNG")

            page = Page(
                page_id="p1",
                filename="doc.png",
                width=160,
                height=120,
                status="complete",
                blank="nonblank",
                seconds=12.5,
                metadata={"sha256": sha, "path": str(scan), "peak_rss_mib": 512.0},
                lines=[Line(id="l1", bbox=(15, 70, 120, 88), polygon=[], text="Sample line", score=0.94, source="gray")],
                figures=[
                    Figure(
                        id="f1",
                        bbox=(20, 20, 60, 60),
                        crop="outputs/figures/p1_f1.png",
                        method="connected ink",
                        description="Figure description unavailable. Manual review required.",
                    )
                ],
            )
            jsonl(ws / "outputs/pages.jsonl", [page.model_dump()])
            save(ws / "checkpoints/p1.json", page.model_dump())
            save(ws / "config/approved.json", {})
            jsonl(ws / "outputs/finetuning.jsonl", [])
            jsonl(ws / "reports/excluded.jsonl", [{"page_id": "p1", "reasons": ["target not reviewed and approved"]}])
            jsonl(ws / "outputs/review_queue/index.jsonl", [{"page_id": "p1", "target_hash": "x"}])
            save(ws / "reports/processing_report.json", {"pages": 1, "complete": 1, "current_run_seconds": 12.5})
            handover.write_handover(cfg, [page])

            # Snapshot before audit to assert strictly read-only behavior.
            before = {
                p.relative_to(ws).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in ws.rglob("*")
                if p.is_file()
            }

            report = run_full_audit(ws, None, verify_crop_pixels=True)
            after = {
                p.relative_to(ws).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in ws.rglob("*")
                if p.is_file()
            }
            self.assertEqual(before, after)

            ca = report["corrected_workspace_audit"]
            self.assertEqual(ca["page_counts"]["complete"], 1)
            self.assertEqual(ca["assets_and_curation"]["broken_asset_references"], [])
            self.assertTrue(ca["schema_and_consistency"]["handover_zip"]["synchronized_with_outputs"])
            self.assertTrue(ca["finetuning_gate"]["consistent_with_approval_gate"])
            md_txt = format_audit_markdown(report)
            self.assertIn("Operational Validity vs. Extraction Accuracy", md_txt)


if __name__ == "__main__":
    unittest.main()
