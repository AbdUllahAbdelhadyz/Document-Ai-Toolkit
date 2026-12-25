"""Non-destructive merge of isolated page recoveries into a curated workspace.

Preserves the immutable source workspace and backups, applies multi-evidence
figure rejection correspondence (page identity, source SHA-256, crop SHA-256,
and bounding-box IoU rather than figure ID alone), synchronizes checkpoints,
exports, summaries, and handover ZIP, and verifies the resulting dataset.
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from jsonschema import Draft202012Validator

from src import imaging as im
from src.evaluation import evaluate
from src.handover import PACKAGE, ExtractedPage
from src.pipeline import export as pipeline_export
from src.schema import Config, Page, atomic, load, records, save, validate


def sha256_file(path: Path) -> str:
    return im.checksum(path)


def discover_backup_dir(base: Path, explicit: str | None = None) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise FileNotFoundError(f"Backup directory not found: {p}")
        return p
    backups = sorted(base.glob("figure_cleanup_backup_*"))
    return backups[-1] if backups else None


def build_rejection_ledger(base: Path, backup_dir: Path | None) -> list[dict]:
    """Build multi-evidence rejection records from pre-cleanup backup and not_figures."""
    cur_pages = {p["page_id"]: p for p in records(base / "outputs/pages.jsonl")}
    ledger = []
    seen_keys = set()

    if backup_dir and (backup_dir / "pages.jsonl").is_file():
        bak_pages = {
            p["page_id"]: p for p in records(backup_dir / "pages.jsonl")
        }
        for pid, bp in bak_pages.items():
            cp = cur_pages.get(pid)
            if cp is None:
                continue
            retained_crops = {Path(f["crop"]).name for f in cp["figures"]}
            retained_boxes = [tuple(f["bbox"]) for f in cp["figures"]]
            for bf in bp["figures"]:
                crop_name = Path(bf["crop"]).name
                bbox = tuple(bf["bbox"])
                if crop_name in retained_crops or any(
                    im.iou(bbox, rb) >= 0.99 for rb in retained_boxes
                ):
                    continue
                bak_png = backup_dir / "figures" / crop_name
                if not bak_png.is_file():
                    alt_png = base / "outputs/not_figures" / crop_name
                    bak_png = alt_png if alt_png.is_file() else bak_png
                crop_sha = sha256_file(bak_png) if bak_png.is_file() else None
                crop_bytes = bak_png.stat().st_size if bak_png.is_file() else None
                key = (pid, bbox, crop_sha or crop_name)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                ledger.append(
                    {
                        "page_id": pid,
                        "filename": bp["filename"],
                        "page_sha256": bp["metadata"].get("sha256"),
                        "figure_id": bf["id"],
                        "bbox": list(bbox),
                        "crop_name": crop_name,
                        "crop_sha256": crop_sha,
                        "crop_bytes": crop_bytes,
                    }
                )

    not_fig_dir = base / "outputs/not_figures"
    if not_fig_dir.is_dir():
        known_shas = {r["crop_sha256"] for r in ledger if r["crop_sha256"]}
        for png in sorted(not_fig_dir.glob("*.png")):
            sha = sha256_file(png)
            if sha in known_shas:
                continue
            stem = png.stem
            pid = stem.rsplit("_", 1)[0] if "_f" in stem else ""
            fid = stem.rsplit("_", 1)[1] if "_f" in stem else ""
            cp = cur_pages.get(pid, {})
            ledger.append(
                {
                    "page_id": pid,
                    "filename": cp.get("filename"),
                    "page_sha256": cp.get("metadata", {}).get("sha256"),
                    "figure_id": fid,
                    "bbox": None,
                    "crop_name": png.name,
                    "crop_sha256": sha,
                    "crop_bytes": png.stat().st_size,
                }
            )
            known_shas.add(sha)

    return ledger


def figure_matches_rejection(
    page: Page, fig, crop_sha: str | None, entry: dict, iou_threshold: float = 0.90
) -> bool:
    """Establish correspondence using page identity, source hash, crop bytes, and bbox."""
    if entry["page_id"] and entry["page_id"] != page.page_id:
        return False
    if entry["filename"] and entry["filename"] != page.filename:
        return False
    page_sha = page.metadata.get("sha256")
    if entry["page_sha256"] and page_sha and entry["page_sha256"] != page_sha:
        return False

    if crop_sha and entry["crop_sha256"] and crop_sha == entry["crop_sha256"]:
        return True
    if entry["bbox"] is not None:
        eb = tuple(entry["bbox"])
        if tuple(fig.bbox) == eb or im.iou(tuple(fig.bbox), eb) >= iou_threshold:
            return True
    return False


def apply_curation_to_page(
    page: Page, workspace_root: Path, ledger: list[dict]
) -> tuple[Page, list[dict]]:
    """Filter rejected figures and dependent links/metadata without relying solely on ID."""
    draft = page.model_copy(deep=True)
    removed_ids = set()
    matched_entries = []

    for fig in draft.figures:
        crop_path = workspace_root / fig.crop
        crop_sha = sha256_file(crop_path) if crop_path.is_file() else None
        for entry in ledger:
            if figure_matches_rejection(draft, fig, crop_sha, entry):
                removed_ids.add(fig.id)
                matched_entries.append(
                    {
                        "removed_figure_id": fig.id,
                        "removed_bbox": list(fig.bbox),
                        "removed_crop_sha256": crop_sha,
                        "ledger_entry": entry,
                    }
                )
                break

    if removed_ids:
        draft.figures = [f for f in draft.figures if f.id not in removed_ids]
        draft.relationships = [
            rel
            for rel in draft.relationships
            if rel.source not in removed_ids and rel.target not in removed_ids
        ]
        draft.warnings = [
            w
            for w in draft.warnings
            if not any(w.startswith(fid + " ") for fid in removed_ids)
        ]
        for reg in draft.metadata.get("refined_regions", []):
            if "figure_ids" in reg:
                reg["figure_ids"] = [
                    fid for fid in reg["figure_ids"] if fid not in removed_ids
                ]

    return validate(draft), matched_entries


def copy_workspace_skeleton(base: Path, target: Path) -> None:
    """Copy base workspace into separate target workspace without modifying base."""
    target.mkdir(parents=True, exist_ok=True)
    small_dirs = ("config", "logs", "reports", "evaluation", "cache", "checkpoints")
    for name in small_dirs:
        src = base / name
        if src.is_dir():
            shutil.copytree(src, target / name, dirs_exist_ok=True)

    src_out = base / "outputs"
    dst_out = target / "outputs"
    dst_out.mkdir(parents=True, exist_ok=True)
    skip_out_dirs = {
        p.name
        for p in src_out.iterdir()
        if p.is_dir()
        and (p.name.startswith("figure_cleanup_") or p.name == "not_figures")
    }

    # Use robocopy on Windows for fast multithreaded directory copy when large,
    # falling back to shutil for small test fixtures or non-Windows platforms.
    total_files = sum(1 for _ in src_out.iterdir())
    robocopy = shutil.which("robocopy")
    if robocopy and total_files >= 5:
        cmd = [
            robocopy,
            str(src_out),
            str(dst_out),
            "/E",
            "/MT:8",
            "/NFL",
            "/NDL",
            "/NJH",
            "/NJS",
            "/NP",
        ]
        if skip_out_dirs:
            cmd.extend(["/XD", *[str(src_out / d) for d in sorted(skip_out_dirs)]])
        res = subprocess.run(cmd, check=False)
        if res.returncode >= 8:
            raise RuntimeError(f"robocopy failed with exit code {res.returncode}")
    else:
        for item in src_out.iterdir():
            if item.name in skip_out_dirs:
                continue
            dest = dst_out / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)


def merge_curated_workspace(
    base_dir: Path,
    recovery_dir: Path,
    target_dir: Path,
    backup_dir: Path | None = None,
) -> dict:
    base = base_dir.resolve()
    rec = recovery_dir.resolve()
    target = target_dir.resolve()
    if target in (base, rec) or target.is_relative_to(base) or base.is_relative_to(target):
        raise ValueError("Target workspace must be completely separate from base and recovery workspaces")
    if not (base / "outputs/pages.jsonl").is_file():
        raise FileNotFoundError(f"Missing outputs/pages.jsonl in {base}")
    if not (rec / "outputs/pages.jsonl").is_file():
        raise FileNotFoundError(f"Missing outputs/pages.jsonl in {rec}")

    backup = discover_backup_dir(base, str(backup_dir) if backup_dir else None)
    ledger = build_rejection_ledger(base, backup)

    copy_workspace_skeleton(base, target)

    # Load base curated records and recovered records.
    base_raw_rows = records(base / "outputs/pages.jsonl")
    base_pages = [Page.model_validate(r) for r in base_raw_rows]
    rec_pages = {
        p.page_id: p
        for p in (Page.model_validate(r) for r in records(rec / "outputs/pages.jsonl"))
    }
    if not set(rec_pages).issubset({p.page_id for p in base_pages}):
        unknown = sorted(set(rec_pages) - {p.page_id for p in base_pages})
        raise ValueError(f"Recovery contains page_ids absent from base dataset: {unknown}")

    raw_cfg = load(base / "config/run.json") if (base / "config/run.json").is_file() else {}
    raw_cfg["output_dir"] = str(target)
    cfg = Config.model_validate(raw_cfg)
    save(target / "config/run.json", cfg.model_dump())

    merged_pages: list[Page] = []
    curation_actions = {}
    for bp in base_pages:
        if bp.page_id not in rec_pages:
            merged_pages.append(bp)
            continue

        rp = rec_pages[bp.page_id]
        if rp.metadata.get("sha256") != bp.metadata.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for {bp.page_id} ({bp.filename})")

        curated_rp, matched = apply_curation_to_page(rp, rec, ledger)
        curation_actions[bp.page_id] = matched

        # Copy updated per-page evidence assets (tables, ocr, layout, preprocessed).
        for sub in ("tables", "ocr", "layout", "preprocessed"):
            dst_sub = target / "outputs" / sub
            dst_sub.mkdir(parents=True, exist_ok=True)
            for old_f in dst_sub.glob(f"{bp.page_id}_*"):
                old_f.unlink()
            src_sub = rec / "outputs" / sub
            if src_sub.is_dir():
                for new_f in src_sub.glob(f"{bp.page_id}_*"):
                    shutil.copy2(new_f, dst_sub / new_f.name)

        # Synchronize figure and symbol crops for this page (never copy rejected figure crops).
        for sub, items in (("figures", curated_rp.figures), ("symbols", curated_rp.symbols)):
            dst_sub = target / "outputs" / sub
            dst_sub.mkdir(parents=True, exist_ok=True)
            for old_f in dst_sub.glob(f"{bp.page_id}_*.png"):
                old_f.unlink()
            for obj in items:
                src_crop = rec / obj.crop
                if src_crop.is_file():
                    shutil.copy2(src_crop, target / obj.crop)

        # Re-render visualization overlays against the curated page so rejected figures do not appear.
        sha = curated_rp.metadata.get("sha256")
        suffix = Path(curated_rp.filename).suffix.lower()
        orig_img = target / "outputs/originals" / f"{sha}{suffix}"
        if not orig_img.is_file() and (rec / "outputs/originals" / f"{sha}{suffix}").is_file():
            (target / "outputs/originals").mkdir(parents=True, exist_ok=True)
            shutil.copy2(rec / "outputs/originals" / f"{sha}{suffix}", orig_img)
        if cfg.visualize and orig_img.is_file():
            for old_v in (target / "outputs/visualizations").glob(f"{bp.page_id}_*.png"):
                old_v.unlink()
            rgb = im.read(orig_img)
            im.render(rgb, curated_rp, cfg)

        merged_pages.append(curated_rp)

    # Ensure only retained, non-rejected figure crops remain on disk in target workspace.
    retained_crop_names = {Path(f.crop).name for p in merged_pages for f in p.figures}
    rejected_shas = {r["crop_sha256"] for r in ledger if r["crop_sha256"]}
    fig_dir = target / "outputs/figures"
    if fig_dir.is_dir():
        for png in list(fig_dir.glob("*.png")):
            if png.name not in retained_crop_names or sha256_file(png) in rejected_shas:
                png.unlink()

    # Synchronize all checkpoints with the curated merged Page models so resume cannot resurrect rejected figures.
    ckpt_dir = target / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for p in merged_pages:
        save(ckpt_dir / f"{p.page_id}.json", p.model_dump())

    # Preserve original wall time and initialization benchmark cost while refreshing all exports and handover ZIP.
    prev_proc = (
        load(base / "reports/processing_report.json")
        if (base / "reports/processing_report.json").is_file()
        else {}
    )
    prev_bench = (
        load(base / "reports/model_benchmark.json")
        if (base / "reports/model_benchmark.json").is_file()
        else {}
    )
    wall = float(prev_proc.get("current_run_seconds", sum(p.seconds for p in merged_pages)))
    eng_stub = SimpleNamespace(cost=prev_bench.get("initialization_seconds", {}))

    pipeline_export(merged_pages, cfg, skipped=len(merged_pages) - len(rec_pages), wall=wall, eng=eng_stub)
    eval_report = evaluate(cfg, merged_pages)
    notes_src = Path(__file__).resolve().parent.parent / "NOTES.md"
    if notes_src.is_file():
        from src.schema import encode

        details = encode(load(target / "reports/processing_report.json"))
        atomic(
            target / "reports/NOTES.md",
            notes_src.read_text(encoding="utf8")
            + "\n\n## Current export\n\n"
            + details
            + "\n\nManual evaluation — "
            + eval_report["status"]
            + ". See evaluation/evaluation_report.json for denominators and measurements.\n",
        )

    verification = verify_merged_workspace(base, target, ledger, set(rec_pages))
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_workspace": str(base),
        "recovery_workspace": str(rec),
        "target_workspace": str(target),
        "backup_dir": str(backup) if backup else None,
        "recovered_page_ids": sorted(rec_pages),
        "rejection_ledger_count": len(ledger),
        "curation_actions_applied": curation_actions,
        "verification": verification,
    }
    save(target / "curation/merge_manifest.json", manifest)
    save(target / "curation/rejection_ledger.json", ledger)
    return manifest


def verify_merged_workspace(
    base: Path, target: Path, ledger: list[dict], recovered_ids: set[str]
) -> dict:
    """Verify schema validity, counts, untouched pages, asset integrity, and ZIP sync."""
    out = target / "outputs"
    summary = load(out / "extraction_summary.json")
    raw_rows = records(out / "pages.jsonl")
    ext_rows = records(out / "extracted_pages.jsonl")
    rev_rows = records(out / "review_required.jsonl")
    schema = load(out / "extracted_page.schema.json")
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)

    pages = [Page.model_validate(r) for r in raw_rows]
    for r in ext_rows:
        ExtractedPage.model_validate(r)
        validator.validate(r)

    if len({p.page_id for p in pages}) != len(pages):
        raise ValueError("Duplicate page_ids in merged workspace")

    # Verify untouched pages match base workspace exactly.
    base_by_id = {r["page_id"]: r for r in records(base / "outputs/pages.jsonl")}
    untouched_verified = 0
    for r in raw_rows:
        pid = r["page_id"]
        if pid not in recovered_ids:
            if r != base_by_id[pid]:
                raise ValueError(f"Unrelated page {pid} changed during merge")
            untouched_verified += 1

    # Check per-page JSON files and checkpoints match.
    ckpt_figs = 0
    for p, ext in zip(pages, ext_rows, strict=True):
        page_json = load(out / "pages" / f"{p.page_id}.json")
        if page_json != ext:
            raise ValueError(f"outputs/pages/{p.page_id}.json differs from extracted_pages.jsonl")
        ckpt = Page.model_validate(load(target / "checkpoints" / f"{p.page_id}.json"))
        ckpt_figs += len(ckpt.figures)
        if len(ckpt.figures) != len(p.figures):
            raise ValueError(f"Checkpoint figure count mismatch on {p.page_id}")

    # Verify zero rejected figures exist in JSONL, disk crops, or handover ZIP.
    rejected_shas = {r["crop_sha256"] for r in ledger if r["crop_sha256"]}
    for p in pages:
        for f in p.figures:
            crop_file = target / f.crop
            if not crop_file.is_file():
                raise ValueError(f"Missing retained figure crop {crop_file}")
            csha = sha256_file(crop_file)
            if csha in rejected_shas:
                raise ValueError(f"Rejected figure crop SHA restored on {p.page_id}: {f.id}")
            for entry in ledger:
                if figure_matches_rejection(p, f, csha, entry):
                    raise ValueError(f"Rejected figure restored on {p.page_id}: {f.id}")

    disk_figs = list((out / "figures").glob("*.png"))
    for png in disk_figs:
        if sha256_file(png) in rejected_shas:
            raise ValueError(f"Rejected figure PNG present on disk: {png.name}")

    zip_path = target / PACKAGE
    zip_figs = 0
    zip_ext_figs = 0
    if zip_path.is_file():
        with ZipFile(zip_path) as zf:
            if zf.testzip() is not None:
                raise ValueError("Corrupt DATA_ENGINEERING_HANDOVER.zip")
            names = set(zf.namelist())
            zip_figs = sum(1 for n in names if n.startswith("outputs/figures/"))
            for line in zf.read("outputs/extracted_pages.jsonl").decode("utf-8").splitlines():
                if line.strip():
                    zip_ext_figs += len(json.loads(line)["figures"])
            for n in names:
                if n.startswith("outputs/figures/"):
                    data_sha = hashlib.sha256(zf.read(n)).hexdigest()
                    if data_sha in rejected_shas:
                        raise ValueError(f"Rejected figure packaged in handover ZIP: {n}")

    total_figs = sum(len(p.figures) for p in pages)
    total_ext_figs = sum(len(r["figures"]) for r in ext_rows)
    if not (total_figs == total_ext_figs == ckpt_figs == len(disk_figs) == zip_figs == zip_ext_figs):
        raise ValueError(
            f"Figure count desync: pages={total_figs}, ext={total_ext_figs}, ckpt={ckpt_figs}, "
            f"disk={len(disk_figs)}, zip_pngs={zip_figs}, zip_ext={zip_ext_figs}"
        )

    return {
        "pages": summary["pages"],
        "unique_page_ids": len({p.page_id for p in pages}),
        "complete": summary["complete"],
        "partial": summary["partial"],
        "failed": summary["failed"],
        "blank": summary["blank"],
        "review_required": summary["review_required"],
        "review_rows": len(rev_rows),
        "asset_issues": summary["asset_issues"],
        "retained_figures": total_figs,
        "checkpoint_figures": ckpt_figs,
        "disk_figure_pngs": len(disk_figs),
        "zip_figure_pngs": zip_figs,
        "rejected_figures_verified_absent": len(ledger),
        "untouched_pages_byte_identical": untouched_verified,
        "tables": sum(len(p.tables) for p in pages),
        "price_lists": sum(len(p.price_lists) for p in pages),
        "catalog_entries": sum(len(p.catalog_entries) for p in pages),
        "symbols": sum(len(p.symbols) for p in pages),
        "lines": sum(len(p.lines) for p in pages),
        "text_blocks": sum(len(p.text_blocks) for p in pages),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-workspace", required=True)
    parser.add_argument("--recovery-workspace", required=True)
    parser.add_argument("--target-workspace", required=True)
    parser.add_argument("--backup-dir")
    args = parser.parse_args()
    manifest = merge_curated_workspace(
        Path(args.base_workspace),
        Path(args.recovery_workspace),
        Path(args.target_workspace),
        Path(args.backup_dir) if args.backup_dir else None,
    )
    print(json.dumps(manifest["verification"], indent=2))


if __name__ == "__main__":
    main()
