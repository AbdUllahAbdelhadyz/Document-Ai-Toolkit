"""Command line and notebook bridge."""

import argparse
import json
import logging
import re
import time
from pathlib import Path

from . import imaging as im
from .engines import verify
from .evaluation import evaluate
from .handover import PACKAGE, export_existing
from .pipeline import STAGES, diagnose, page_id, run_pipeline
from .schema import Config, Page, atomic, load, records, save

logger = logging.getLogger(__name__)


def inspect_inputs(c):
    seen = {}
    rows = []
    for i, f in enumerate(c.discover()):
        d = {"filename": f.name, "page_id": page_id(f), "path": str(f)}
        try:
            sha = im.checksum(f)
            d.update(
                sha256=sha,
                duplicate_of=seen.get(sha),
                bytes=f.stat().st_size,
                exif_orientation=im.exif_orientation(f),
            )
            seen.setdefault(sha, f.name)
            rgb = im.read(f)
            d.update(width=rgb.shape[1], height=rgb.shape[0], **im.analyze(rgb))
            if c.visualize and i < c.visual_limit:
                angle = im.skew(rgb) if c.deskew else 0.0
                d.update(deskew_angle=angle)
                for name in [
                    "rgb",
                    "gray",
                    "normalized",
                    "denoised",
                    "clahe",
                    "otsu",
                    "adaptive",
                ]:
                    a = rgb if name == "rgb" else im.prepare(rgb, name, angle)[0]
                    im.write(c.root / f"cache/{page_id(f)}_compare_{name}.png", a)
        except Exception as e:
            logger.exception("Inspecting %s", f)
            d["error"] = str(e)
        rows.append(d)
    save(c.root / "reports/inventory.json", rows)
    print(len(rows), "input files", sum("error" in r for r in rows), "errors")


def report(c):
    report = evaluate(c)
    base = Path(__file__).resolve().parent.parent
    notes = base / "NOTES.md"
    if notes.is_file():
        from .schema import encode

        details = encode(load(c.root / "reports/processing_report.json"))
        atomic(
            c.root / "reports/NOTES.md",
            notes.read_text(encoding="utf8")
            + "\n\n## Current export\n\n"
            + details
            + "\n\nManual evaluation — "
            + report["status"]
            + ". See evaluation/evaluation_report.json for denominators and measurements.\n",
        )
    print("Manual evaluation:", report["status"])


def show_results(c, start, export_only=False):
    root = c.root.resolve()
    out = root / "outputs"
    stats = load(out / "extraction_summary.json")
    totals = dict.fromkeys(("figures", "symbols", "tables", "price_lists"), 0)
    with (out / "extracted_pages.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            for key in totals:
                totals[key] += len(row[key])
    print("\nHistorical Document AI | Results")
    print("Input:", c.input_dir or "Drive auto-discovery", "\nWorkspace:", root)
    if export_only:
        print(
            "Saved pages:", stats["pages"], "| No inference. Training file unchanged."
        )
    else:
        report = load(root / "reports/processing_report.json")
        print(
            f"Selected images: {stats['pages']} | Resumed: {report['resumed']} | Training-approved: {report['trusted']}"
        )
    print(
        f"Complete: {stats['complete']} | Partial: {stats['partial']} | Failed: {stats['failed']} | Blank: {stats['blank']}"
    )
    print(
        f"Review required: {stats['review_required']} | Asset issues: {stats['asset_issues']}"
    )
    print(
        f"Figures: {totals['figures']} | Symbols: {totals['symbols']} | Tables: {totals['tables']} | Price lists: {totals['price_lists']}"
    )
    print(
        f"Elapsed: {time.monotonic() - start:.2f} s | JSONL validation passed (models and records)."
    )
    print("Completion and validation do not verify extraction accuracy.")
    print("Start here:", out / "extraction_summary.json")
    print("Data Engineer:", out / "extracted_pages.jsonl")
    print("Full evidence:", out / "pages.jsonl")
    print("Human review:", out / "review_required.jsonl")
    if c.package_handover:
        print("Handover ZIP:", root / PACKAGE)
    else:
        print("Handover ZIP disabled.")
    if stats["failed"] or stats["partial"] or stats["asset_issues"]:
        print(
            "Check page errors and unresolved.asset_issues. Processing log:",
            root / "logs/processing.log",
        )


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/default.json")
    parser.add_argument("--mode", choices=["sample", "full"])
    parser.add_argument("--input-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", choices=["cpu", "auto", "gpu"])
    parser.add_argument(
        "--command",
        choices=[
            "run",
            "export",
            "verify",
            "inspect",
            "debug",
            "evaluate",
            "diagnose",
            "validate",
            "first",
        ],
        default="run",
    )
    parser.add_argument("--stage", choices=STAGES, default="visualizations")
    parser.add_argument("--filename")
    parser.add_argument("--page-id")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-resume", action="store_true", help="Disable checkpoint reuse for this run")
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Use fast single-variant OCR preset (gray only, region_limit=0)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        help="Explicit CPU inference thread count (defaults to physical core count)",
    )
    parser.add_argument(
        "--no-mkldnn",
        action="store_true",
        help="Disable oneDNN / MKL-DNN CPU acceleration",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        parser.error(f"Configuration file not found: {cfg_path}")
    try:
        raw = load(cfg_path)
    except (OSError, ValueError) as exc:
        parser.error(f"Invalid configuration JSON in {cfg_path}: {exc}")

    for key in ["mode", "device", "input_dir", "output_dir"]:
        if getattr(args, key):
            raw[key] = getattr(args, key)
    if args.force:
        raw["force"] = True
    if args.no_resume:
        raw["resume"] = False
    if args.fast:
        raw["variants"] = ["gray"]
        raw["region_limit"] = 0
    if args.cpu_threads is not None:
        raw["cpu_threads"] = args.cpu_threads
    if args.no_mkldnn:
        raw["enable_mkldnn"] = False

    try:
        c = Config.model_validate(raw)
    except ValueError as exc:
        parser.error(f"Invalid configuration settings: {exc}")

    if args.command == "diagnose":
        if not args.page_id:
            parser.error("--page-id is required when --command diagnose is selected.")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", args.page_id):
            parser.error(f"Invalid --page-id format: '{args.page_id}'")
        ckpt_path = c.root / f"checkpoints/{args.page_id}.json"
        if not ckpt_path.is_file():
            parser.error(f"Checkpoint not found for page_id '{args.page_id}': {ckpt_path}")
        print(diagnose(c, args.page_id))
        return

    if args.page_id:
        parser.error("--page-id is only valid with --command diagnose.")
    if args.filename and args.command != "debug":
        parser.error("--filename is only valid with --command debug.")
    if args.filename and Path(args.filename).name != args.filename:
        parser.error("--filename must be a direct filename without directory separators.")

    if args.command in ("export", "evaluate", "validate"):
        pages_jsonl = c.root / "outputs/pages.jsonl"
        if not pages_jsonl.is_file():
            parser.error(
                f"Missing '{pages_jsonl}'. Run extraction first or point --output-dir/--config to a completed workspace."
            )

    if args.command == "export":
        # Do not initialize or overwrite the saved run configuration.
        export_existing(c)
        show_results(c, start, export_only=True)
        return
    if args.command in ("run", "inspect", "first", "debug"):
        try:
            files = c.discover()
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        if args.command == "debug" and args.filename:
            if not any(f.name == args.filename for f in files):
                parser.error(f"Requested --filename '{args.filename}' was not found in {files[0].parent}.")
        if not c.input_dir:
            c.input_dir = str(files[0].parent)
        if (c.root / "config/run.json").exists():
            previous = load(c.root / "config/run.json").get("input_dir")
            if previous and Path(previous).resolve() != files[0].parent.resolve():
                parser.error(
                    "Output belongs to a different dataset. Use a separate workspace."
                )
        print(
            f"Historical Document AI | {c.mode} | device: {c.device} | resume: {c.resume and not c.force}"
        )
        print(
            f"Input: {files[0].parent.resolve()} | Selected: {len(files)} | Output: {c.root.resolve()}",
            flush=True,
        )
    if args.command in ("run", "verify", "inspect"):
        c.initialize()
    if args.command == "verify":
        save(c.root / "reports/environment_report.json", verify(c))
    elif args.command == "inspect":
        inspect_inputs(c)
    elif args.command == "debug":
        run_pipeline(
            c, through=args.stage, filename=args.filename or c.discover()[0].name
        )
    elif args.command == "first":
        run_pipeline(
            c.model_copy(update={"mode": "sample", "sample_limit": 1}), first_only=True
        )
    elif args.command == "evaluate":
        report(c)
    elif args.command == "validate":
        pages = [
            Page.model_validate(x) for x in records(c.root / "outputs/pages.jsonl")
        ]
        if [p.filename for p in pages] != [f.name for f in c.discover()] or len(
            {p.page_id for p in pages}
        ) != len(pages):
            raise ValueError("Export does not match selected inputs")
        print(len(pages), "validated pages")
    else:
        try:
            save(c.root / "reports/environment_report.json", verify(c))
        except Exception:
            logger.exception(
                "Environment probe failed. Continuing with explicit stage errors."
            )
        run_pipeline(c)
        report(c)
        show_results(c, start)


if __name__ == "__main__":
    main()
