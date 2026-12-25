"""Portable, reviewable projections of validated pages. No training or inference."""

import hashlib
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from PIL import Image
from pydantic import Field

from .imaging import checksum, read
from .objects import UNAVAILABLE, describe_figures
from .schema import (
    Block,
    Box,
    Config,
    Entry,
    Exclusion,
    Figure,
    Link,
    Model,
    Page,
    Positive,
    PriceList,
    Region,
    Score,
    Symbol,
    Table,
    atomic,
    jsonl,
)

PACKAGE = "DATA_ENGINEERING_HANDOVER.zip"


class Reading(Region):
    text: str | None
    score: Score | None
    reason: str | None
    alternative_count: int = Field(ge=0)


class ExcludedReading(Model):
    id: str
    category: Literal["adjacent_page", "watermark", "suppressed", "uncertain"]
    reason: str
    text: str | None
    bbox: Box

    @classmethod
    def from_exclusion(cls, e: Exclusion):
        return cls(
            id=e.line.id,
            category=e.category,
            reason=e.reason,
            text=e.line.text,
            bbox=e.line.bbox,
        )


class ExportFigure(Figure):
    crop: str | None = Field(pattern=r"^figures/[^/\\:]+\.png$")
    needs_vlm: bool | None


class ExportSymbol(Symbol):
    crop: str | None = Field(pattern=r"^symbols/[^/\\:]+\.png$")


class Unresolved(Model):
    unread_lines: list[str]
    unordered_blocks: list[str]
    figures: list[str]
    symbols: list[str]
    generated_count: int = Field(ge=0)
    asset_issues: list[str]


class ExtractedPage(Model):
    schema_version: Literal["1.0"]
    page_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    filename: str
    image: str | None = Field(pattern=r"^originals/[0-9a-f]{64}\.(jpg|jpeg|png|webp)$")
    sha256: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    width: Positive | None
    height: Positive | None
    printed_page_number: str | None
    status: Literal["complete", "partial", "failed"]
    blank: Literal["blank", "candidate", "nonblank", "unknown"]
    text_blocks: list[Block]
    lines: list[Reading]
    tables: list[Table]
    price_lists: list[PriceList]
    catalog_entries: list[Entry]
    figures: list[ExportFigure]
    symbols: list[ExportSymbol]
    relationships: list[Link]
    excluded_ocr: list[ExcludedReading]
    duplicate_of: str | None
    review: bool
    review_required: bool
    review_reason: str | None
    order_verified: bool | None
    unresolved: Unresolved
    warnings: list[str]
    errors: list[str]


def page_schema():
    schema = ExtractedPage.model_json_schema(mode="serialization")
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    # The writer includes all fields, even those with defaults in the raw model.
    for obj in [schema, *schema["$defs"].values()]:
        obj["required"] = list(obj["properties"])
    return schema


def pretty(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def original(c: Config, p: Page, issues):
    """Only link original bytes when they match the extraction's input hash."""
    name = p.filename
    if PureWindowsPath(name).name != name or ":" in name or name in ("", ".."):
        raise ValueError(f"Invalid source filename on {p.page_id}")
    sha = p.metadata.get("sha256")
    if not sha:
        issues.append("Missing source SHA-256")
        return None
    suffix = Path(name).suffix.lower()
    if not re.fullmatch("[a-f0-9]{64}", sha) or suffix not in {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }:
        raise ValueError(f"Invalid source filename or digest on {p.page_id}")
    relative = f"originals/{sha}{suffix}"
    dest = c.root / "outputs" / relative
    if not dest.resolve().is_relative_to((c.root / "outputs").resolve()):
        raise ValueError("Original copy would escape outputs")
    if dest.is_file() and checksum(dest) == sha:
        return relative
    # Match Config.discover's two Drive choices without relying on machine-specific
    # paths recorded in raw metadata or requiring the current sample selection.
    folders = (
        [Path(c.input_dir)]
        if c.input_dir
        else [Path("/content/drive/MyDrive") / d for d in ("book_image", "book_images")]
    )
    for folder in folders:
        try:
            data = (folder / name).read_bytes()
        except OSError:
            continue
        if hashlib.sha256(data).hexdigest() == sha:
            atomic(dest, data)
            return relative
    issues.append("Original unavailable or SHA-256 mismatch")
    return None


def portable_crop(out, obj, folder, issues, pixels):
    path = PurePosixPath(obj.crop.replace("\\", "/"))
    if path.parts[:1] == ("outputs",):
        path = path.relative_to("outputs")
    if (
        len(path.parts) != 2
        or path.parent.name != folder
        or ":" in path.name
        or path.suffix != ".png"
        or not (out / path).resolve().is_relative_to(out.resolve())
        or not (out / path).is_file()
    ):
        issues.append(f"{obj.id} missing or invalid {folder} crop")
        return None
    try:
        with Image.open(out / path) as crop:
            x, y, right, bottom = obj.bbox
            if crop.format != "PNG" or crop.size != (right - x, bottom - y):
                raise ValueError("Wrong format or dimensions")
            crop.load()
            if (
                pixels is not None
                and crop.convert("RGB").tobytes() != pixels[y:bottom, x:right].tobytes()
            ):
                raise ValueError("Pixel mismatch")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        issues.append(f"{obj.id} invalid {folder} crop ({type(exc).__name__})")
        return None
    return path.as_posix()


_LOCAL_PATH_RE = re.compile(
    r"(?i)"
    r"(?:"
    r"(?<![A-Za-z0-9])[A-Za-z]:[\\/][^\r\n]*"
    r"|\\\\[A-Za-z0-9._$-]+[\\/][^\r\n]*"
    r"|(?<![\w:/])/(?:content|home|Users|tmp|var|opt|mnt|media|etc|usr|root|srv|proc|sys|dev|run|private|Volumes|workspace)(?:[\\/][^\r\n]*|(?=$|[\s'\"\])},;:]))"
    r"|(?<![\w:/])/[A-Za-z_.][A-Za-z0-9._-]*/[A-Za-z0-9._-]+[^\r\n]*"
    r")"
)


def diagnostic(message):
    # Redact Windows drive paths, UNC shares, and POSIX filesystem paths while keeping
    # arithmetic fractions ("1 / 2"), ratios ("(/100)"), URLs, and slash prose intact.
    return _LOCAL_PATH_RE.sub("[local path]", message)


def project(c: Config, p: Page) -> ExtractedPage:
    # Export-only may read older evidence. Leave its raw records untouched.
    if any(not (f.description or "").strip() for f in p.figures):
        p = p.model_copy(update={"figures": [f.model_copy() for f in p.figures]})
        describe_figures(p)
    issues = []
    image = original(c, p, issues)
    out = c.root / "outputs"
    pixels = None
    if image and (p.figures or p.symbols):
        try:
            pixels = read(out / image)
        except (OSError, ValueError, Image.DecompressionBombError):
            issues.append("Cannot decode original to check crop pixels")
    figures = [
        dict(
            f.model_dump(),
            crop=portable_crop(out, f, "figures", issues, pixels),
            needs_vlm=f.needs_vlm if "needs_vlm" in f.model_fields_set else None,
        )
        for f in p.figures
    ]
    symbols = [
        dict(s.model_dump(), crop=portable_crop(out, s, "symbols", issues, pixels))
        for s in p.symbols
    ]
    unresolved = Unresolved(
        unread_lines=[line.id for line in p.lines if not line.text]
        + [e.line.id for e in p.excluded_ocr if not e.line.text],
        unordered_blocks=[b.id for b in p.text_blocks if b.order is None],
        figures=[
            f.id
            for f in p.figures
            if f.needs_vlm or f.description == UNAVAILABLE or not f.reference
        ],
        symbols=[s.id for s in p.symbols if not s.unicode or not s.word],
        generated_count=len(p.generated),
        asset_issues=issues,
    )
    flagged = any(
        item.review
        for group in (
            p.lines,
            p.text_blocks,
            p.tables,
            p.price_lists,
            p.catalog_entries,
            p.figures,
            p.symbols,
            p.relationships,
        )
        for item in group
    ) or any(m.review for e in p.catalog_entries for m in e.measurements)
    review_required = bool(
        p.review
        or flagged
        or p.errors
        or p.warnings
        or p.excluded_ocr
        or p.status != "complete"
        or p.blank in ("candidate", "unknown")
        or (p.blank != "blank" and not p.lines)
        or any(unresolved.model_dump().values())
    )
    return ExtractedPage(
        schema_version="1.0",
        page_id=p.page_id,
        filename=p.filename,
        image=image,
        sha256=p.metadata.get("sha256"),
        width=p.width,
        height=p.height,
        printed_page_number=p.printed_page_number,
        status=p.status,
        blank=p.blank,
        text_blocks=sorted(p.text_blocks, key=lambda b: (b.order is None, b.order)),
        lines=[
            Reading(
                id=line.id,
                bbox=line.bbox,
                review=line.review,
                text=line.text,
                score=line.score,
                reason=line.reason,
                alternative_count=len(line.alternatives),
            )
            for line in p.lines
        ],
        tables=p.tables,
        price_lists=p.price_lists,
        catalog_entries=p.catalog_entries,
        figures=figures,
        symbols=symbols,
        relationships=p.relationships,
        excluded_ocr=[ExcludedReading.from_exclusion(e) for e in p.excluded_ocr],
        duplicate_of=p.metadata.get("duplicate_of"),
        review=p.review,
        review_required=review_required,
        review_reason=p.quality.get("review_reason"),
        order_verified=p.quality.get("order_verified"),
        unresolved=unresolved,
        warnings=list(map(diagnostic, p.warnings)),
        errors=list(map(diagnostic, p.errors)),
    )


def retire_stale_pages(out: Path, current: set[str]):
    """Only remove earlier generated copies, never raw pages or edited files."""
    previous = out / "extracted_pages.jsonl"
    stale = {
        path.stem: path
        for path in (out / "pages").glob("*.json")
        if path.stem.casefold() not in current
        and not path.is_symlink()
        and path.is_file()
    }
    if not stale or not previous.is_file():
        return
    with previous.open(encoding="utf8") as stream:
        for line in stream:
            try:
                old = ExtractedPage.model_validate_json(line)
            except ValueError:
                continue
            path = stale.get(old.page_id)
            if (
                path
                and path.read_bytes() == pretty(old.model_dump(mode="json")).encode()
            ):
                path.unlink()


def check_exports(out, pages, rows, review):
    """Check the actual files before announcing or packaging them."""
    for name, model, expected in (
        ("pages.jsonl", Page, pages),
        ("extracted_pages.jsonl", ExtractedPage, rows),
        ("review_required.jsonl", ExtractedPage, review),
    ):
        with (out / name).open(encoding="utf8") as stream:
            for line, item in zip(stream, expected, strict=True):
                parsed = model.model_validate_json(line)
                if (
                    parsed if model is Page else parsed.model_dump(mode="json")
                ) != item:
                    raise ValueError(f"Record mismatch in {name}")


def package(c, pages, rows, summary, scope):
    """Publish only this selection. Never sweep a workspace full of older files."""
    dest = c.root / PACKAGE
    if not c.package_handover:
        if dest.is_file():
            old = dest.with_name(f"previous-{checksum(dest)}.zip")
            dest.replace(old)
            print("Packaging disabled. Earlier snapshot retained at", old)
        return
    files = {
        "outputs/" + name
        for name in (
            "pages.jsonl",
            "extracted_pages.jsonl",
            "review_required.jsonl",
            "extraction_summary.json",
            "extracted_page.schema.json",
            "DATA_DICTIONARY.md",
        )
    }
    for row, p in zip(rows, pages, strict=True):
        files.add(f"outputs/pages/{p.page_id}.json")
        if row["image"]:
            files.add("outputs/" + row["image"])
        for obj in row["figures"] + row["symbols"]:
            if obj["crop"]:
                files.add("outputs/" + obj["crop"])
        for tag in p.metadata.get("inference_seconds", {}):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", tag):
                continue
            folder = (
                "layout"
                if tag == "layout"
                else "tables"
                if re.fullmatch("t[0-9]+", tag)
                else "ocr"
            )
            name = f"outputs/{folder}/{p.page_id}_{tag}.json"
            if (c.root / name).is_file():
                files.add(name)
    readme = f"""# Historical Document AI

Snapshot made {datetime.now(timezone.utc).isoformat(timespec="seconds")} from {scope}.
It contains {summary["pages"]} saved pages. Check filenames and SHA-256 against your
intended dataset before importing. This archive does not update itself.
The SHA-256 of outputs/pages.jsonl is {checksum(c.root / "outputs/pages.jsonl")}.

1. Extract the whole ZIP. Start with outputs/extraction_summary.json.
2. Read outputs/extracted_pages.jsonl as UTF-8, one JSON object per line.
   Validate each against outputs/extracted_page.schema.json and consult
   outputs/DATA_DICTIONARY.md. Join on dataset and page_id, then region id.
3. Resolve image and crop paths from outputs/ even inside outputs/pages/.
   Check unresolved.asset_issues for unavailable assets.
4. Review outputs/review_required.jsonl against the scans. Keep corrections
   separate with page_id, sha256 and region ID. Complete means processing
   finished. Accuracy and training approval require human review.
5. Keep outputs/pages.jsonl and config/page.schema.json for technical evidence.
   Raw evidence may contain local paths. Share only with authorized recipients.
   This package contains no training dataset or approval file.

With Python in the extracted folder, read the first page like this

    import json
    from pathlib import Path
    out = Path("outputs")
    with (out / "extracted_pages.jsonl").open(encoding="utf8") as stream:
        page = json.loads(next(stream))
    print(page["filename"], page["status"], page["review_required"])
"""
    with tempfile.NamedTemporaryFile(dir=c.root, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with ZipFile(tmp, "w", ZIP_DEFLATED) as archive:
            archive.writestr("README.md", readme)
            archive.writestr(
                "config/page.schema.json", pretty(Page.model_json_schema())
            )
            for name in sorted(files):
                file = c.root / name
                if not file.resolve().is_relative_to(c.root.resolve()):
                    raise ValueError(f"Asset outside workspace: {name}")
                archive.write(
                    file,
                    name,
                    ZIP_DEFLATED
                    if file.suffix in (".json", ".jsonl", ".md")
                    else ZIP_STORED,
                )
        # Windows may briefly hold a newly written ZIP open for indexing.
        for delay in (0.1, 0.25, 0.5, 1, 2, 4, 8, 0):
            try:
                os.replace(tmp, dest)
                break
            except PermissionError:
                if not delay:
                    raise
                if delay == 1:
                    print(
                        "Waiting for Windows to release the ZIP. Close any open archive window.",
                        flush=True,
                    )
                time.sleep(delay)
    except Exception:
        print(
            "ZIP refresh failed. Do not share an earlier archive. Fix storage or permissions and run export-only."
        )
        raise
    finally:
        tmp.unlink(missing_ok=True)


def write_handover(c: Config, pages: list[Page], *, scope="saved evidence"):
    out = c.root / "outputs"
    current = {p.page_id.casefold() for p in pages}
    if len(current) != len(pages):
        raise ValueError("Duplicate page IDs")
    rows = [project(c, p).model_dump(mode="json") for p in pages]
    review = [r for r in rows if r["review_required"]]
    summary = {
        "pages": len(rows),
        "complete": sum(p.status == "complete" for p in pages),
        "partial": sum(p.status == "partial" for p in pages),
        "failed": sum(p.status == "failed" for p in pages),
        "blank": sum(p.blank == "blank" for p in pages),
        "blank_candidates": sum(p.blank == "candidate" for p in pages),
        "review_required": len(review),
        "asset_issues": sum(len(r["unresolved"]["asset_issues"]) for r in rows),
    }
    dictionary = Path(__file__).with_name("DATA_DICTIONARY.md").read_bytes()
    atomic(out / "extracted_page.schema.json", pretty(page_schema()))
    atomic(out / "DATA_DICTIONARY.md", dictionary)
    page_dir = out / "pages"
    page_dir.mkdir(exist_ok=True)
    for row in rows:
        atomic(page_dir / (row["page_id"] + ".json"), pretty(row))
    retire_stale_pages(out, current)
    jsonl(out / "extracted_pages.jsonl", rows)
    jsonl(out / "review_required.jsonl", review)
    atomic(out / "extraction_summary.json", pretty(summary))
    check_exports(out, pages, rows, review)
    package(c, pages, rows, summary, scope)
    return summary


def export_existing(c: Config):
    with (c.root / "outputs/pages.jsonl").open(encoding="utf8") as stream:
        pages = [Page.model_validate_json(line) for line in stream]
    if not pages:
        raise ValueError("No records in outputs/pages.jsonl")
    scope = "saved evidence only (input folder unavailable for comparison)"
    try:
        files = c.model_copy(update={"mode": "full"}).discover()
        if len(files) == len(pages) and all(
            f.name == p.filename and checksum(f) == p.metadata.get("sha256")
            for f, p in zip(files, pages, strict=True)
        ):
            scope = "saved evidence matching the current full input folder by name and SHA-256"
        else:
            scope = "saved evidence only (differs from current full input folder)"
    except (OSError, ValueError):
        pass
    print("Export scope:", scope)
    return write_handover(c, pages, scope=scope)
