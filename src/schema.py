"""XYXY edges, half-open, in stored image pixels. Origin at upper left."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


Score = Annotated[float, Field(ge=0, le=1)]
Positive = Annotated[int, Field(gt=0)]
Variant = Literal["rgb", "gray", "normalized", "denoised", "clahe", "otsu", "adaptive"]


class Config(Model):
    input_dir: str | None = None
    output_dir: str = "runs/output"
    mode: Literal["sample", "full"] = "full"
    sample_limit: Positive = 2
    device: Literal["auto", "cpu", "gpu"] = "auto"
    layout_model: Literal["PP-DocLayout-L", "PP-DocLayoutV2"] = "PP-DocLayout-L"
    detection_model: str = "PP-OCRv5_mobile_det"
    recognition_model: str = "en_PP-OCRv5_mobile_rec"
    table_model: Literal["SLANet_plus", "SLANet"] | None = "SLANet_plus"
    layout_threshold: Score = 0.35
    detection_threshold: Score = 0.4
    review_threshold: Score = 0.82
    symbol_threshold: Score = 0.93
    batch_size: Positive = 1
    cpu_threads: Positive | None = None
    enable_mkldnn: bool = True
    fast_exit_threshold: Score | None = None
    reuse_vlm_worker: bool = True
    max_retries: Annotated[int, Field(ge=0, le=6)] = 2
    timeout: Positive = 600
    resume: bool = True
    force: bool = False
    enable_vlm: bool = False
    vlm_python: str | None = None
    vlm_limit: Positive = 6
    max_tokens: Positive = 192
    enable_kraken: bool = False
    kraken_bin: str | None = None
    save_intermediate: bool = True
    package_handover: bool = True
    visualize: bool = True
    visual_limit: Positive = 2
    variants: Annotated[list[Variant], Field(min_length=1)] = [
        "gray",
        "normalized",
        "denoised",
    ]
    deskew: bool = True
    region_limit: Annotated[int, Field(ge=0)] = 12
    instruction: str = "Transcribe and structure the historical document using original pixel coordinates."
    training_format: Literal["structured", "messages"] = "structured"

    @property
    def root(self):
        return Path(self.output_dir)

    def resolve_cpu_threads(self, use_mkldnn: bool = True) -> int:
        if self.cpu_threads is not None:
            return int(self.cpu_threads)
        if not use_mkldnn:
            return 4
        try:
            import psutil

            physical = psutil.cpu_count(logical=False)
        except Exception:
            physical = None
        base = physical or os.cpu_count() or 4
        return max(1, min(16, int(base)))

    def resolve_vlm_python(self, project_root: Path | None = None) -> Path:
        proj = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        local_win = proj / ".venv-vlm/Scripts/python.exe"
        local_posix = proj / ".venv-vlm/bin/python"
        colab_default = Path("/content/hda_vlm/bin/python")
        if self.vlm_python:
            explicit = Path(self.vlm_python)
            if os.name == "nt" and self.vlm_python == "/content/hda_vlm/bin/python" and local_win.is_file():
                return local_win
            return explicit
        env_override = os.environ.get("HDA_VLM_PYTHON")
        if env_override:
            return Path(env_override)
        for cand in (local_win, colab_default, local_posix) if os.name == "nt" else (colab_default, local_posix, local_win):
            if cand.is_file():
                return cand
        return local_win if os.name == "nt" else colab_default

    def resolve_kraken_bin(self, project_root: Path | None = None) -> Path:
        proj = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
        local_win = proj / ".venv-kraken/Scripts/kraken.exe"
        local_posix = proj / ".venv-kraken/bin/kraken"
        colab_default = Path("/content/hda_kraken/bin/kraken")
        if self.kraken_bin:
            explicit = Path(self.kraken_bin)
            if os.name == "nt" and self.kraken_bin == "/content/hda_kraken/bin/kraken" and local_win.is_file():
                return local_win
            return explicit
        env_override = os.environ.get("HDA_KRAKEN_BIN")
        if env_override:
            return Path(env_override)
        for cand in (local_win, colab_default, local_posix) if os.name == "nt" else (colab_default, local_posix, local_win):
            if cand.is_file():
                return cand
        which_kraken = shutil.which("kraken")
        if which_kraken:
            return Path(which_kraken)
        return local_win if os.name == "nt" else colab_default

    def discover(self):
        if self.input_dir:
            choices = [Path(self.input_dir)]
        else:
            drive_root = Path("/content/drive/MyDrive")
            if not drive_root.is_dir():
                raise FileNotFoundError(
                    "No input_dir specified. Pass --input-dir <folder> (or mount /content/drive/MyDrive/book_image on Colab)."
                )
            choices = [drive_root / x for x in ("book_image", "book_images")]
        for folder in choices:
            if not folder.is_dir():
                continue
            if folder.resolve().is_relative_to(self.root.resolve()):
                raise ValueError("Input cannot be inside the output tree")
            files = sorted(
                (
                    p
                    for p in folder.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")
                ),
                key=lambda p: (p.name.casefold(), p.name),
            )
            if files:
                return files[: self.sample_limit] if self.mode == "sample" else files
        raise FileNotFoundError(f"No supported scans in {choices}")

    def initialize(self):
        for d in (
            "config",
            "src",
            "cache",
            "checkpoints",
            "logs",
            "evaluation",
            "reports",
            *(
                "outputs/" + x
                for x in [
                    "preprocessed",
                    "layout",
                    "ocr",
                    "figures",
                    "symbols",
                    "tables",
                    "visualizations",
                    "review_queue",
                ]
            ),
        ):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        save(self.root / "config/run.json", self.model_dump())
        save(self.root / "config/page.schema.json", Page.model_json_schema())


def encode(obj):
    return json.dumps(
        obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep earlier report contents addressable even when a resume updates the summary.
    if path.exists() and (
        path.parent.name == "reports" or path.name == "evaluation_report.json"
    ):
        previous = path.read_bytes()
        if previous != (data.encode("utf8") if isinstance(data, str) else data):
            archive = (
                path.parent
                / "history"
                / hashlib.sha256(previous).hexdigest()
                / path.name
            )
            if not archive.exists():
                atomic(archive, previous)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data.encode("utf8") if isinstance(data, str) else data)
    try:
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def save(path, obj):
    atomic(path, encode(obj))


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def jsonl(path, rows):
    atomic(path, "".join(encode(row) + "\n" for row in rows))


def records(path):
    return [
        json.loads(x)
        for x in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if x.strip()
    ]


def valid_box(b):
    x, y, r, s = b
    if not (0 <= x < r and 0 <= y < s):
        raise ValueError("Invalid XYXY box")
    return b


Box = Annotated[tuple[int, int, int, int], AfterValidator(valid_box)]


class Region(Model):
    id: str
    bbox: Box
    review: bool = True


class Layout(Region):
    label: str
    score: Score | None
    cls_id: int | None
    coordinate: tuple[float, float, float, float]
    native_order: int | None = None


class Line(Region):
    polygon: list[tuple[float, float]]
    text: str | None
    score: Score | None
    source: str
    alternatives: list[dict] = []
    evidence_ids: list[str] = []
    reason: str | None = None


class Exclusion(Model):
    category: Literal["adjacent_page", "watermark", "suppressed", "uncertain"]
    line: Line
    reason: str


class TargetPage(Model):
    bbox: Box
    gutter: Box | None = None
    side: Literal["left", "right", "single", "uncertain"]
    reason: str


class Block(Region):
    type: Literal[
        "running_header",
        "heading",
        "paragraph",
        "footnote",
        "catchword",
        "caption",
        "page_number",
        "index_entry",
        "other_text",
        "signature",
        "figure_reference",
        "catalog_identifier",
        "catalog_description",
        "price",
        "annotation",
    ]
    text: str | None
    normalized: str | None
    line_ids: list[str]
    order: Positive | None
    reason: str | None = None
    layout_ids: list[str] = []
    normalization_notes: list[str] = []


class Cell(Model):
    row: int = Field(ge=0)
    column: int = Field(ge=0)
    rowspan: Positive = 1
    colspan: Positive = 1
    bbox: Box | None = None
    text: str | None = None
    line_ids: list[str] = []


class Table(Region):
    method: str
    cells: list[Cell]
    structure: list[str] = []
    score: Score | None = None


class Measurement(Model):
    text: str
    value: str | None
    unit: str
    line_id: str
    review: bool = True
    alternatives: list[str] = []


class PriceList(Region):
    columns: list[str]
    entry_ids: list[str]
    cells: list[Cell]


class Entry(Region):
    item_number: str | None = None
    product_name: str | None = None
    description: str | None = None
    price: str | None = None
    currency: str | None = None
    price_text: str | None = None
    currency_source: Literal["printed", "inferred_column"] | None = None
    currency_evidence: list[str] = []
    measurements: list[Measurement] = []
    product_source: list[str] = []
    units: str | None = None
    figure_reference: str | None = None
    text: str
    line_ids: list[str]


class Figure(Region):
    crop: str
    reference: str | None = None
    reference_line: str | None = None
    caption: str | None = None
    description: str | None = None
    description_source: Literal["generated", "linked_catalog_text"] | None = None
    description_entry: str | None = None
    needs_vlm: bool = False
    method: str


class Symbol(Region):
    crop: str
    unicode: str | None = None
    word: str | None = None
    word_line: str | None = None
    score: Score | None = None
    method: str


class Link(Model):
    source: str
    target: str
    kind: Literal[
        "caption", "printed_reference", "catalog", "word", "heading", "footnote"
    ]
    evidence: str
    review: bool = True


class Page(Model):
    schema_version: Literal["1.0", "1.1"] = "1.1"
    page_id: str
    filename: str
    width: Positive | None = None
    height: Positive | None = None
    printed_page_number: str | None = None
    status: Literal["complete", "partial", "failed"] = "failed"
    blank: Literal["blank", "candidate", "nonblank", "unknown"] = "unknown"
    layout: list[Layout] = []
    raw_lines: list[Line] = []
    excluded_ocr: list[Exclusion] = []
    target_page: TargetPage | None = None
    lines: list[Line] = []
    text_blocks: list[Block] = []
    tables: list[Table] = []
    catalog_entries: list[Entry] = []
    price_lists: list[PriceList] = []
    figures: list[Figure] = []
    symbols: list[Symbol] = []
    relationships: list[Link] = []
    generated: list[dict] = []
    metadata: dict = {}
    models: dict = {}
    seconds: float = Field(default=0, ge=0)
    warnings: list[str] = []
    errors: list[str] = []
    quality: dict = {}
    review: bool = True

    @model_validator(mode="after")
    def check(self):
        if self.status != "failed" and not (self.width and self.height):
            raise ValueError("Missing dimensions")
        objects = (
            self.layout
            + self.lines
            + self.text_blocks
            + self.tables
            + self.catalog_entries
            + self.price_lists
            + self.raw_lines
            + [e.line for e in self.excluded_ocr]
            + self.figures
            + self.symbols
        )
        ids = {r.id for r in objects}
        if len(ids) != len(objects):
            raise ValueError("Duplicate region IDs")

        def bounds(x, y):
            if not (
                self.width
                and self.height
                and 0 <= x <= self.width
                and 0 <= y <= self.height
            ):
                raise ValueError("Out of bounds")

        for r in objects:
            bounds(*r.bbox[2:])
            if isinstance(r, Line):
                for pt in r.polygon:
                    bounds(*pt)
            if isinstance(r, (Table, PriceList)):
                for cell in r.cells:
                    if cell.bbox:
                        bounds(*cell.bbox[2:])
        for link in self.relationships:
            if {link.source, link.target} - ids:
                raise ValueError("Dangling relationship")
        if self.target_page:
            bounds(*self.target_page.bbox[2:])
            if self.target_page.gutter:
                bounds(*self.target_page.gutter[2:])
        if self.schema_version == "1.1":
            line_ids = {l.id for l in self.lines}
            entries = {e.id: e for e in self.catalog_entries}
            figures = {f.id: f for f in self.figures}
            for key, audit in self.metadata.get("critical_fields", {}).items():
                line = next((l for l in self.lines if l.id == key), None)
                if (
                    not line
                    or audit["refined"] != line.text
                    or set(audit["source"]) - set(line.evidence_ids)
                ):
                    raise ValueError("Invalid critical reading source")
                for field in [*audit["measurements"].values(), *audit["boundaries"]]:
                    bounds(*valid_box(field["bbox"])[2:])
                    for role in ("readings", "numerator", "denominator"):
                        for probe in field.get(role, []):
                            bounds(*valid_box(probe["bbox"])[2:])
                        for example in field.get(role + "_examples", []):
                            bounds(*valid_box(example["bbox"])[2:])
                            if example["line_id"] not in line_ids:
                                raise ValueError("Unknown digit template")
            for key, check in self.metadata.get("catalog_checks", {}).items():
                if key not in entries or check["line_id"] not in entries[key].line_ids:
                    raise ValueError("Invalid catalog price source")
            for link in self.relationships:
                if link.kind == "catalog" and (
                    link.source not in figures
                    or link.target not in entries
                    or not figures[link.source].reference
                    or figures[link.source].reference
                    != entries[link.target].figure_reference
                ):
                    raise ValueError("Catalog link disagrees with figure number")
            for table in self.price_lists:
                if set(table.entry_ids) - entries.keys() or any(
                    cell.row >= len(table.entry_ids)
                    or cell.column >= len(table.columns)
                    for cell in table.cells
                ):
                    raise ValueError("Invalid price list coordinates or row IDs")
            for entry in self.catalog_entries:
                if (
                    set(
                        entry.currency_evidence
                        + entry.product_source
                        + [m.line_id for m in entry.measurements]
                    )
                    - line_ids
                ):
                    raise ValueError("Unknown entry evidence")
            orders = [b.order for b in self.text_blocks if b.order is not None]
            assigned = [i for b in self.text_blocks for i in b.line_ids]
            if len(set(orders)) != len(orders) or len(assigned) != len(set(assigned)):
                raise ValueError("Duplicate reading order or block line")
            for obj in (
                self.text_blocks
                + self.catalog_entries
                + [c for t in self.tables + self.price_lists for c in t.cells]
            ):
                if set(obj.line_ids) - line_ids:
                    raise ValueError("Unknown accepted line")
            if self.raw_lines and self.target_page:
                mapped = [
                    i
                    for l in self.lines + [e.line for e in self.excluded_ocr]
                    for i in l.evidence_ids
                ]
                if len(mapped) != len(set(mapped)) or set(mapped) != {
                    l.id for l in self.raw_lines
                }:
                    raise ValueError("Missing or repeated raw OCR evidence")
            for f in self.figures:
                if f.reference_line and f.reference_line not in line_ids:
                    raise ValueError("Unknown reference line")
                if f.description_entry and not any(
                    link.kind == "catalog"
                    and link.source == f.id
                    and link.target == f.description_entry
                    for link in self.relationships
                ):
                    raise ValueError("Missing description evidence")
        return self


def validate(page):
    return Page.model_validate_json(page.model_dump_json(warnings="error"))
