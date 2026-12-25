"""Interactive local Document AI demo (Precomputed Gallery + Live Pipeline Inference).

Calls the existing extraction pipeline (`src.pipeline.run_pipeline`) directly in isolated
temporary workspaces without duplicating OCR, layout, table, or figure extraction logic.
"""

import argparse
import atexit
import html
import json
import os
import re
import shutil
import socket
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import gradio as gr
from PIL import UnidentifiedImageError

from scripts.export_gallery_samples import OVERLAY_LABELS
from src import imaging as im
from src.engines import Engines
from src.pipeline import run_pipeline
from src.runtime import verify_paddle_inference_readiness
from src.schema import Config, load, records

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SAMPLES_DIR = PROJECT_ROOT / "assets" / "samples"
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
ALL_OVERLAY_CHOICES: list[tuple[str, str]] = [
    (label, key) for key, label in OVERLAY_LABELS
]
_TEMP_PREFIX = "hda_gradio_"
_MAX_ACTIVE_TEMP_DIRS = 4
_STALE_TEMP_AGE_SECONDS = 4 * 3600.0

# Configure local model cache paths automatically when available, matching run_pipeline.bat.
if "HDA_MODELS" not in os.environ and (PROJECT_ROOT / ".local/models").is_dir():
    os.environ["HDA_MODELS"] = str((PROJECT_ROOT / ".local/models").resolve())
if "PADDLE_PDX_CACHE_HOME" not in os.environ and (PROJECT_ROOT / ".local/paddlex").is_dir():
    os.environ["PADDLE_PDX_CACHE_HOME"] = str((PROJECT_ROOT / ".local/paddlex").resolve())
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
# Ensure Gradio's local self-probe reaches 127.0.0.1 directly even when system proxies exist.
for _proxy_var in ("NO_PROXY", "no_proxy"):
    _cur = os.environ.get(_proxy_var, "")
    if "127.0.0.1" not in _cur:
        os.environ[_proxy_var] = ",".join(filter(None, [_cur, "127.0.0.1", "localhost"]))

MODE_PRESETS = {
    "Fast Mode (Single-Variant OCR)": {
        "variants": ["gray"],
        "region_limit": 0,
        "description": "Single grayscale OCR pass without extra regional crops.",
    },
    "Full Reconciliation Mode (Multi-Variant + Regional Verification)": {
        "variants": ["gray", "normalized", "denoised"],
        "region_limit": 12,
        "description": "Reconciles denoised, gray, and normalized variants plus targeted regional verification.",
    },
}

_ENGINE_LOCK = threading.Lock()
_SHARED_ENGINES: Engines | None = None
_SHARED_ENGINE_KEY: tuple[str, bool, int | None] | None = None
_DEFAULT_DEVICE: str = "auto"
_DEFAULT_CPU_THREADS: int | None = None
_DEFAULT_ENABLE_MKLDNN: bool = True

_TEMP_LOCK = threading.Lock()
_TEMP_DIRS: deque[Path] = deque()


def _register_temp_dir(path: Path, max_active: int = _MAX_ACTIVE_TEMP_DIRS) -> None:
    """Track live-inference temp directories and evict oldest entries beyond max_active."""
    evicted: list[Path] = []
    with _TEMP_LOCK:
        _TEMP_DIRS.append(path)
        while len(_TEMP_DIRS) > max(1, max_active):
            evicted.append(_TEMP_DIRS.popleft())
    for old_dir in evicted:
        shutil.rmtree(old_dir, ignore_errors=True)


def _prune_stale_temp_dirs(max_age_seconds: float = _STALE_TEMP_AGE_SECONDS) -> int:
    """Remove orphaned hda_gradio_* directories left behind by older crashed processes."""
    removed = 0
    now = time.time()
    tmp_root = Path(tempfile.gettempdir())
    with _TEMP_LOCK:
        active_set = {p.resolve() for p in _TEMP_DIRS if p.exists()}
    try:
        candidates = list(tmp_root.glob(f"{_TEMP_PREFIX}*"))
    except OSError:
        return 0
    for entry in candidates:
        try:
            if not entry.is_dir() or entry.resolve() in active_set:
                continue
            age = now - entry.stat().st_mtime
            if age >= max_age_seconds:
                shutil.rmtree(entry, ignore_errors=True)
                if not entry.exists():
                    removed += 1
        except OSError:
            continue
    return removed


def reset_shared_engines() -> None:
    """Release cached lazy model engines and any persistent optional worker."""
    global _SHARED_ENGINES, _SHARED_ENGINE_KEY
    with _ENGINE_LOCK:
        if _SHARED_ENGINES is not None:
            try:
                _SHARED_ENGINES.close()
            except Exception:
                pass
        _SHARED_ENGINES = None
        _SHARED_ENGINE_KEY = None


def _cleanup_temp_dirs() -> None:
    reset_shared_engines()
    with _TEMP_LOCK:
        dirs = list(_TEMP_DIRS)
        _TEMP_DIRS.clear()
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_temp_dirs)


def _md_inline(value: object, default: str = "") -> str:
    """Escape HTML and backticks for safe rendering inside Markdown prose or code spans."""
    raw = default if value is None or value == "" else str(value)
    escaped = html.escape(raw, quote=False)
    return escaped.replace("`", "'").replace("\r", " ").replace("\n", " ")


def _md_cell(value: object, default: str = "—") -> str:
    """Escape HTML, table pipes, backticks, and line breaks for Markdown table cells."""
    if value is None or value == "":
        return default
    escaped = html.escape(str(value), quote=False)
    escaped = escaped.replace("\r\n", "\n").replace("\r", "\n").replace("\n", " ⏎ ")
    escaped = escaped.replace("|", "\\|").replace("`", "'")
    return escaped


def _resolve_server_port(host: str, requested_port: int) -> int:
    """Resolve port 0 to an ephemeral free port so Gradio's local self-probe succeeds."""
    if requested_port != 0:
        return requested_port
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((bind_host, 0))
        return int(sock.getsockname()[1])


def _runtime_banner_markdown() -> str:
    """Probe actual Paddle CPU/GPU kernel readiness without loading heavy OCR weights."""
    try:
        probe = verify_paddle_inference_readiness(_DEFAULT_DEVICE)
        resolved = probe["resolved_device"].upper()
        if probe["resolved_device"] == "gpu":
            gpu_name = (probe.get("gpu_hardware") or {}).get("name") or "CUDA GPU"
            accel = f"GPU (`{_md_inline(gpu_name)}`)"
        else:
            cfg_probe = Config(
                device="cpu",
                cpu_threads=_DEFAULT_CPU_THREADS,
                enable_mkldnn=_DEFAULT_ENABLE_MKLDNN,
            )
            threads = cfg_probe.resolve_cpu_threads(use_mkldnn=_DEFAULT_ENABLE_MKLDNN)
            mkldnn_tag = "oneDNN enabled" if _DEFAULT_ENABLE_MKLDNN else "oneDNN disabled"
            fallback_note = (
                f" — auto fallback: {_md_inline(probe['reason'])}"
                if _DEFAULT_DEVICE == "auto" and probe.get("reason")
                else ""
            )
            accel = f"{resolved} (`{threads}` threads, {mkldnn_tag}){fallback_note}"
        return f"**Verified Runtime Backend**: {accel} · **Requested Device**: `{_md_inline(_DEFAULT_DEVICE)}`"
    except Exception as exc:
        return (
            f"**Runtime Backend Status**: `{_md_inline(type(exc).__name__)}: {_md_inline(exc)}` "
            f"(Gallery inspection remains available without Paddle models)"
        )


def discover_gallery_samples(samples_dir: Path = DEFAULT_SAMPLES_DIR) -> list[dict]:
    """Discover precomputed sample bundles without loading models or failing when empty."""
    samples_dir = Path(samples_dir)
    if not samples_dir.is_dir():
        return []

    candidates: list[Path] = []
    local_dir = samples_dir / "local"
    if local_dir.is_dir():
        candidates.extend(sorted(p for p in local_dir.iterdir() if p.is_dir()))
    candidates.extend(
        sorted(
            p
            for p in samples_dir.iterdir()
            if p.is_dir() and p.name != "local"
        )
    )

    found = []
    for folder in candidates:
        meta_file = folder / "sample_meta.json"
        json_file = folder / "extracted_page.json"
        if not (meta_file.is_file() and json_file.is_file()):
            continue
        try:
            meta = load(meta_file)
            meta["_bundle_dir"] = str(folder.resolve())
            meta["_json_path"] = str(json_file.resolve())
            tag = "[Public Synthetic Fixture]" if meta.get("is_synthetic") else "[Local Precomputed]"
            meta["display_label"] = f"{tag} {meta.get('title', folder.name)}"
            found.append(meta)
        except (OSError, ValueError, KeyError):
            continue
    return found


def compute_ocr_confidence_stats(ext_row: dict) -> dict:
    """Compute OCR recognizer confidence summary, explicitly separated from accuracy."""
    lines = ext_row.get("lines", [])
    scores = [float(l["score"]) for l in lines if l.get("score") is not None]
    flagged = sum(1 for l in lines if l.get("review"))
    return {
        "total_lines": len(lines),
        "scored_lines": len(scores),
        "mean_confidence": round(sum(scores) / len(scores), 4) if scores else None,
        "min_confidence": round(min(scores), 4) if scores else None,
        "flagged_lines": flagged,
    }


def format_summary_markdown(
    ext_row: dict,
    *,
    latency_sec: float | None = None,
    init_sec: float | None = None,
    mode_label: str | None = None,
    source_note: str | None = None,
) -> str:
    conf = compute_ocr_confidence_stats(ext_row)
    mean_str = (
        f"`{conf['mean_confidence']:.4f}` (across {conf['scored_lines']} scored lines; min `{conf['min_confidence']:.4f}`)"
        if conf["mean_confidence"] is not None
        else "`N/A` (no scored lines)"
    )
    status = _md_inline(ext_row.get("status", "unknown"))
    review_req = bool(ext_row.get("review_required", True))
    unresolved = ext_row.get("unresolved", {})
    warnings = ext_row.get("warnings", [])
    errors = ext_row.get("errors", [])
    fname = _md_inline(ext_row.get("filename", "document"))
    pid = _md_inline(ext_row.get("page_id", ""))
    printed_num = _md_inline(ext_row.get("printed_page_number"), default="None")
    rev_reason = _md_inline(ext_row.get("review_reason"), default="None")

    header_parts = [
        f"### Document Summary — `{fname}` (`{pid}`)",
    ]
    if source_note:
        header_parts.append(f"*{_md_inline(source_note)}*")

    timing_line = ""
    if latency_sec is not None:
        init_note = f" (model load: `{init_sec:.2f} s`)" if init_sec is not None else ""
        mode_note = f" · **Mode**: {_md_inline(mode_label)}" if mode_label else ""
        timing_line = f"- **Measured Latency**: `{latency_sec:.2f} s`{init_note}{mode_note}\n"

    md = "\n".join(header_parts) + "\n\n"
    md += (
        f"- **Processing Status**: `{status}` · **Dimensions**: `{ext_row.get('width')} × {ext_row.get('height')} px` · "
        f"**Blank Check**: `{_md_inline(ext_row.get('blank'))}` · **Page Number**: `{printed_num}`\n"
        f"{timing_line}"
        f"- **Detected Elements**: `{len(ext_row.get('lines', []))}` lines · "
        f"`{len(ext_row.get('text_blocks', []))}` text blocks · "
        f"`{len(ext_row.get('tables', []))}` tables · "
        f"`{len(ext_row.get('catalog_entries', []))}` structured entries · "
        f"`{len(ext_row.get('price_lists', []))}` price lists · "
        f"`{len(ext_row.get('figures', []))}` figures · "
        f"`{len(ext_row.get('symbols', []))}` symbols\n"
        f"- **Mean OCR Confidence**: {mean_str}  \n"
        f"  *(Note: Recognizer confidence reflects model probability only and is **not** verified transcription accuracy.)*\n"
        f"- **Review Gate**: `review_required = {review_req}` (`{conf['flagged_lines']}` lines flagged for review; "
        f"reason: `{rev_reason}`)\n"
        f"- **Unresolved Items**: `{len(unresolved.get('unread_lines', []))}` unread detections · "
        f"`{len(unresolved.get('figures', []))}` figures · "
        f"`{len(unresolved.get('symbols', []))}` symbols · "
        f"`{len(unresolved.get('asset_issues', []))}` asset issues\n"
    )
    if warnings:
        md += "- **Warnings**:\n" + "\n".join(f"  - `{_md_inline(w)}`" for w in warnings) + "\n"
    if errors:
        md += "- **Errors**:\n" + "\n".join(f"  - `{_md_inline(e)}`" for e in errors) + "\n"
    return md


def format_text_blocks_markdown(ext_row: dict) -> str:
    blocks = ext_row.get("text_blocks", [])
    if not blocks:
        return "*No text blocks extracted on this document.*"
    lines = ["| Order | Type | Review | Extracted Text | Normalized Text |", "|---:|---|---|---|---|"]
    for b in blocks[:120]:
        order = b.get("order") if b.get("order") is not None else "—"
        btype = _md_inline(b.get("type", ""))
        rev = "Yes" if b.get("review") else "No"
        raw_txt = _md_cell(b.get("text"), default="")
        norm_txt = _md_cell(b.get("normalized"), default="")
        lines.append(f"| {order} | `{btype}` | {rev} | {raw_txt} | {norm_txt} |")
    if len(blocks) > 120:
        lines.append(f"\n*Showing first 120 of {len(blocks)} text blocks. Download JSON for complete output.*")
    return "\n".join(lines)


def format_figures_view(ext_row: dict, base_dir: Path) -> tuple[list[tuple[str, str]], str]:
    figures = ext_row.get("figures", [])
    if not figures:
        return [], "*No figures retained on this document.*"
    gallery_items: list[tuple[str, str]] = []
    rows = ["| ID | Ref | Source | Review | Description | Caption |", "|---|---|---|---|---|---|"]
    for f in figures:
        fid = _md_inline(f.get("id", ""))
        ref = _md_inline(f.get("reference"), default="—")
        src = _md_inline(f.get("description_source"), default="unavailable")
        rev = "Yes" if f.get("review") else "No"
        desc = _md_cell(f.get("description"), default="")
        cap = _md_cell(f.get("caption"), default="—")
        rows.append(f"| `{fid}` | `{ref}` | `{src}` | {rev} | {desc} | {cap} |")
        crop_rel = f.get("crop")
        if crop_rel:
            crop_path = base_dir / crop_rel
            if crop_path.is_file():
                raw_desc = (f.get("description") or "").replace("\n", " ")
                label = f"{f.get('id', '')} (ref: {f.get('reference') or '—'}) — {raw_desc[:70]}"
                gallery_items.append((str(crop_path), label))
    return gallery_items, "\n".join(rows)


def format_tables_and_entries_markdown(ext_row: dict) -> str:
    sections: list[str] = []
    tables = ext_row.get("tables", [])
    entries = ext_row.get("catalog_entries", [])
    price_lists = ext_row.get("price_lists", [])
    symbols = ext_row.get("symbols", [])

    sections.append(f"#### Detected Tables (`{len(tables)}`)")
    if not tables:
        sections.append("*No general tables detected.*")
    else:
        for t in tables:
            score = f"{t['score']:.4f}" if t.get("score") is not None else "N/A"
            null_cells = sum(1 for c in t.get("cells", []) if c.get("bbox") is None)
            sections.append(
                f"**Table `{_md_inline(t.get('id'))}`** · Method: `{_md_inline(t.get('method'))}` · "
                f"BBox: `{_md_inline(t.get('bbox'))}` · "
                f"Structure score: `{score}` · Cells: `{len(t.get('cells', []))}` (null-bbox cells: `{null_cells}`)"
            )
            cell_rows = ["| Row | Col | Span | BBox | Text |", "|---:|---:|---|---|---|"]
            for c in t.get("cells", [])[:40]:
                txt = _md_cell(c.get("text"), default="—")
                span = f"{c.get('rowspan', 1)}×{c.get('colspan', 1)}"
                cell_rows.append(f"| {c['row']} | {c['column']} | {span} | `{_md_inline(c.get('bbox'))}` | {txt} |")
            sections.append("\n".join(cell_rows))

    sections.append(f"#### Structured Entries (`{len(entries)}`) & Price Lists (`{len(price_lists)}`)")
    if not entries:
        sections.append("*No structured item/price entries detected.*")
    else:
        erows = ["| ID | Item # | Product / Title | Measurements | Price | Currency | Fig Ref |", "|---|---|---|---|---|---|---|"]
        for e in entries[:50]:
            ms = ", ".join(m.get("text", "") for m in e.get("measurements", [])) or "—"
            erows.append(
                f"| `{_md_inline(e.get('id'))}` | `{_md_inline(e.get('item_number'), default='—')}` | "
                f"{_md_cell(e.get('product_name'), default='—')} | "
                f"{_md_cell(ms, default='—')} | `{_md_inline(e.get('price_text'), default='—')}` | "
                f"`{_md_inline(e.get('currency'), default='—')}` (`{_md_inline(e.get('currency_source'), default='—')}`) | "
                f"`{_md_inline(e.get('figure_reference'), default='—')}` |"
            )
        sections.append("\n".join(erows))

    sections.append(f"#### Detected Symbols (`{len(symbols)}`)")
    if not symbols:
        sections.append("*No isolated symbols detected.*")
    else:
        srows = ["| ID | Unicode | Adjacent Word | Score | Method | Review |", "|---|---|---|---|---|---|"]
        for s in symbols:
            sc = f"{s['score']:.4f}" if s.get("score") is not None else "N/A"
            srows.append(
                f"| `{_md_inline(s.get('id'))}` | `{_md_inline(s.get('unicode'), default='—')}` | "
                f"`{_md_inline(s.get('word'), default='—')}` | "
                f"`{sc}` | `{_md_inline(s.get('method'))}` | {'Yes' if s.get('review') else 'No'} |"
            )
        sections.append("\n".join(srows))

    return "\n\n".join(sections)


def _overlay_choices_from_map(overlay_map: dict[str, str]) -> list[tuple[str, str]]:
    choices = []
    for key, label in OVERLAY_LABELS:
        if key in overlay_map:
            choices.append((label, key))
    return choices


def _resolve_bundle_overlay_paths(meta: dict) -> dict[str, str]:
    bundle_dir = Path(meta["_bundle_dir"])
    out: dict[str, str] = {}
    for key, rel in (meta.get("overlays") or {}).items():
        candidate = bundle_dir / rel
        if candidate.is_file():
            out[key] = str(candidate.resolve())
    return out


def load_gallery_sample(
    selected_bundle_id: str | None,
    overlay_key: str | None,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
):
    samples = discover_gallery_samples(samples_dir)
    if not samples:
        empty_msg = (
            "### No Precomputed Gallery Samples Available\n\n"
            "No sample bundles were found in `assets/samples/`. This is expected if private local samples "
            "have not been exported yet.\n\n"
            "- Use **Tab 2 — Live Inference** to upload and process any document image immediately, or\n"
            "- Populate local precomputed samples from a pipeline workspace with:\n"
            "  `python -m scripts.export_gallery_samples --workspace <workspace_path>`"
        )
        return (
            gr.update(choices=[], value=None),
            gr.update(choices=ALL_OVERLAY_CHOICES, value=None),
            None,
            empty_msg,
            "*No sample loaded.*",
            [],
            "*No sample loaded.*",
            "*No sample loaded.*",
            "{}",
            None,
        )

    by_id = {m["bundle_id"]: m for m in samples}
    meta = by_id.get(selected_bundle_id) or samples[0]
    bundle_dir = Path(meta["_bundle_dir"])
    ext_row = load(meta["_json_path"])

    overlay_paths = _resolve_bundle_overlay_paths(meta)
    overlay_choices = _overlay_choices_from_map(overlay_paths)
    valid_keys = [k for _lbl, k in overlay_choices]
    chosen_overlay = overlay_key if overlay_key in valid_keys else (
        "figures" if "figures" in valid_keys and ext_row.get("figures") else (
            "ocr" if "ocr" in valid_keys else (valid_keys[0] if valid_keys else None)
        )
    )
    img_path = overlay_paths.get(chosen_overlay) if chosen_overlay else None

    source_note = (
        "Public synthetic demo fixture (precomputed; zero model inference triggered)."
        if meta.get("is_synthetic")
        else f"Local precomputed extraction artifact ({meta.get('category', 'Sample')}; zero model inference triggered)."
    )
    summary_md = format_summary_markdown(
        ext_row,
        latency_sec=meta.get("seconds"),
        source_note=source_note,
    )
    blocks_md = format_text_blocks_markdown(ext_row)
    fig_gallery, fig_md = format_figures_view(ext_row, bundle_dir)
    tables_md = format_tables_and_entries_markdown(ext_row)
    pretty_json = json.dumps(ext_row, ensure_ascii=False, indent=2)

    sample_choices = [(m["display_label"], m["bundle_id"]) for m in samples]
    return (
        gr.update(choices=sample_choices, value=meta["bundle_id"]),
        gr.update(choices=overlay_choices or ALL_OVERLAY_CHOICES, value=chosen_overlay),
        img_path,
        summary_md,
        blocks_md,
        fig_gallery,
        fig_md,
        tables_md,
        pretty_json,
        meta["_json_path"],
    )


def load_gallery_sample_with_state(
    selected_bundle_id: str | None,
    overlay_key: str | None,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
):
    res = load_gallery_sample(selected_bundle_id, overlay_key, samples_dir)
    samples = discover_gallery_samples(samples_dir)
    if not samples:
        return (*res, {})
    by_id = {m["bundle_id"]: m for m in samples}
    meta = by_id.get(selected_bundle_id) or samples[0]
    return (*res, _resolve_bundle_overlay_paths(meta))


def switch_overlay(overlay_key: str | None, overlay_state: dict | None):
    if not overlay_state or not overlay_key:
        return None
    return overlay_state.get(overlay_key)


def _sanitize_upload_filename(source_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", source_path.stem).strip("._") or "document"
    suffix = source_path.suffix.lower()
    return f"{stem}{suffix}"


def run_live_inference(
    uploaded_path: str | None,
    mode_name: str,
    timeout_seconds: int = 600,
    progress=None,
):
    """Execute the existing pipeline on an uploaded image in an isolated temp workspace."""
    if not uploaded_path:
        return (
            gr.update(choices=ALL_OVERLAY_CHOICES, value=None),
            {},
            None,
            "### Upload Required\nPlease upload a `.jpg`, `.jpeg`, `.png`, or `.webp` document image before running extraction.",
            "*No extraction results.*",
            [],
            "*No extraction results.*",
            "*No extraction results.*",
            "{}",
            None,
        )

    src = Path(uploaded_path)
    if not src.is_file():
        return (
            gr.update(choices=ALL_OVERLAY_CHOICES, value=None),
            {},
            None,
            f"### Upload Error\nUploaded file could not be read: `{_md_inline(src.name)}`.",
            "*No extraction results.*",
            [],
            "*No extraction results.*",
            "*No extraction results.*",
            "{}",
            None,
        )

    suffix = src.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return (
            gr.update(choices=ALL_OVERLAY_CHOICES, value=None),
            {},
            None,
            f"### Unsupported File Format (`{_md_inline(suffix or 'none')}`)\nSupported formats are `.jpg`, `.jpeg`, `.png`, and `.webp`.",
            "*No extraction results.*",
            [],
            "*No extraction results.*",
            "*No extraction results.*",
            "{}",
            None,
        )

    try:
        rgb_check = im.read(src)
        h, w = rgb_check.shape[:2]
        if h < 16 or w < 16:
            raise ValueError(f"Image dimensions ({w}×{h}) are too small for document analysis.")
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        return (
            gr.update(choices=ALL_OVERLAY_CHOICES, value=None),
            {},
            None,
            f"### Invalid or Corrupt Image\nFailed to decode image `{_md_inline(src.name)}`: `{_md_inline(type(exc).__name__)}: {_md_inline(exc)}`",
            "*No extraction results.*",
            [],
            "*No extraction results.*",
            "*No extraction results.*",
            "{}",
            None,
        )

    preset = MODE_PRESETS.get(mode_name) or next(iter(MODE_PRESETS.values()))
    timeout_val = max(15, min(1800, int(timeout_seconds or 600)))

    session_root = Path(tempfile.mkdtemp(prefix=_TEMP_PREFIX))
    _register_temp_dir(session_root)
    in_dir = session_root / "input"
    ws_dir = session_root / "workspace"
    in_dir.mkdir(parents=True, exist_ok=True)
    safe_name = _sanitize_upload_filename(src)
    shutil.copy2(src, in_dir / safe_name)

    cfg = Config(
        input_dir=str(in_dir),
        output_dir=str(ws_dir),
        mode="full",
        device=_DEFAULT_DEVICE,
        cpu_threads=_DEFAULT_CPU_THREADS,
        enable_mkldnn=_DEFAULT_ENABLE_MKLDNN,
        variants=preset["variants"],
        region_limit=preset["region_limit"],
        timeout=timeout_val,
        max_retries=1,
        package_handover=False,
        save_intermediate=False,
        visualize=True,
    )

    if progress is not None:
        progress(0.03, desc="Acquiring OCR & layout engine...")

    def _on_stage(stage_name: str, stage_idx: int, total_stages: int) -> None:
        if progress is None:
            return
        frac = 0.08 + 0.84 * (stage_idx / max(1, total_stages))
        progress(frac, desc=f"Executing pipeline stage: {stage_name}")

    global _SHARED_ENGINES, _SHARED_ENGINE_KEY
    desired_key = (cfg.device, cfg.enable_mkldnn, cfg.cpu_threads)
    t0 = time.perf_counter()
    init_elapsed = 0.0
    try:
        with _ENGINE_LOCK:
            if _SHARED_ENGINES is not None and _SHARED_ENGINE_KEY != desired_key:
                _SHARED_ENGINES.close()
                _SHARED_ENGINES = None
                _SHARED_ENGINE_KEY = None
            had_models = bool(_SHARED_ENGINES and _SHARED_ENGINES.loaded)
            if _SHARED_ENGINES is None:
                _SHARED_ENGINES = Engines(cfg)
                _SHARED_ENGINE_KEY = desired_key
            else:
                # Point engine artifact output to this request's isolated temp workspace
                # while keeping loaded predictors cached in memory.
                _SHARED_ENGINES.c = cfg
                _SHARED_ENGINES.disabled.clear()
            cost_before = sum(_SHARED_ENGINES.cost.values())
            run_pipeline(cfg, engine=_SHARED_ENGINES, progress_callback=_on_stage)
            cost_after = sum(_SHARED_ENGINES.cost.values())
            init_elapsed = 0.0 if had_models and cost_after == cost_before else max(0.0, cost_after - cost_before)
    except Exception as exc:
        return (
            gr.update(choices=ALL_OVERLAY_CHOICES, value=None),
            {},
            None,
            f"### Pipeline Execution Failed\n`{_md_inline(type(exc).__name__)}: {_md_inline(exc)}`",
            "*No extraction results.*",
            [],
            "*No extraction results.*",
            "*No extraction results.*",
            "{}",
            None,
        )

    wall_elapsed = time.perf_counter() - t0
    if progress is not None:
        progress(0.96, desc="Formatting structured results...")

    ext_path = ws_dir / "outputs/extracted_pages.jsonl"
    if not ext_path.is_file():
        return (
            gr.update(choices=ALL_OVERLAY_CHOICES, value=None),
            {},
            None,
            "### Extraction Incomplete\nNo `extracted_pages.jsonl` output was generated.",
            "*No extraction results.*",
            [],
            "*No extraction results.*",
            "*No extraction results.*",
            "{}",
            None,
        )

    ext_row = records(ext_path)[0]
    pid = ext_row["page_id"]
    out_dir = ws_dir / "outputs"
    json_download = out_dir / "pages" / f"{pid}.json"

    overlay_paths: dict[str, str] = {}
    if ext_row.get("image") and (out_dir / ext_row["image"]).is_file():
        overlay_paths["original"] = str((out_dir / ext_row["image"]).resolve())
    vis_dir = out_dir / "visualizations"
    for key, _lbl in OVERLAY_LABELS:
        if key == "original":
            continue
        p_vis = vis_dir / f"{pid}_{key}.png"
        if p_vis.is_file():
            overlay_paths[key] = str(p_vis.resolve())

    choices = _overlay_choices_from_map(overlay_paths)
    valid_keys = [k for _lbl, k in choices]
    default_key = (
        "ocr"
        if "ocr" in valid_keys
        else ("layout" if "layout" in valid_keys else (valid_keys[0] if valid_keys else None))
    )
    default_img = overlay_paths.get(default_key) if default_key else None

    summary_md = format_summary_markdown(
        ext_row,
        latency_sec=wall_elapsed,
        init_sec=init_elapsed,
        mode_label=mode_name,
        source_note=f"Live inference in isolated workspace {ws_dir.name} (existing datasets untouched).",
    )
    blocks_md = format_text_blocks_markdown(ext_row)
    fig_gallery, fig_md = format_figures_view(ext_row, out_dir)
    tables_md = format_tables_and_entries_markdown(ext_row)
    pretty_json = json.dumps(ext_row, ensure_ascii=False, indent=2)

    return (
        gr.update(choices=choices or ALL_OVERLAY_CHOICES, value=default_key),
        overlay_paths,
        default_img,
        summary_md,
        blocks_md,
        fig_gallery,
        fig_md,
        tables_md,
        pretty_json,
        str(json_download.resolve()) if json_download.is_file() else None,
    )


def build_app(samples_dir: Path = DEFAULT_SAMPLES_DIR) -> gr.Blocks:
    _prune_stale_temp_dirs()
    samples_dir = Path(samples_dir)
    initial_samples = discover_gallery_samples(samples_dir)
    initial_choices = [(m["display_label"], m["bundle_id"]) for m in initial_samples]
    initial_id = initial_samples[0]["bundle_id"] if initial_samples else None
    initial_overlay_map = _resolve_bundle_overlay_paths(initial_samples[0]) if initial_samples else {}
    initial_overlay_key = (
        "ocr"
        if "ocr" in initial_overlay_map
        else (next(iter(initial_overlay_map)) if initial_overlay_map else "ocr")
    )

    with gr.Blocks(title="Document AI — Structured Layout, OCR & Table Extraction") as demo:
        gr.Markdown(
            "# Document AI — Layout, Multi-Variant OCR, Table & Figure Extraction\n"
            "Inspect verified precomputed extractions without loading models, or upload a document image "
            "for isolated local pipeline inference. *Local execution only; public sharing is disabled by default.*\n\n"
            + _runtime_banner_markdown()
        )

        with gr.Tabs():
            # ------------------------------------------------------------------
            # TAB 1 — Gallery & Precomputed Results (Zero Model Loading)
            # ------------------------------------------------------------------
            with gr.Tab("Gallery & Precomputed Results"):
                gallery_overlay_state = gr.State(initial_overlay_map)
                with gr.Row():
                    sample_dropdown = gr.Dropdown(
                        choices=initial_choices,
                        value=initial_id,
                        label="Precomputed Document Sample",
                        scale=3,
                    )
                    gallery_overlay = gr.Dropdown(
                        choices=ALL_OVERLAY_CHOICES,
                        value=initial_overlay_key,
                        label="Diagnostic Overlay Layer",
                        scale=2,
                    )
                    refresh_btn = gr.Button("Refresh Samples", scale=1)

                with gr.Row():
                    with gr.Column(scale=5):
                        gallery_image = gr.Image(
                            label="Document / Overlay View",
                            type="filepath",
                            interactive=False,
                            height=720,
                        )
                    with gr.Column(scale=6):
                        gallery_summary = gr.Markdown()
                        gallery_download = gr.File(
                            label="Download Structured ExtractedPage JSON",
                            interactive=False,
                        )
                        with gr.Tabs():
                            with gr.Tab("Text Blocks"):
                                gallery_blocks = gr.Markdown()
                            with gr.Tab("Figures & Descriptions"):
                                gallery_fig_crops = gr.Gallery(
                                    label="Extracted Figure Crops",
                                    columns=2,
                                    height=300,
                                )
                                gallery_fig_table = gr.Markdown()
                            with gr.Tab("Tables, Entries & Symbols"):
                                gallery_tables = gr.Markdown()
                            with gr.Tab("Structured JSON"):
                                gallery_json = gr.Code(
                                    language="json",
                                    label="ExtractedPage JSON (Schema v1.0)",
                                    lines=24,
                                )

                gallery_outputs = [
                    sample_dropdown,
                    gallery_overlay,
                    gallery_image,
                    gallery_summary,
                    gallery_blocks,
                    gallery_fig_crops,
                    gallery_fig_table,
                    gallery_tables,
                    gallery_json,
                    gallery_download,
                    gallery_overlay_state,
                ]

                def _on_sample_change(selected_bundle_id: str | None):
                    return load_gallery_sample_with_state(selected_bundle_id, None, samples_dir)

                sample_dropdown.change(
                    _on_sample_change,
                    inputs=[sample_dropdown],
                    outputs=gallery_outputs,
                    api_name="load_sample",
                )
                gallery_overlay.change(
                    switch_overlay,
                    inputs=[gallery_overlay, gallery_overlay_state],
                    outputs=[gallery_image],
                    api_name="switch_gallery_overlay",
                )
                refresh_btn.click(
                    _on_sample_change,
                    inputs=[sample_dropdown],
                    outputs=gallery_outputs,
                    api_name=False,
                )
                demo.load(
                    _on_sample_change,
                    inputs=[sample_dropdown],
                    outputs=gallery_outputs,
                    api_name=False,
                )

            # ------------------------------------------------------------------
            # TAB 2 — Live Inference (Lazy Engine Load, Isolated Temp Workspace)
            # ------------------------------------------------------------------
            with gr.Tab("Live Inference"):
                live_overlay_state = gr.State({})
                with gr.Row():
                    with gr.Column(scale=5):
                        upload_input = gr.Image(
                            label="Upload Document Image (.jpg, .jpeg, .png, .webp)",
                            type="filepath",
                            sources=["upload"],
                            height=320,
                        )
                        mode_radio = gr.Radio(
                            choices=list(MODE_PRESETS.keys()),
                            value="Fast Mode (Single-Variant OCR)",
                            label="Processing Configuration",
                        )
                        timeout_slider = gr.Slider(
                            minimum=30,
                            maximum=1200,
                            value=600,
                            step=30,
                            label="Per-Stage Timeout (seconds)",
                        )
                        run_btn = gr.Button("Run Document Extraction", variant="primary")
                        live_overlay_select = gr.Dropdown(
                            choices=ALL_OVERLAY_CHOICES,
                            value="ocr",
                            label="Annotated Output Layer",
                        )
                        live_output_image = gr.Image(
                            label="Annotated Extraction Output",
                            type="filepath",
                            interactive=False,
                            height=560,
                        )

                    with gr.Column(scale=6):
                        live_summary = gr.Markdown(
                            "### Ready for Live Inference\n"
                            "Upload a document image and click **Run Document Extraction**. "
                            "Models load lazily on the first request and stay cached for subsequent runs."
                        )
                        live_download = gr.File(
                            label="Download Structured ExtractedPage JSON",
                            interactive=False,
                        )
                        with gr.Tabs():
                            with gr.Tab("Text Blocks"):
                                live_blocks = gr.Markdown("*Run inference to inspect ordered text blocks.*")
                            with gr.Tab("Figures & Descriptions"):
                                live_fig_crops = gr.Gallery(
                                    label="Extracted Figure Crops",
                                    columns=2,
                                    height=300,
                                )
                                live_fig_table = gr.Markdown("*Run inference to inspect extracted figures.*")
                            with gr.Tab("Tables, Entries & Symbols"):
                                live_tables = gr.Markdown("*Run inference to inspect tables, entries, and symbols.*")
                            with gr.Tab("Structured JSON"):
                                live_json = gr.Code(
                                    language="json",
                                    label="ExtractedPage JSON (Schema v1.0)",
                                    value="{}",
                                    lines=24,
                                )

                run_btn.click(
                    run_live_inference,
                    inputs=[upload_input, mode_radio, timeout_slider],
                    outputs=[
                        live_overlay_select,
                        live_overlay_state,
                        live_output_image,
                        live_summary,
                        live_blocks,
                        live_fig_crops,
                        live_fig_table,
                        live_tables,
                        live_json,
                        live_download,
                    ],
                    api_name="run_extraction",
                )
                live_overlay_select.change(
                    switch_overlay,
                    inputs=[live_overlay_select, live_overlay_state],
                    outputs=[live_output_image],
                    api_name="switch_live_overlay",
                )

    return demo


def main():
    global _DEFAULT_DEVICE, _DEFAULT_CPU_THREADS, _DEFAULT_ENABLE_MKLDNN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="Local bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Local server port (default 7860; 0 picks free port)")
    parser.add_argument("--samples-dir", default=str(DEFAULT_SAMPLES_DIR))
    parser.add_argument(
        "--device",
        choices=["auto", "gpu", "cpu"],
        default="auto",
        help="Runtime device selection (default: auto GPU-first with CPU fallback)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Explicit CPU inference thread count (defaults to physical core count)",
    )
    parser.add_argument(
        "--no-mkldnn",
        action="store_true",
        help="Disable oneDNN / MKL-DNN CPU acceleration",
    )
    args = parser.parse_args()
    _DEFAULT_DEVICE = args.device
    _DEFAULT_CPU_THREADS = args.cpu_threads
    _DEFAULT_ENABLE_MKLDNN = not args.no_mkldnn

    resolved_port = _resolve_server_port(args.host, args.port)
    samples_path = Path(args.samples_dir).resolve()
    allowed = [str(samples_path)]
    app = build_app(samples_path)
    try:
        app.launch(
            server_name=args.host,
            server_port=resolved_port,
            share=False,
            allowed_paths=allowed,
        )
    finally:
        reset_shared_engines()


if __name__ == "__main__":
    main()
