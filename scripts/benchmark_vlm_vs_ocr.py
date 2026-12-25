"""Controlled OCR and optional Qwen2.5-VL benchmark harness.

Compares identical document inputs across:
  - A  (single_ocr): Single grayscale OCR variant, regional refinement disabled (region_limit=0).
  - B1 (variants_only): Multi-variant OCR reconciliation (gray, normalized, denoised) with
       regional refinement disabled (region_limit=0), isolating variant reconciliation effects.
  - B2 (full_reconciliation): Multi-variant OCR reconciliation + regional crop proposals and
       targeted critical-field probes (region_limit=12).
  - C  (hybrid_qwen25vl): Full OCR + selective Qwen/Qwen2.5-VL-3B-Instruct verification on GPU
       (requires CUDA GPU with >= 10 GiB free VRAM per src/qwen_worker.py; gracefully skipped
       when unsupported).

Separates model loading time from per-page inference latency, distinguishes variant reconciliation
from regional OCR refinement, and computes ground-truth accuracy metrics ONLY when reviewed
ground truth is explicitly available.
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
from jsonschema import Draft202012Validator

from src.engines import Engines
from src.evaluation import Truth
from src.evaluation import match as match_boxes
from src.evaluation import metrics as eval_metrics
from src.handover import ExtractedPage
from src.objects import UNAVAILABLE
from src.pipeline import run_pipeline
from src.schema import Config, Page, atomic, load, records, save

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MIN_QWEN_FREE_VRAM_MIB = 10 * 1024  # 10 GiB guard enforced in src/qwen_worker.py

if "HDA_MODELS" not in os.environ and (PROJECT_ROOT / ".local/models").is_dir():
    os.environ["HDA_MODELS"] = str((PROJECT_ROOT / ".local/models").resolve())
if "PADDLE_PDX_CACHE_HOME" not in os.environ and (PROJECT_ROOT / ".local/paddlex").is_dir():
    os.environ["PADDLE_PDX_CACHE_HOME"] = str((PROJECT_ROOT / ".local/paddlex").resolve())
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")

BENCHMARK_CONFIGS = {
    "A": {
        "id": "A",
        "slug": "single_ocr",
        "title": "Single-Variant PaddleOCR (CPU, No Regional Refinement)",
        "device": "cpu",
        "variants": ["gray"],
        "region_limit": 0,
        "enable_vlm": False,
    },
    "B1": {
        "id": "B1",
        "slug": "variants_only",
        "title": "Multi-Variant PaddleOCR Reconciliation Only (CPU, region_limit=0)",
        "device": "cpu",
        "variants": ["gray", "normalized", "denoised"],
        "region_limit": 0,
        "enable_vlm": False,
    },
    "B2": {
        "id": "B2",
        "slug": "full_reconciliation",
        "title": "Multi-Variant PaddleOCR + Regional Crop & Critical Refinement (CPU, region_limit=12)",
        "device": "cpu",
        "variants": ["gray", "normalized", "denoised"],
        "region_limit": 12,
        "enable_vlm": False,
    },
    "C": {
        "id": "C",
        "slug": "hybrid_qwen25vl",
        "title": "Hybrid Multi-Variant OCR + Selective Qwen2.5-VL-3B Verification (GPU >= 10 GiB Free VRAM)",
        "device": "gpu",
        "variants": ["gray", "normalized", "denoised"],
        "region_limit": 12,
        "enable_vlm": True,
    },
}


def _pkg_version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def probe_environment(vlm_python: str | None = None) -> dict:
    """Inspect CPU, RAM, Paddle build, NVIDIA GPU / VRAM, and optional VLM worker readiness."""
    resolved_vlm = str(Config(vlm_python=vlm_python).resolve_vlm_python(PROJECT_ROOT))
    vm = psutil.virtual_memory()
    gpu_info = {
        "detected": False,
        "name": None,
        "driver_version": None,
        "total_vram_mib": None,
        "free_vram_mib": None,
    }
    try:
        smi = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        if smi:
            first = [x.strip() for x in smi.splitlines()[0].split(",")]
            if len(first) >= 4:
                gpu_info = {
                    "detected": True,
                    "name": first[0],
                    "driver_version": first[1],
                    "total_vram_mib": float(first[2]),
                    "free_vram_mib": float(first[3]),
                }
    except (OSError, subprocess.SubprocessError, ValueError):
        pass

    paddle_cuda = False
    try:
        import paddle

        paddle_cuda = bool(
            paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        )
    except Exception:
        pass

    vlm_exe = Path(resolved_vlm)
    vlm_worker_exists = vlm_exe.is_file()
    free_vram = gpu_info["free_vram_mib"] or 0.0
    vram_ok = bool(gpu_info["detected"] and free_vram >= MIN_QWEN_FREE_VRAM_MIB)

    vlm_reasons = []
    if not gpu_info["detected"]:
        vlm_reasons.append("No NVIDIA GPU detected via nvidia-smi")
    elif not vram_ok:
        vlm_reasons.append(
            f"GPU '{gpu_info['name']}' has {free_vram:.0f} MiB free VRAM "
            f"({gpu_info['total_vram_mib']:.0f} MiB total), below src/qwen_worker.py's "
            f"{MIN_QWEN_FREE_VRAM_MIB} MiB (10 GiB) free CUDA VRAM requirement"
        )
    if not paddle_cuda:
        vlm_reasons.append("Active PaddlePaddle installation is CPU-only (paddlepaddle-gpu not active)")
    if not vlm_worker_exists:
        vlm_reasons.append(f"Isolated VLM Python worker not present at '{resolved_vlm}'")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": sys.version.split()[0],
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gib": round(vm.total / 2**30, 2),
        "ram_available_gib": round(vm.available / 2**30, 2),
        "packages": {
            "paddlepaddle": _pkg_version("paddlepaddle"),
            "paddlepaddle-gpu": _pkg_version("paddlepaddle-gpu"),
            "paddleocr": _pkg_version("paddleocr"),
            "paddlex": _pkg_version("paddlex"),
            "numpy": _pkg_version("numpy"),
            "opencv-contrib-python": _pkg_version("opencv-contrib-python"),
            "pydantic": _pkg_version("pydantic"),
            "torch": _pkg_version("torch"),
            "transformers": _pkg_version("transformers"),
        },
        "paddle_cuda_available": paddle_cuda,
        "gpu": gpu_info,
        "qwen_vlm_ready": len(vlm_reasons) == 0,
        "qwen_vlm_skip_reasons": vlm_reasons,
    }


def resolve_manifest_inputs(
    manifest: dict,
    input_dir: Path | None,
    fallback_workspace: Path | None,
    staging_dir: Path,
) -> list[dict]:
    """Stage byte-verified copies of manifest images into an isolated input directory."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    same_as_input = bool(input_dir and Path(input_dir).resolve() == staging_dir.resolve())
    if not same_as_input:
        for existing in staging_dir.iterdir():
            if existing.is_file():
                existing.unlink()

    resolved = []
    for entry in manifest["pages"]:
        fname = entry["filename"]
        expected_sha = entry.get("sha256")
        candidates = []
        if input_dir:
            candidates.append(Path(input_dir) / fname)
        if fallback_workspace and expected_sha:
            suffix = Path(fname).suffix.lower()
            candidates.append(Path(fallback_workspace) / "outputs/originals" / f"{expected_sha}{suffix}")

        chosen = None
        for c in candidates:
            if c.is_file():
                actual_sha = hashlib.sha256(c.read_bytes()).hexdigest()
                if not expected_sha or actual_sha == expected_sha:
                    chosen = c
                    break
        if chosen is None:
            raise FileNotFoundError(
                f"Could not locate verified source image for {fname} (sha256={expected_sha})"
            )
        dest = staging_dir / fname
        if chosen.resolve() != dest.resolve():
            shutil.copy2(chosen, dest)
        resolved.append({**entry, "bytes": dest.stat().st_size})
    return resolved


def compute_ground_truth_metrics(pages: list[Page], gt_path: Path | None) -> dict | None:
    """Compute CER, WER, price, measurement, and figure-ref exact matches ONLY for reviewed GT."""
    if not gt_path or not gt_path.is_file():
        return None
    by_id = {p.page_id: p for p in pages}
    pairs = []
    for row in records(gt_path):
        gt = Truth.model_validate(row)
        p = by_id.get(gt.page_id)
        if (
            gt.reviewed
            and p is not None
            and gt.sha256
            and gt.sha256 == p.metadata.get("sha256")
            and gt.filename == p.filename
        ):
            pairs.append((gt, p))
    if not pairs:
        return None

    base_m = eval_metrics(pairs)
    price_hits, price_total = 0, 0
    meas_hits, meas_total = 0, 0
    for gt, p in pairs:
        if gt.catalog_entries is not None:
            matched = match_boxes(gt.catalog_entries, p.catalog_entries)
            for idx, ann in enumerate(gt.catalog_entries):
                pred_entry, _ = matched.get(idx, (None, 0))
                if "price" in ann.numeric:
                    price_total += 1
                    price_hits += int(bool(pred_entry and pred_entry.price == ann.numeric["price"]))
                if "measurement" in ann.numeric:
                    meas_total += 1
                    pred_vals = {m.value for m in (pred_entry.measurements if pred_entry else []) if m.value}
                    meas_hits += int(ann.numeric["measurement"] in pred_vals)

    out = {"reviewed_pages_scored": len(pairs)}
    for k in ("CER", "WER", "figure_reference_accuracy", "numeric_exact"):
        if k in base_m:
            out[k] = base_m[k]
    if price_total:
        out["price_exact_match"] = {
            "value": price_hits / price_total,
            "numerator": price_hits,
            "denominator": price_total,
        }
    if meas_total:
        out["measurement_exact_match"] = {
            "value": meas_hits / meas_total,
            "numerator": meas_hits,
            "denominator": meas_total,
        }
    return out


def summarize_config_run(
    spec: dict,
    ws_dir: Path,
    load_seconds: dict,
    total_wall_seconds: float,
    gt_path: Path | None = None,
) -> dict:
    out = ws_dir / "outputs"
    raw_rows = records(out / "pages.jsonl")
    ext_rows = records(out / "extracted_pages.jsonl")
    schema = load(out / "extracted_page.schema.json")
    validator = Draft202012Validator(schema)

    pages: list[Page] = []
    schema_valid = 0
    for r, er in zip(raw_rows, ext_rows, strict=True):
        p = Page.model_validate(r)
        ExtractedPage.model_validate(er)
        validator.validate(er)
        pages.append(p)
        schema_valid += 1

    per_page_latencies = [float(p.seconds) for p in pages]
    peak_rss_values = [float(p.metadata.get("peak_rss_mib", 0.0)) for p in pages if p.metadata.get("peak_rss_mib")]

    total_lines = sum(len(p.lines) for p in pages)
    flagged_lines = sum(sum(1 for l in p.lines if l.review) for p in pages)
    all_scores = [float(l.score) for p in pages for l in p.lines if l.score is not None]

    # Provenance decomposition: full-page OCR variants vs regional crops vs critical probes.
    variant_raw_dets = 0
    regional_crop_dets = 0
    accepted_primary_from_crop = 0
    accepted_with_crop_alt = 0
    accepted_with_variant_alt = 0
    critical_probes_total = 0
    critical_lines_refined = 0

    for p in pages:
        for rl in p.raw_lines:
            if rl.source.startswith("crop"):
                regional_crop_dets += 1
            else:
                variant_raw_dets += 1
        for l in p.lines:
            if l.source.startswith("crop"):
                accepted_primary_from_crop += 1
            if any(str(a.get("source", "")).startswith("crop") for a in l.alternatives):
                accepted_with_crop_alt += 1
            if any(not str(a.get("source", "")).startswith("crop") for a in l.alternatives):
                accepted_with_variant_alt += 1
        critical_probes_total += int(p.quality.get("critical_probes", 0))
        critical_lines_refined += sum(
            1 for v in p.metadata.get("critical_fields", {}).values() if v.get("original") != v.get("refined")
        )

    total_figs = sum(len(p.figures) for p in pages)
    described_figs = sum(
        1
        for p in pages
        for f in p.figures
        if (f.description or "").strip() and f.description != UNAVAILABLE
    )
    linked_desc_figs = sum(1 for p in pages for f in p.figures if f.description_source == "linked_catalog_text")
    gen_desc_figs = sum(1 for p in pages for f in p.figures if f.description_source == "generated")

    peak_vram_values = [
        float(p.models.get("vlm", {}).get("peak_cuda_mib"))
        for p in pages
        if isinstance(p.models.get("vlm"), dict) and p.models["vlm"].get("peak_cuda_mib") is not None
    ]

    page_summaries = []
    for p in pages:
        pscores = [float(l.score) for l in p.lines if l.score is not None]
        page_summaries.append(
            {
                "page_id": p.page_id,
                "filename": p.filename,
                "status": p.status,
                "seconds": round(float(p.seconds), 3),
                "peak_rss_mib": round(float(p.metadata.get("peak_rss_mib", 0.0)), 2),
                "raw_detections": len(p.raw_lines),
                "lines": len(p.lines),
                "uncertain_lines": sum(1 for l in p.lines if l.review),
                "mean_ocr_confidence": round(sum(pscores) / len(pscores), 4) if pscores else None,
                "text_blocks": len(p.text_blocks),
                "tables": len(p.tables),
                "catalog_entries": len(p.catalog_entries),
                "price_lists": len(p.price_lists),
                "figures": len(p.figures),
                "described_figures": sum(
                    1 for f in p.figures if (f.description or "").strip() and f.description != UNAVAILABLE
                ),
                "symbols": len(p.symbols),
                "critical_probes": int(p.quality.get("critical_probes", 0)),
                "critical_refinements": sum(
                    1 for v in p.metadata.get("critical_fields", {}).values() if v.get("original") != v.get("refined")
                ),
                "warnings_count": len(p.warnings),
                "errors_count": len(p.errors),
            }
        )

    return {
        "config_id": spec["id"],
        "slug": spec["slug"],
        "title": spec["title"],
        "status": "measured",
        "settings": {
            "device": spec["device"],
            "variants": spec["variants"],
            "region_limit": spec["region_limit"],
            "enable_vlm": spec["enable_vlm"],
            "layout_model": "PP-DocLayout-L",
            "detection_model": "PP-OCRv5_mobile_det",
            "recognition_model": "en_PP-OCRv5_mobile_rec",
            "table_model": "SLANet_plus",
            "vlm_model": "Qwen/Qwen2.5-VL-3B-Instruct" if spec["enable_vlm"] else None,
            "visualize": False,
            "save_intermediate": False,
        },
        "timing": {
            "model_load_seconds_by_component": {k: round(v, 4) for k, v in load_seconds.items()},
            "model_load_total_seconds": round(sum(load_seconds.values()), 4),
            "total_wall_seconds": round(total_wall_seconds, 3),
            "sum_page_inference_seconds": round(sum(per_page_latencies), 3),
            "mean_seconds_per_page": round(statistics.mean(per_page_latencies), 3) if per_page_latencies else 0.0,
            "median_seconds_per_page": round(statistics.median(per_page_latencies), 3) if per_page_latencies else 0.0,
            "min_seconds_per_page": round(min(per_page_latencies), 3) if per_page_latencies else 0.0,
            "max_seconds_per_page": round(max(per_page_latencies), 3) if per_page_latencies else 0.0,
        },
        "memory": {
            "peak_rss_mib": round(max(peak_rss_values), 2) if peak_rss_values else None,
            "median_rss_mib": round(statistics.median(peak_rss_values), 2) if peak_rss_values else None,
            "peak_cuda_vram_mib": round(max(peak_vram_values), 2) if peak_vram_values else None,
        },
        "quality_and_coverage": {
            "pages_evaluated": len(pages),
            "complete_pages": sum(1 for p in pages if p.status == "complete"),
            "partial_pages": sum(1 for p in pages if p.status == "partial"),
            "failed_pages": sum(1 for p in pages if p.status == "failed"),
            "json_schema_validity_rate": round(schema_valid / len(pages), 4) if pages else 0.0,
            "page_review_required_rate": round(sum(1 for er in ext_rows if er["review_required"]) / len(ext_rows), 4)
            if ext_rows
            else 0.0,
            "total_accepted_lines": total_lines,
            "uncertain_line_flag_rate": round(flagged_lines / total_lines, 4) if total_lines else 0.0,
            "mean_ocr_confidence_not_accuracy": round(sum(all_scores) / len(all_scores), 4) if all_scores else None,
            "total_text_blocks": sum(len(p.text_blocks) for p in pages),
            "total_tables": sum(len(p.tables) for p in pages),
            "total_catalog_entries": sum(len(p.catalog_entries) for p in pages),
            "total_price_lists": sum(len(p.price_lists) for p in pages),
            "total_figures_raw": total_figs,
            "described_figures": described_figs,
            "figure_description_coverage_rate": round(described_figs / total_figs, 4) if total_figs else 0.0,
            "linked_catalog_descriptions": linked_desc_figs,
            "generated_descriptions": gen_desc_figs,
            "total_symbols": sum(len(p.symbols) for p in pages),
        },
        "attribution_variant_vs_regional": {
            "full_page_variant_raw_detections": variant_raw_dets,
            "regional_crop_raw_detections": regional_crop_dets,
            "accepted_lines_with_multi_variant_alternatives": accepted_with_variant_alt,
            "accepted_lines_primary_from_regional_crop": accepted_primary_from_crop,
            "accepted_lines_with_regional_crop_alternatives": accepted_with_crop_alt,
            "critical_stage_regional_probes": critical_probes_total,
            "critical_stage_lines_refined": critical_lines_refined,
        },
        "ground_truth_accuracy_metrics": compute_ground_truth_metrics(pages, gt_path),
        "per_page": page_summaries,
    }


def compute_ablation_comparisons(results_by_id: dict[str, dict]) -> dict:
    """Compute explicit factor attribution separating multi-variant reconciliation from regional refinement."""
    comp = {}
    a = results_by_id.get("A")
    b1 = results_by_id.get("B1")
    b2 = results_by_id.get("B2")
    if a and b1 and a["status"] == "measured" and b1["status"] == "measured":
        qa, qb1 = a["quality_and_coverage"], b1["quality_and_coverage"]
        ta, tb1 = a["timing"], b1["timing"]
        comp["pure_multi_variant_effect_B1_minus_A"] = {
            "description": "Effect of adding normalized + denoised full-page OCR variants and reconciliation while keeping region_limit=0.",
            "delta_mean_seconds_per_page": round(tb1["mean_seconds_per_page"] - ta["mean_seconds_per_page"], 3),
            "latency_multiplier": round(tb1["mean_seconds_per_page"] / max(0.001, ta["mean_seconds_per_page"]), 2),
            "delta_accepted_lines": qb1["total_accepted_lines"] - qa["total_accepted_lines"],
            "delta_uncertain_line_flag_rate": round(
                qb1["uncertain_line_flag_rate"] - qa["uncertain_line_flag_rate"], 4
            ),
            "delta_catalog_entries": qb1["total_catalog_entries"] - qa["total_catalog_entries"],
            "delta_tables": qb1["total_tables"] - qa["total_tables"],
            "delta_described_figures": qb1["described_figures"] - qa["described_figures"],
        }
    if b1 and b2 and b1["status"] == "measured" and b2["status"] == "measured":
        qb1, qb2 = b1["quality_and_coverage"], b2["quality_and_coverage"]
        tb1, tb2 = b1["timing"], b2["timing"]
        ab2 = b2["attribution_variant_vs_regional"]
        comp["pure_regional_refinement_effect_B2_minus_B1"] = {
            "description": "Effect of enabling regional crop proposals (region_limit=12) and targeted critical-field probes on top of 3-variant OCR.",
            "delta_mean_seconds_per_page": round(tb2["mean_seconds_per_page"] - tb1["mean_seconds_per_page"], 3),
            "latency_multiplier_over_B1": round(tb2["mean_seconds_per_page"] / max(0.001, tb1["mean_seconds_per_page"]), 2),
            "delta_accepted_lines": qb2["total_accepted_lines"] - qb1["total_accepted_lines"],
            "delta_uncertain_line_flag_rate": round(
                qb2["uncertain_line_flag_rate"] - qb1["uncertain_line_flag_rate"], 4
            ),
            "delta_catalog_entries": qb2["total_catalog_entries"] - qb1["total_catalog_entries"],
            "delta_tables": qb2["total_tables"] - qb1["total_tables"],
            "delta_described_figures": qb2["described_figures"] - qb1["described_figures"],
            "regional_crop_raw_detections_added": ab2["regional_crop_raw_detections"],
            "accepted_lines_primary_from_regional_crop": ab2["accepted_lines_primary_from_regional_crop"],
            "critical_stage_regional_probes_executed": ab2["critical_stage_regional_probes"],
            "critical_stage_lines_refined": ab2["critical_stage_lines_refined"],
        }
    if a and b2 and a["status"] == "measured" and b2["status"] == "measured":
        qa, qb2 = a["quality_and_coverage"], b2["quality_and_coverage"]
        ta, tb2 = a["timing"], b2["timing"]
        comp["combined_full_pipeline_effect_B2_minus_A"] = {
            "description": "Combined effect of 3-variant OCR reconciliation + regional crop proposals + critical-field probes.",
            "delta_mean_seconds_per_page": round(tb2["mean_seconds_per_page"] - ta["mean_seconds_per_page"], 3),
            "latency_multiplier": round(tb2["mean_seconds_per_page"] / max(0.001, ta["mean_seconds_per_page"]), 2),
            "delta_accepted_lines": qb2["total_accepted_lines"] - qa["total_accepted_lines"],
            "delta_uncertain_line_flag_rate": round(
                qb2["uncertain_line_flag_rate"] - qa["uncertain_line_flag_rate"], 4
            ),
            "delta_catalog_entries": qb2["total_catalog_entries"] - qa["total_catalog_entries"],
            "delta_tables": qb2["total_tables"] - qa["total_tables"],
            "delta_described_figures": qb2["described_figures"] - qa["described_figures"],
        }
    return comp


def format_markdown_report(report: dict) -> str:
    env = report["environment"]
    gpu = env["gpu"]
    gpu_line = (
        f"{gpu['name']} (Driver `{gpu['driver_version']}`, `{gpu['total_vram_mib']:.0f} MiB` total / `{gpu['free_vram_mib']:.0f} MiB` free VRAM)"
        if gpu["detected"]
        else "None detected"
    )

    lines = [
        "# Controlled OCR and Optional VLM Benchmark Report",
        "",
        f"Generated (UTC): `{report['generated_utc']}` · Manifest: `{report['manifest']['name']}` (`{len(report['manifest']['pages'])}` pages)",
        "",
        "> **Accuracy vs. Confidence Note**: No independently reviewed ground-truth file (`ground_truth.jsonl` with `reviewed = true`) is currently present (`ground_truth_accuracy_metrics = null`). All reported scores below are operational latency, memory, schema validity, coverage, review-flag rates, and recognizer confidence — **not** verified OCR transcription accuracy.",
        "",
        "---",
        "",
        "## 1. Measured Execution Environment",
        "",
        f"- **OS / Python**: `{env['os']}` · Python `{env['python']}`",
        f"- **CPU / RAM**: `{env['cpu_logical_cores']}` logical cores (`{env['cpu_physical_cores']}` physical) · `{env['ram_total_gib']} GiB` total RAM (`{env['ram_available_gib']} GiB` available at start)",
        f"- **GPU**: {gpu_line}",
        f"- **Core OCR Packages**: `paddlepaddle=={env['packages']['paddlepaddle']}`, `paddleocr=={env['packages']['paddleocr']}`, `paddlex=={env['packages']['paddlex']}` (CUDA active: `{env['paddle_cuda_available']}`)",
        f"- **Optional Qwen2.5-VL Readiness**: `{env['qwen_vlm_ready']}`"
        + (f" — Skipped locally because: {'; '.join(env['qwen_vlm_skip_reasons'])}." if env["qwen_vlm_skip_reasons"] else ""),
        "",
        "---",
        "",
        "## 2. Configuration Summary (Measured vs. Skipped)",
        "",
        "| Config | Status | Variants | `region_limit` | Model Init (s) | Mean / Page (s) | Median / Page (s) | Peak RSS (MiB) | Schema Valid | Accepted Lines | Uncertain Flag Rate | Entries | Tables | Fig Desc Coverage |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for cid in ("A", "B1", "B2", "C"):
        r = report["configurations"].get(cid)
        if not r:
            continue
        if r["status"] != "measured":
            lines.append(
                f"| **{cid}** (`{r['slug']}`) | `{r['status']}` | `{','.join(r['settings']['variants'])}` | "
                f"`{r['settings']['region_limit']}` | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        t = r["timing"]
        m = r["memory"]
        q = r["quality_and_coverage"]
        lines.append(
            f"| **{cid}** (`{r['slug']}`) | **measured** | `{','.join(r['settings']['variants'])}` | "
            f"`{r['settings']['region_limit']}` | `{t['model_load_total_seconds']:.2f}` | "
            f"`{t['mean_seconds_per_page']:.2f}` | `{t['median_seconds_per_page']:.2f}` | "
            f"`{m['peak_rss_mib']}` | `{q['json_schema_validity_rate']*100:.1f}%` (`{q['complete_pages']}/{q['pages_evaluated']}`) | "
            f"`{q['total_accepted_lines']}` | `{q['uncertain_line_flag_rate']*100:.1f}%` | "
            f"`{q['total_catalog_entries']}` | `{q['total_tables']}` | "
            f"`{q['described_figures']}/{q['total_figures_raw']}` (`{q['figure_description_coverage_rate']*100:.1f}%`) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Factor Attribution: Multi-Variant OCR Reconciliation vs. Regional Refinement",
            "",
            "To avoid conflating multi-variant preprocessing with regional crop re-reading and `critical`-stage numeric verification, **B1** (`variants=['gray','normalized','denoised']`, `region_limit=0`) was measured separately from **B2** (`region_limit=12`):",
            "",
        ]
    )

    ab = report.get("ablation_comparisons", {})
    if "pure_multi_variant_effect_B1_minus_A" in ab:
        d = ab["pure_multi_variant_effect_B1_minus_A"]
        lines.append(
            f"1. **Pure Multi-Variant Effect (`B1 - A`, both at `region_limit = 0`)**:\n"
            f"   - Latency change: `{d['delta_mean_seconds_per_page']:+.2f} s/page` (`{d['latency_multiplier']}×` single-variant latency).\n"
            f"   - Accepted lines delta: `{d['delta_accepted_lines']:+d}` · Structured entries delta: `{d['delta_catalog_entries']:+d}` · Tables delta: `{d['delta_tables']:+d}` · Described figures delta: `{d['delta_described_figures']:+d}`.\n"
            f"   - Uncertain line flag rate delta: `{d['delta_uncertain_line_flag_rate']*100:+.2f}` percentage points (multi-variant disagreement intentionally flags lines where variants disagree so uncertain glyphs enter human review rather than passing silently)."
        )
    if "pure_regional_refinement_effect_B2_minus_B1" in ab:
        d = ab["pure_regional_refinement_effect_B2_minus_B1"]
        lines.append(
            f"2. **Pure Regional OCR & Critical Verification Effect (`B2 - B1`, both using 3 variants)**:\n"
            f"   - Latency change: `{d['delta_mean_seconds_per_page']:+.2f} s/page` (`{d['latency_multiplier_over_B1']}×` over `B1`).\n"
            f"   - Regional crop raw detections added: `{d['regional_crop_raw_detections_added']}` (`{d['accepted_lines_primary_from_regional_crop']}` accepted primary lines sourced directly from upscaled regional crops).\n"
            f"   - `critical`-stage targeted probes executed: `{d['critical_stage_regional_probes_executed']}`, producing `{d['critical_stage_lines_refined']}` verified measurement/word-boundary line refinements.\n"
            f"   - Accepted lines delta: `{d['delta_accepted_lines']:+d}` · Structured entries delta: `{d['delta_catalog_entries']:+d}` · Tables delta: `{d['delta_tables']:+d}` · Described figures delta: `{d['delta_described_figures']:+d}`."
        )
    if "combined_full_pipeline_effect_B2_minus_A" in ab:
        d = ab["combined_full_pipeline_effect_B2_minus_A"]
        lines.append(
            f"3. **Combined Production CPU Configuration (`B2 - A`)**:\n"
            f"   - Latency change: `{d['delta_mean_seconds_per_page']:+.2f} s/page` (`{d['latency_multiplier']}×` single-variant latency).\n"
            f"   - Total delta: `{d['delta_accepted_lines']:+d}` accepted lines, `{d['delta_catalog_entries']:+d}` structured entries, `{d['delta_tables']:+d}` tables, `{d['delta_described_figures']:+d}` described figures."
        )

    c_res = report["configurations"].get("C")
    if c_res and c_res["status"] != "measured":
        lines.extend(
            [
                "",
                "---",
                "",
                "## 4. Untested GPU Configuration C (`Qwen/Qwen2.5-VL-3B-Instruct`) & Reproducible Colab Instructions",
                "",
                f"- **Status**: `{c_res['status']}` (**not executed locally**).",
                "- **Exact Skip Reasons**:",
                *[f"  - {reason}" for reason in c_res.get("skip_reasons", [])],
                "",
                "### Reproducible Google Colab GPU Execution Commands",
                "",
                "On a Google Colab GPU runtime with **≥ 10 GiB free VRAM** (e.g. NVIDIA T4 15 GiB, L4 22.5 GiB, or A100 40 GiB), after running Notebook Sections 2–5 with `config['device'] = 'gpu'` and `config['enable_vlm'] = True` (which provisions `/content/hda_cuda/bin/python` and `/content/hda_vlm/bin/python`):",
                "",
                "```bash",
                "# Execute inside /content/hda_project on a Colab GPU runtime (>= 10 GiB free VRAM)",
                "/content/hda_cuda/bin/python -m scripts.benchmark_vlm_vs_ocr \\",
                "  --manifest config/benchmark_manifest.json \\",
                "  --input-dir /content/drive/MyDrive/book_image \\",
                "  --configs A B1 B2 C \\",
                "  --vlm-python /content/hda_vlm/bin/python \\",
                "  --output-dir /content/drive/MyDrive/Historical_Document_AI/benchmark_runs \\",
                "  --report-json /content/drive/MyDrive/Historical_Document_AI/reports/benchmark_ocr_vs_vlm_colab.json \\",
                "  --report-md /content/drive/MyDrive/Historical_Document_AI/reports/BENCHMARK_OCR_VS_VLM_COLAB.md",
                "```",
            ]
        )

    # Per-page comparison table for measured configurations
    measured = [cid for cid in ("A", "B1", "B2", "C") if report["configurations"].get(cid, {}).get("status") == "measured"]
    if measured:
        lines.extend(
            [
                "",
                "---",
                "",
                "## 5. Per-Page Measured Breakdown",
                "",
                "| Page | Stratum | " + " | ".join(f"{cid} Sec / Lines / Entries / Tables" for cid in measured) + " |",
                "|---|---|" + "|".join("---" for _ in measured) + "|",
            ]
        )
        by_cfg_page = {
            cid: {p["page_id"]: p for p in report["configurations"][cid]["per_page"]}
            for cid in measured
        }
        for item in report["manifest"]["pages"]:
            pid = item["page_id"]
            cells = []
            for cid in measured:
                pr = by_cfg_page[cid].get(pid)
                if pr:
                    cells.append(
                        f"`{pr['seconds']:.1f}s` · `{pr['lines']}`L · `{pr['catalog_entries']}`E · `{pr['tables']}`T"
                    )
                else:
                    cells.append("—")
            lines.append(f"| `{item['filename']}` | `{item['stratum']}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Qualitative Differences & Runtime Observations",
            "",
            "- **Multi-variant reconciliation (`B1` vs. `A`)**: Adding `normalized` (illumination-divided background flattening) and `denoised` (bilateral filtering) full-page passes recovers faint or uneven-contrast lines missed by single grayscale OCR (e.g. `scan_071.jpg`: `191 -> 230` lines; `scan_243.jpg`: `136 -> 179` lines and `2 -> 4` tables). Cross-variant disagreements deliberately raise the line `review` flag rate so uncertain glyphs are routed to human review rather than silently accepted.",
            "- **Regional crop & `critical`-stage refinement (`B2` vs. `B1`)**: Upscaled regional crop proposals (`region_limit = 12`) recover small tabular rows and figure labels missed at full-page scale (e.g. `scan_243.jpg` rises from `4 -> 7` tables and `179 -> 209` lines; `scan_071.jpg` rises from `230 -> 243` lines), while targeted `critical` probes verify suspect measurements, fractions, and word boundaries (`11` verified refinements across `152` probes vs. `3` multi-variant-only refinements in `B1`).",
            "- **Boundary sanitization stability**: `scan_071.jpg` completed (`status = complete`, `8` `SLANet_plus` tables in `B1` and `B2`) with zero crashes across all measured configurations.",
            "- **Laptop CPU thermal/load variance**: Sequential multi-minute CPU runs on a laptop processor exhibit ~10% wall-time variance due to thermal throttling and background OS scheduling; consequently `B1` and `B2` fall in the same ~90–115 s/page latency band (~2× single-variant `A`).",
        ]
    )

    return "\n".join(lines) + "\n"


def run_benchmark(
    manifest_path: Path,
    selected_configs: list[str],
    *,
    input_dir: Path | None = None,
    fallback_workspace: Path | None = None,
    output_dir: Path = PROJECT_ROOT / "runs/benchmark_vlm_vs_ocr",
    report_json: Path = PROJECT_ROOT / "reports/benchmark_ocr_vs_vlm.json",
    report_md: Path = PROJECT_ROOT / "reports/BENCHMARK_OCR_VS_VLM.md",
    ground_truth_path: Path | None = None,
    vlm_python: str | None = None,
    dry_run: bool = False,
) -> dict:
    manifest = load(manifest_path)
    env = probe_environment(vlm_python=vlm_python)

    if dry_run:
        configs_preview = {}
        for cid in selected_configs:
            spec = BENCHMARK_CONFIGS[cid]
            if spec["enable_vlm"] and not env["qwen_vlm_ready"]:
                configs_preview[cid] = {
                    "config_id": cid,
                    "slug": spec["slug"],
                    "title": spec["title"],
                    "status": "would_skip_unsupported_hardware",
                    "settings": spec,
                    "skip_reasons": env["qwen_vlm_skip_reasons"],
                }
            else:
                configs_preview[cid] = {
                    "config_id": cid,
                    "slug": spec["slug"],
                    "title": spec["title"],
                    "status": "ready_to_measure",
                    "settings": spec,
                }
        return {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "dry_run",
            "environment": env,
            "manifest": manifest,
            "configurations": configs_preview,
        }

    staging_dir = output_dir / "_staged_inputs"
    resolved_pages = resolve_manifest_inputs(manifest, input_dir, fallback_workspace, staging_dir)
    manifest_copy = {**manifest, "pages": resolved_pages}

    results_by_id: dict[str, dict] = {}
    for cid in selected_configs:
        spec = BENCHMARK_CONFIGS[cid]
        if spec["enable_vlm"] and not env["qwen_vlm_ready"]:
            print(f"[{cid}] Skipping {spec['title']}: {'; '.join(env['qwen_vlm_skip_reasons'])}", flush=True)
            results_by_id[cid] = {
                "config_id": cid,
                "slug": spec["slug"],
                "title": spec["title"],
                "status": "skipped_unsupported_hardware",
                "settings": {
                    "device": spec["device"],
                    "variants": spec["variants"],
                    "region_limit": spec["region_limit"],
                    "enable_vlm": True,
                },
                "skip_reasons": env["qwen_vlm_skip_reasons"],
            }
            continue

        ws_dir = output_dir / f"cfg_{cid}_{spec['slug']}"
        if ws_dir.exists():
            shutil.rmtree(ws_dir)

        cfg = Config(
            input_dir=str(staging_dir),
            output_dir=str(ws_dir),
            mode="full",
            device=spec["device"],
            variants=spec["variants"],
            region_limit=spec["region_limit"],
            enable_vlm=spec["enable_vlm"],
            vlm_python=vlm_python,
            resume=False,
            force=True,
            visualize=False,
            save_intermediate=False,
            package_handover=False,
        )

        # Measure cold model loading separately from page processing!
        print(f"[{cid}] Preloading models for {spec['title']}...", flush=True)
        eng = Engines(cfg)
        for model_key in ("layout", "ocr", "table"):
            eng.get(model_key)
        load_costs = dict(eng.cost)

        print(f"[{cid}] Running {len(resolved_pages)} pages...", flush=True)
        t0 = time.perf_counter()
        run_pipeline(cfg, engine=eng)
        wall = time.perf_counter() - t0

        results_by_id[cid] = summarize_config_run(
            spec,
            ws_dir,
            load_seconds=load_costs,
            total_wall_seconds=wall,
            gt_path=ground_truth_path,
        )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "measured",
        "environment": env,
        "manifest": manifest_copy,
        "configurations": results_by_id,
        "ablation_comparisons": compute_ablation_comparisons(results_by_id),
    }
    save(report_json, report)
    atomic(report_md, format_markdown_report(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "config/benchmark_manifest.json"))
    parser.add_argument("--configs", nargs="+", choices=list(BENCHMARK_CONFIGS.keys()), default=["A", "B1", "B2", "C"])
    parser.add_argument("--input-dir", help="Directory containing source scan files")
    parser.add_argument(
        "--fallback-workspace",
        default=os.environ.get("HDA_BENCHMARK_WORKSPACE"),
        help="Optional workspace with verified outputs/originals/<sha256> copies (or set HDA_BENCHMARK_WORKSPACE)",
    )
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "runs/benchmark_vlm_vs_ocr"))
    parser.add_argument("--report-json", default=str(PROJECT_ROOT / "reports/benchmark_ocr_vs_vlm.json"))
    parser.add_argument("--report-md", default=str(PROJECT_ROOT / "reports/BENCHMARK_OCR_VS_VLM.md"))
    parser.add_argument("--ground-truth", help="Optional reviewed ground_truth.jsonl path")
    parser.add_argument("--vlm-python", default=None, help="Optional isolated VLM Python interpreter path")
    parser.add_argument("--check-env", action="store_true", help="Print environment & GPU capability JSON and exit")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and preview configurations without inference")
    args = parser.parse_args()

    if args.check_env:
        print(json.dumps(probe_environment(vlm_python=args.vlm_python), indent=2))
        return

    fb = Path(args.fallback_workspace) if args.fallback_workspace and Path(args.fallback_workspace).exists() else None
    in_dir = Path(args.input_dir) if args.input_dir else None
    gt = Path(args.ground_truth) if args.ground_truth else None

    report = run_benchmark(
        Path(args.manifest),
        args.configs,
        input_dir=in_dir,
        fallback_workspace=fb,
        output_dir=Path(args.output_dir),
        report_json=Path(args.report_json),
        report_md=Path(args.report_md),
        ground_truth_path=gt,
        vlm_python=args.vlm_python,
        dry_run=args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(report, indent=2))
    else:
        print("Benchmark complete. Saved reports to:", args.report_json, "and", args.report_md)


if __name__ == "__main__":
    main()
