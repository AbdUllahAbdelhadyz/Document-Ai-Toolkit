"""Export precomputed gallery sample bundles and generate the synthetic clean-clone fixture.

Reads precomputed outputs from a local workspace into `assets/samples/local/` (Git-ignored)
without loading OCR models, and optionally builds a redistributable synthetic sample in
`assets/samples/synthetic_demo/`.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.handover import ExtractedPage
from src.pipeline import run_pipeline
from src.schema import Config, Page, records, save

OVERLAY_LABELS = [
    ("original", "Original Document"),
    ("layout", "Layout Detection"),
    ("ocr", "Refined OCR"),
    ("blocks", "Text Blocks"),
    ("order", "Reading Order"),
    ("figures", "Figures & Labels"),
    ("objects", "Tables, Objects & Entries"),
    ("catalog", "Structured Entries & Columns"),
    ("review", "Review Queue"),
    ("target", "Page Isolation"),
    ("suppressed", "Excluded / Suppressed OCR"),
]


def _select_representative_pages(ext_rows: list[dict], limit: int = 4) -> list[tuple[dict, str]]:
    """Choose diverse complete pages covering figures+entries, tables, symbols, and prose."""
    complete = [r for r in ext_rows if r.get("status") == "complete" and r.get("image")]
    chosen: list[tuple[dict, str]] = []
    used_ids: set[str] = set()

    def pick(predicate, label):
        candidates = [r for r in complete if r["page_id"] not in used_ids and predicate(r)]
        if not candidates:
            return
        # Prefer clean, representative examples with clear structural content.
        best = sorted(
            candidates,
            key=lambda r: (
                len(r.get("figures", []))
                + len(r.get("tables", []))
                + len(r.get("catalog_entries", []))
                + min(20, len(r.get("text_blocks", []))),
                r["filename"],
            ),
            reverse=True,
        )[0]
        used_ids.add(best["page_id"])
        chosen.append((best, label))

    # 1. Illustrated catalog / structured item schedule with linked descriptions & price list
    pick(
        lambda r: len(r.get("figures", [])) >= 2
        and len(r.get("price_lists", [])) >= 1
        and any(f.get("description_source") == "linked_catalog_text" for f in r.get("figures", [])),
        "Illustrated Schedule & Price List",
    )
    # 2. Multi-table document page
    if len(chosen) < limit:
        pick(lambda r: len(r.get("tables", [])) >= 2, "Multi-Table Document Page")

    # 3. Page with scientific symbol or ruled table + figures
    if len(chosen) < limit:
        pick(
            lambda r: len(r.get("symbols", [])) >= 1 or (len(r.get("tables", [])) >= 1 and len(r.get("figures", [])) >= 1),
            "Symbols & Tabular Content",
        )
    # 4. Dense structured text page (no figures, high block count)
    if len(chosen) < limit:
        pick(
            lambda r: len(r.get("figures", [])) == 0 and len(r.get("tables", [])) == 0 and len(r.get("text_blocks", [])) >= 15,
            "Structured Multi-Block Text",
        )
    # Fill remaining slots if dataset has fewer specialized pages.
    for r in complete:
        if len(chosen) >= limit:
            break
        if r["page_id"] not in used_ids:
            used_ids.add(r["page_id"])
            chosen.append((r, "Document Sample"))
    return chosen[:limit]


def export_page_bundle(
    workspace: Path,
    ext_row: dict,
    raw_page: dict | None,
    bundle_dir: Path,
    category_label: str,
    *,
    is_synthetic: bool = False,
) -> dict:
    """Copy a single page's precomputed artifacts into a self-contained gallery bundle."""
    out = workspace / "outputs"
    ExtractedPage.model_validate(ext_row)
    if raw_page is not None:
        Page.model_validate(raw_page)

    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    (bundle_dir / "overlays").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "figures").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "symbols").mkdir(parents=True, exist_ok=True)

    pid = ext_row["page_id"]
    orig_rel = ext_row.get("image")
    orig_dest_name = None
    if orig_rel and (out / orig_rel).is_file():
        suffix = Path(orig_rel).suffix.lower()
        orig_dest_name = f"original{suffix}"
        shutil.copy2(out / orig_rel, bundle_dir / orig_dest_name)

    available_overlays = {}
    if orig_dest_name:
        available_overlays["original"] = orig_dest_name
    vis_dir = out / "visualizations"
    for key, _title in OVERLAY_LABELS:
        if key == "original":
            continue
        candidate = vis_dir / f"{pid}_{key}.png"
        if candidate.is_file():
            rel = f"overlays/{key}.png"
            shutil.copy2(candidate, bundle_dir / rel)
            available_overlays[key] = rel

    # Copy figure and symbol crops and rewrite portable relative paths inside bundle copy.
    portable_row = json.loads(json.dumps(ext_row))
    for fig in portable_row.get("figures", []):
        crop_rel = fig.get("crop")
        if crop_rel and (out / crop_rel).is_file():
            dest_rel = f"figures/{Path(crop_rel).name}"
            shutil.copy2(out / crop_rel, bundle_dir / dest_rel)
            fig["crop"] = dest_rel
    for sym in portable_row.get("symbols", []):
        crop_rel = sym.get("crop")
        if crop_rel and (out / crop_rel).is_file():
            dest_rel = f"symbols/{Path(crop_rel).name}"
            shutil.copy2(out / crop_rel, bundle_dir / dest_rel)
            sym["crop"] = dest_rel

    (bundle_dir / "extracted_page.json").write_text(
        json.dumps(portable_row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    scores = [l["score"] for l in portable_row.get("lines", []) if l.get("score") is not None]
    mean_conf = round(sum(scores) / len(scores), 4) if scores else None
    meta = {
        "bundle_id": bundle_dir.name,
        "title": f"{portable_row['filename']} — {category_label}",
        "category": category_label,
        "is_synthetic": is_synthetic,
        "page_id": pid,
        "filename": portable_row["filename"],
        "status": portable_row["status"],
        "width": portable_row["width"],
        "height": portable_row["height"],
        "review_required": portable_row["review_required"],
        "mean_ocr_confidence": mean_conf,
        "counts": {
            "lines": len(portable_row.get("lines", [])),
            "text_blocks": len(portable_row.get("text_blocks", [])),
            "tables": len(portable_row.get("tables", [])),
            "price_lists": len(portable_row.get("price_lists", [])),
            "catalog_entries": len(portable_row.get("catalog_entries", [])),
            "figures": len(portable_row.get("figures", [])),
            "symbols": len(portable_row.get("symbols", [])),
        },
        "overlays": available_overlays,
        "seconds": round(float(raw_page.get("seconds", 0.0)), 2) if raw_page else None,
    }
    save(bundle_dir / "sample_meta.json", meta)
    return meta


def render_synthetic_document(dest_path: Path) -> Path:
    """Render a clean, redistributable synthetic technical specification document."""
    w, h = 1200, 1600
    img = Image.new("RGB", (w, h), (248, 246, 240))
    draw = ImageDraw.Draw(img)

    def font(sz: int):
        for candidate in ("arial.ttf", "calibri.ttf", "times.ttf", "DejaVuSans.ttf"):
            try:
                return ImageFont.truetype(candidate, sz)
            except OSError:
                continue
        return ImageFont.load_default(size=sz)

    f_hdr = font(22)
    f_title = font(34)
    f_sub = font(26)
    f_body = font(23)
    f_small = font(20)

    # Header & page number
    draw.text((110, 60), "TECHNICAL COMPONENT SCHEDULE", fill=(35, 35, 35), font=f_hdr)
    draw.text((1040, 60), "14", fill=(35, 35, 35), font=f_hdr)

    # Main title & introductory paragraph
    draw.text((110, 125), "LABORATORY FLUIDICS & GAUGE ASSEMBLIES", fill=(20, 20, 20), font=f_title)
    paragraph = [
        "Standard brass and borosilicate assemblies calibrated for general benchtop testing.",
        "Verify pressure ratings and coupling dimensions against the inspection table below.",
    ]
    for i, line_txt in enumerate(paragraph):
        draw.text((110, 185 + i * 34), line_txt, fill=(28, 28, 28), font=f_body)

    # Technical schematic figure 101 (left) and figure 102 (right)
    # Left drawing: flange + cylinder + lever
    draw.rectangle((180, 290, 420, 470), outline=(18, 18, 18), width=5)
    draw.ellipse((235, 325, 365, 435), outline=(18, 18, 18), width=4)
    draw.line((300, 380, 350, 345), fill=(18, 18, 18), width=4)
    draw.rectangle((260, 470, 340, 505), outline=(18, 18, 18), width=4)
    draw.text((278, 520), "101", fill=(20, 20, 20), font=f_body)

    # Right drawing: dual column manometer
    draw.rectangle((730, 290, 990, 495), outline=(18, 18, 18), width=5)
    draw.line((795, 315, 795, 465), fill=(18, 18, 18), width=6)
    draw.line((925, 315, 925, 465), fill=(18, 18, 18), width=6)
    draw.arc((795, 415, 925, 485), start=0, end=180, fill=(18, 18, 18), width=5)
    draw.text((840, 520), "102", fill=(20, 20, 20), font=f_body)

    # Structured item / price schedule rows
    entries = [
        ("101a. Rotary Pressure Gauge, brass case, 4 in. dial, Fig. 101", "$45.00"),
        ("101b. Mounting Flange Adapter, 2 in. bore", "12.50"),
        ("102a. Differential U-Tube Manometer, 18 in. scale, Fig. 102", "68.00"),
    ]
    y = 610
    for desc, price in entries:
        draw.text((110, y), desc, fill=(22, 22, 22), font=f_body)
        draw.text((985, y), price, fill=(22, 22, 22), font=f_body)
        y += 52

    # Section heading + ruled specification table
    draw.text((110, 815), "OPERATING TOLERANCE TABLE", fill=(20, 20, 20), font=f_sub)
    tx1, ty1, tx2, ty2 = 110, 870, 1080, 1190
    col_xs = [tx1, 360, 720, tx2]
    row_ys = [ty1, 950, 1030, 1110, ty2]
    for rx in col_xs:
        draw.line((rx, ty1, rx, ty2), fill=(20, 20, 20), width=3)
    for ry in row_ys:
        draw.line((tx1, ry, tx2, ry), fill=(20, 20, 20), width=3)

    table_rows = [
        ("Model", "Operating Range", "Max Pressure"),
        ("Series 101", "0 to 120 psi", "150 psi"),
        ("Series 102", "0 to 18 in.", "35 psi"),
        ("Adapter 101b", "2 in. coupling", "180 psi"),
    ]
    for r_idx, row_vals in enumerate(table_rows):
        ry = row_ys[r_idx] + 24
        for c_idx, cell_txt in enumerate(row_vals):
            draw.text((col_xs[c_idx] + 20, ry), cell_txt, fill=(20, 20, 20), font=f_small)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path, format="PNG")
    return dest_path


def build_synthetic_sample(samples_root: Path) -> dict:
    """Generate and run the real pipeline on the synthetic fixture into assets/samples/synthetic_demo."""
    with tempfile.TemporaryDirectory(prefix="hda_synth_") as tmp:
        tmp_path = Path(tmp)
        in_dir = tmp_path / "in"
        out_dir = tmp_path / "ws"
        render_synthetic_document(in_dir / "synthetic_spec_001.png")
        cfg = Config(
            input_dir=str(in_dir),
            output_dir=str(out_dir),
            mode="full",
            device="cpu",
            package_handover=False,
            visualize=True,
        )
        run_pipeline(cfg)
        ext_row = records(out_dir / "outputs/extracted_pages.jsonl")[0]
        raw_page = records(out_dir / "outputs/pages.jsonl")[0]
        return export_page_bundle(
            out_dir,
            ext_row,
            raw_page,
            samples_root / "synthetic_demo",
            "Synthetic Technical Schedule (Public Demo Fixture)",
            is_synthetic=True,
        )


def export_local_samples(workspace: Path, samples_root: Path, limit: int = 4) -> list[dict]:
    ext_rows = records(workspace / "outputs/extracted_pages.jsonl")
    raw_by_id = {r["page_id"]: r for r in records(workspace / "outputs/pages.jsonl")}
    selected = _select_representative_pages(ext_rows, limit=limit)

    local_root = samples_root / "local"
    if local_root.exists():
        shutil.rmtree(local_root)
    local_root.mkdir(parents=True, exist_ok=True)

    exported = []
    for idx, (ext_row, label) in enumerate(selected, 1):
        stem = Path(ext_row["filename"]).stem
        bundle_dir = local_root / f"{idx:02d}_{stem}"
        meta = export_page_bundle(
            workspace,
            ext_row,
            raw_by_id.get(ext_row["page_id"]),
            bundle_dir,
            label,
            is_synthetic=False,
        )
        exported.append(meta)
    save(local_root / "index.json", exported)
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", help="Corrected pipeline workspace for local precomputed samples")
    parser.add_argument("--samples-dir", default="assets/samples")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--build-synthetic", action="store_true")
    args = parser.parse_args()

    samples_root = Path(args.samples_dir)
    if args.build_synthetic:
        meta = build_synthetic_sample(samples_root)
        print("Built synthetic sample:", meta["title"], meta["counts"])
    if args.workspace:
        exported = export_local_samples(Path(args.workspace), samples_root, limit=args.limit)
        print(f"Exported {len(exported)} local samples to {samples_root / 'local'}:")
        for m in exported:
            print(" -", m["bundle_id"], "|", m["title"], "|", m["counts"])


if __name__ == "__main__":
    main()
