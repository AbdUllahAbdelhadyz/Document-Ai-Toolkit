# Precomputed Document AI Gallery Samples

This directory stores precomputed sample bundles used by **Tab 1 (Gallery & Precomputed Results)** of `app.py` so users can inspect overlays, structured extractions, figure crops, and JSON outputs without loading OCR models or running live inference.

## Privacy & Git Tracking Layout

- **`synthetic_demo/`** *(tracked)*: Programmatically generated synthetic technical specification & component schedule processed by the pipeline. Contains zero private or copyrighted scan data and ensures the gallery works immediately after a fresh `git clone`.
- **`local/`** *(ignored by `.gitignore`)*: Precomputed sample bundles exported from a local pipeline workspace (such as `D:\Workspaces\Document_Output`). Keep private or unapproved dataset samples inside `assets/samples/local/` so they are never committed to Git.

## Populating Local Gallery Samples

To export representative precomputed samples from an existing pipeline workspace without re-running inference:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_gallery_samples `
  --workspace "D:\Workspaces\Document_Output" `
  --limit 5
```

Each sample bundle folder contains:
- `sample_meta.json`: display title, category tags, source provenance, and available overlay map.
- `extracted_page.json`: validated `ExtractedPage` JSON record (downloadable in the UI).
- `original.<ext>`: source document image.
- `overlays/*.png`: precomputed layout, OCR, reading-order, figure, table/catalog, and review overlays.
- `figures/*.png` and `symbols/*.png`: extracted region crops.
