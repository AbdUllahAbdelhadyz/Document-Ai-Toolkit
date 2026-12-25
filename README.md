# Document AI — Deterministic Layout, Multi-Variant OCR, Table & Structured Extraction Pipeline

A modular, offline-capable **Document AI engineering toolkit** that converts complex scanned documents—technical specifications, tabular schedules, business and scientific forms, structured catalogs, and archival volumes—into provenance-linked, **JSON Schema Draft 2020-12** records with hardware-verified GPU/CPU execution and an interactive **Gradio** inspection application across **Python 3.10–3.13**.

### Engineering Objective

Production document pipelines frequently fail silently on skewed scans, multi-column layouts, out-of-bounds table cell predictions, or subtle OCR disagreements on numbers and units. This system prioritizes **deterministic coordinate integrity, multi-variant recall with explicit uncertainty routing, strict schema contracts, and zero silent hallucinations**:

- Every bounding box is normalized to upright EXIF-corrected pixel coordinates (`[left, top, right, bottom]`), even when regions are detected on deskewed or upscaled sub-crops.
- Conflicting OCR variant readings and optional VLM suggestions are preserved as traceable `alternatives` and `review` flags rather than silently overwriting primary evidence.
- **`status = "complete"` and `100%` JSON Schema validity verify pipeline execution, coordinate bounds, and asset integrity—not ground-truth OCR transcription accuracy**, which always requires independent human evaluation.

---

## 1. Main Capabilities

| Capability | Verification Status | Implementation Highlights |
|---|---|---|
| **14-stage checkpointed extraction pipeline** | **Supported & Verified** | Atomic per-page checkpoints (`checkpoints/<page_id>.json`), file-locked resume, and cooperative stage timeouts |
| **Layout analysis & reading-order reconstruction** | **Supported & Verified** | `PP-DocLayout-L` region detection, two-page spread gutter isolation, and semantic block ordering |
| **Multi-variant OCR & critical-field verification** | **Supported & Verified** | Reconciles `gray`, illumination-flattened `normalized`, and bilateral `denoised` passes plus targeted regional probes |
| **Table detection & `SLANet_plus` cell reconstruction** | **Supported & Verified** | Layout + morphological grid + aligned-column proposals, deskewed cell polygon unwarping, and pre-validation bbox sanitization |
| **Illustration, schematic & symbol extraction** | **Supported & Verified** | Connected-ink & layout figure extraction, RGB pixel-verified PNG crops, and intra-page caption/reference linking |
| **Dual-schema validation & human fine-tuning gate** | **Supported & Verified** | Strict Pydantic (`Page` v1.1, `ExtractedPage` v1.0) + Draft 2020-12 JSON Schema; cryptographic `target_hash` gate for training exports |
| **Hardware-verified GPU/CPU runtime (`Python 3.10–3.13`)** | **Supported & Verified** | Isolated `.venv` (CPU + Intel oneDNN `v3.6.2`) and `.venv-gpu` (CUDA 12.6) profiles with live `Conv2D + ReLU + MatMul` readiness probes |
| **Interactive two-tab Gradio application** | **Supported & Verified** | Zero-model precomputed gallery (`O(1)` overlay switching) + isolated temporary-workspace live inference (`app.py` / `run_app.bat`) |
| **Optional `Qwen2.5-VL-3B` & `Kraken` local workers** | **Lifecycle Verified (Mock)** | Persistent `--daemon` worker reuse, crash/timeout recovery, and `>=10 GiB` free CUDA VRAM guard verified in unit tests |

---

## 2. System Architecture

Each input image (`.jpg`, `.jpeg`, `.png`, `.webp`) is EXIF-transposed to upright pixels once on read and processed serially through **14 checkpointed stages** in [src/pipeline.py](src/pipeline.py):

```mermaid
flowchart TD
    A["Input Document Image (.jpg / .png / .webp + EXIF Upright Transpose)"] --> B["1. analysis: SHA-256 digest, image quality metrics, blank check & consensus skew angle"]
    B --> C["2. layout: PP-DocLayout-L region proposals (deskewed when |angle| >= 1.5 deg) + bbox sanitization"]
    C --> D["3. ocr: Multi-variant PP-OCRv5 (gray, normalized, denoised) + deskewed upscaled regional crops"]
    D --> E["4. figures: Connected-ink & layout illustration extraction + printed reference matching"]
    E --> F["5. refinement: Geometric line reconciliation, two-page gutter isolation & watermark suppression"]
    F --> G["6. kraken (optional): Historical print OCR alternatives on flagged lines"]
    G --> H["7. critical: Deskewed high-resolution probes for measurements, fractions & token boundaries"]
    H --> I["8. blocks: Reading-order graph, semantic block typing & structured item/price entries"]
    I --> J["9. tables: Layout, deskewed ruled-grid & aligned-column table candidate detection"]
    J --> K["10. structure: Deskewed SLANet_plus HTML/cell reconstruction, polygon unwarping & bbox sanitization"]
    K --> L["11. symbols: Isolated scientific/unit glyph extraction"]
    L --> M["12. relationships: Intra-page caption, figure-entry, heading & footnote linking"]
    M --> N["13. vlm (optional GPU >= 10 GiB): Persistent Qwen2.5-VL-3B daemon suggestions (never overwrites OCR)"]
    N --> O["14. visualizations & export: 10 diagnostic overlays, Pydantic + Draft 2020-12 JSONL, review queue & handover ZIP"]
```

---

## 3. Shareable Visual Walkthrough (Public Synthetic Fixture)

To keep private or copyright-unconfirmed scans out of version control, the repository includes a programmatically rendered technical specification fixture (`assets/samples/synthetic_demo/`) processed end-to-end by the real CPU pipeline (`29` lines, `28` ordered blocks, `1` `SLANet_plus` table, `1` aligned price list, `3` structured entries, `2` linked schematic figures):

| 1. Original Synthetic Input (`1200 × 1600 px`) | 2. `PP-DocLayout-L` Region Proposals |
|---|---|
| ![Original Synthetic Input](assets/samples/synthetic_demo/original.png) | ![Layout Detection Overlay](assets/samples/synthetic_demo/overlays/layout.png) |
| **3. Multi-Variant Reconciled OCR & Review Flags** | **4. `SLANet_plus` Table, Structured Entries & Linked Figures** |
| ![Refined OCR Overlay](assets/samples/synthetic_demo/overlays/ocr.png) | ![Extracted Objects Overlay](assets/samples/synthetic_demo/overlays/objects.png) |

---

## 4. Technical Design

### Computer Vision & OCR Models
All core inference runs locally offline under `paddlepaddle==3.2.2`, `paddleocr==3.3.2`, and `paddlex==3.3.13`, verified at load time by predictor configuration identity and `inference.pdiparams` SHA-256 checksums ([src/engines.py](src/engines.py)):

| Component | Model | Role | Runtime Profile |
|---|---|---|---|
| **Layout Analysis** | `PP-DocLayout-L` | Detects titles, text blocks, tables, figures, captions, headers, and aside text | Core (`.venv` / `.venv-gpu`) |
| **Text Detection** | `PP-OCRv5_mobile_det` | Polygon text-line localization across full-page variants and upscaled regional crops | Core (`.venv` / `.venv-gpu`) |
| **Text Recognition** | `en_PP-OCRv5_mobile_rec` | Line-level English recognition with per-line confidence scoring | Core (`.venv` / `.venv-gpu`) |
| **Table Structure** | `SLANet_plus` | Reconstructs HTML table topology (`row`, `column`, `rowspan`, `colspan`) and cell polygons | Core (`.venv` / `.venv-gpu`) |
| **Optional VLM / Print** | `Qwen2.5-VL-3B-Instruct` / `Kraken 7.3` | Non-destructive visual suggestions (`>=10 GiB` free CUDA VRAM) & historical print alternatives | Isolated (`.venv-vlm` / `.venv-kraken`) |

### Image Preprocessing & Multi-Variant Reconciliation
- **Orientation & Skew Normalization** ([src/imaging.py](src/imaging.py)): Applies lossless EXIF transpose upfront, estimates consensus skew via text-band projection + Hough line voting, and unwarps full-page OCR variants, skewed layout passes (`|angle| >= 1.5°`), regional crops (`|angle| >= 1.0°`), `critical` measurement probes (`|angle| >= 1.0°`), and `SLANet_plus` table crops (`|angle| >= 1.0°`) before projecting all boxes back to upright image coordinates via composed inverse affine matrices.
- **Multi-Variant & Regional Fusion** ([src/refinement.py](src/refinement.py), [src/critical.py](src/critical.py)): Reconciles `gray`, illumination-divided `normalized`, and bilateral-filtered `denoised` full-page detections alongside up to 12 upscaled regional proposals and targeted numeric/fraction probes. Variant disagreements attach `alternatives` and set `review = true` instead of discarding minority readings.

### Structured Extraction & Validation Contracts
- **Dual Output Schemas** ([src/schema.py](src/schema.py), [src/handover.py](src/handover.py)): Produces complete technical evidence (`outputs/pages.jsonl`, Schema v1.1) and a clean downstream ingestion contract (`outputs/extracted_pages.jsonl` + per-page `outputs/pages/<page_id>.json`, Schema v1.0) validated against both Pydantic v2 and **JSON Schema Draft 2020-12** (`outputs/extracted_page.schema.json`). See [src/DATA_DICTIONARY.md](src/DATA_DICTIONARY.md).
- **Asset & Training Gates**: Verifies source SHA-256 digests and exact RGB crop pixel correspondence (`asset_issues == 0`), masks local filesystem paths in exported diagnostics, routes uncertain pages to `outputs/review_required.jsonl`, and keeps `outputs/finetuning.jsonl` empty until a human reviewer signs off the exact `target_hash` in `config/approved.json`.

### CPU/GPU Execution & Environment Compatibility
- **Verified Multi-Python Binary Profiles**: Locked binary wheel resolution (`--only-binary :all:`) across 64-bit **Python `3.10`, `3.11`, `3.12`, and `3.13`** on Windows x64 and Linux x86_64 (`requirements-{cpu,gpu,demo,vlm,dev}.txt` + `config/{windows,linux}-{cpu,cuda}.txt`).
- **Hardware-Verified Device Selection** ([src/runtime.py](src/runtime.py)): Enforces strict `.venv` (CPU) and `.venv-gpu` (CUDA 12.6) mutual exclusivity and probes NVIDIA driver version (`>=550.54.14`), Compute Capability (`>=7.0`), and a live `Conv2D + ReLU + MatMul` kernel pass—falling back automatically to Intel **oneDNN (`v3.6.2`)** CPU execution on incompatible GPUs (such as Pascal `CC 6.1`).

---

## 5. Interactive Gradio Application

`app.py` (launched via `.\run_app.bat` on `127.0.0.1:7860`, `share=False`) provides a local two-tab inspection and live-testing studio:

1. **Tab 1 — Gallery & Precomputed Results (Zero Model Loading)**: Instantly browse precomputed document bundles (`assets/samples/synthetic_demo/` portable fallback plus optional Git-ignored local bundles in `assets/samples/local/`). Switch across 11 diagnostic layers (`Original`, `Layout Detection`, `Refined OCR`, `Text Blocks`, `Reading Order`, `Figures & Labels`, `Tables, Objects & Entries`, `Structured Entries`, `Review Queue`, `Page Isolation`, `Excluded OCR`) in `O(1)` session state, inspect tables and crops, and download validated `ExtractedPage` JSON files.
2. **Tab 2 — Live Inference (Isolated Temporary Workspaces)**: Upload `.jpg`, `.jpeg`, `.png`, or `.webp` images and run **Fast Mode** (single grayscale pass) or **Full Reconciliation Mode** (3 variants + regional verification). Uploads execute in isolated temporary directories (`hda_gradio_*`) with bounded automatic eviction—**never modifying or adding uploads to the permanent gallery**.

---

## 6. Verified Performance Benchmarks

All local CPU measurements were recorded on **Windows 11 x64 (`Intel Core i7-8850H`, 6 physical / 12 logical cores, `15.7 GiB` RAM, Python `3.12.10`)**. Because the host `NVIDIA Quadro P1000` (`4 GiB` VRAM, Pascal `CC 6.1`) is below CUDA 12.6's `CC >= 7.0` floor, `device="auto"` automatically selected verified CPU execution; **no GPU benchmarks are fabricated**.

### A. Sample-Level CPU Acceleration (Intel oneDNN `v3.6.2`)
Enabling oneDNN (`enable_mkldnn=True`) with physical-core thread sizing (`cpu_threads=6`) reduced per-page CPU runtime by **`3.49×`–`3.66×`** with **`100%` output parity**:

| Sample Workload | Pre-oneDNN (`4` threads) | oneDNN `v3.6.2` (`6` threads) | Speedup | Verified Output Parity |
|---|---:|---:|---:|---|
| Public synthetic specification (`layout` + `ocr` + `table` inference) | `17.98 s` | **`4.91 s`** | **`3.66×`** | `12/12` layout boxes, `26/26` exact OCR strings |
| Real scanned catalog page (`900 × 1280 px`, Full 14-stage pipeline) | `100.07 s` | **`28.63 s`** | **`3.49×`** | `33` lines, `5` figures, `6` entries, `1` price list (`0` diffs) |
| Live Gradio HTTP Fast Mode (`synthetic_demo/original.png`, cold load included) | `~25.0 s` | **`12.44 s`** | **`~2.0×`** | `status="complete"`, `26` lines |
| 6-page scanned business & scientific forms gallery evaluation (Full Mode) | — | **`24.64 s/page` mean** (`149.91 s` total) | — | `6/6 complete`, `354` lines, `7` `SLANet_plus` tables, `0` asset issues |

### B. Controlled 10-Page Multi-Variant vs. Regional Verification Ablation
Measured via [scripts/benchmark_vlm_vs_ocr.py](scripts/benchmark_vlm_vs_ocr.py) on a stratified 10-page subset (pre-oneDNN CPU baseline) to separate multi-variant fusion from regional crop probes:

| Config | Variants | `region_limit` | Mean / Page | Median / Page | Peak RSS | Schema Valid | Accepted Lines | Review Flag Rate | Tables |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** (`single_ocr`) | `gray` | `0` | `54.73 s` | `47.01 s` | `1,384 MiB` | `100%` (`10/10`) | `780` | `23.7%` | `13` |
| **B1** (`variants_only`) | `gray,normalized,denoised` | `0` | `114.97 s` | `101.20 s` | `1,493 MiB` | `100%` (`10/10`) | `890` (`+110`) | `53.3%` | `14` (`+1`) |
| **B2** (`full_reconciliation`) | `gray,normalized,denoised` | `12` | `104.84 s` | `91.20 s` | `1,488 MiB` | `100%` (`10/10`) | `942` (`+162`) | `55.8%` | `17` (`+4`) |
| **C** (`hybrid_qwen25vl`) | `gray,normalized,denoised` + Qwen2.5-VL | `12` | *Skipped locally* | — | — | — | — | — | — |

### C. Earlier Full-Dataset Evaluation Use Case (300-Page Audited Collection)
Before generalizing the portfolio gallery to scanned business and scientific forms, the pipeline was stress-tested end-to-end on a 300-page scanned archival technical and tabular collection (pre-oneDNN CPU baseline, audited read-only via [scripts/audit_dataset.py](scripts/audit_dataset.py)):

| Full-Dataset Metric (300-Page Audited Workspace) | Verified Value |
|---|---:|
| Pages processed / `complete` / `partial` / `failed` | **`300` / `300` / `0` / `0`** *(after isolated bbox sanitization recovery of `1` partial multi-table page)* |
| Pydantic (`Page`, `ExtractedPage`) & Draft 2020-12 JSON Schema validity | **`100.0%` (`300 / 300`, `0` parse or schema errors)** |
| Broken asset references / RGB crop pixel mismatches | **`0` (`0` `asset_issues`)** |
| Full-dataset baseline wall time (pre-oneDNN, `cpu_threads=4`) | **`35,727.34 s` (`9.92 h`) · `118.94 s/page` mean · `118.99 s/page` median** |
| Peak / median process-tree RSS memory | **`1,840.23 MiB` peak · `1,564.88 MiB` median** |
| Extracted elements across 300 pages | **`23,720` lines · `14,099` blocks · `152` `SLANet_plus` tables · `212` price lists · `1,161` entries · `652` curated figures** |
| Mean / median OCR recognizer confidence *(model probability, **not** accuracy)* | **`0.9324` mean · `0.9919` median (`45.7%` lines routed to `review=true`)** |

---

## 7. Engineering Challenges & Solutions

| Challenge | Engineered Solution |
|---|---|
| **`SLANet_plus` out-of-bounds cell polygons** aborting whole multi-table pages when a predicted cell sits 1–2 px outside a tight table crop | Added pre-validation box/polygon clipping (`sanitize_box`, `sanitize_polygon_box` in [src/imaging.py](src/imaging.py)); degenerate cells retain logical `(row, column, rowspan, colspan)` topology with `bbox=None` and an explicit warning |
| **Coordinate drift** across EXIF-rotated photos, two-page spreads, and skewed scans | Normalized EXIF orientation on load, pruned facing-page lines/figures/tables/symbols across detected binding gutters, and inverted composed crop/scale/rotation transforms back to upright pixels |
| **False-positive GPU detection** on workstations whose NVIDIA GPU lacks CUDA 12.6 / `CC >= 7.0` kernel support | Separated `.venv` and `.venv-gpu`, enforced mutual-exclusivity checks, and required a live `Conv2D + ReLU + MatMul` probe in [src/runtime.py](src/runtime.py) before selecting GPU execution |
| **Windows stage hangs & triple-retry amplification** (`os.kill`/`SIGALRM` limitations) | Implemented cooperative deadline checks (`check_deadline()`, `remaining_deadline()`) across variants, crops, probes, and subprocesses without retrying `TimeoutError` or OOM |
| **Gradio multi-session hygiene & XSS safety** | Escaped untrusted OCR text/filenames in Markdown tables, isolated live uploads in bounded temp workspaces (`hda_gradio_*`), and cached loaded predictors safely behind a thread lock |

---

## 8. Quick Start

Supports 64-bit Python **`3.10–3.13`** on Windows 10/11 (double-click guided mode and paths containing spaces supported) and Linux:

```powershell
# 1. Provision/verify .venv (CPU + Gradio demo) and .venv-gpu (if CUDA 12.6 capable)
.\setup_environment.bat

# 2. Batch-process a folder of document images (Full Reconciliation or --fast single-pass)
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Output"
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Fast" --fast

# 3. Launch the local two-tab Gradio web application (http://127.0.0.1:7860)
.\run_app.bat

# 4. Run the automated regression test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- **Google Colab**: Upload [Historical_Document_AI_Colab.ipynb](Historical_Document_AI_Colab.ipynb) (verified byte-synchronized via `python build_notebook.py --check`), place images in `My Drive/book_image/`, select a GPU (T4/L4) or CPU runtime, and run **Sections 2–6**.

---

## 9. Automated Testing

Running `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` executes **`82` automated unit, contract, and regression tests** (`0` failures) covering:

- Multi-Python (`3.10–3.13`) gating, CPU/GPU Paddle exclusivity, Pascal `CC 6.1` CPU fallback, and pure-ASCII/CRLF Windows `.bat` launcher hygiene.
- EXIF `Orientation=6` upright normalization, two-page spread facing-page exclusion, `4.2°` skewed table unwarping, and `SLANet_plus` out-of-bounds cell polygon sanitization.
- Draft 2020-12 JSON Schema & Pydantic round-trips, path redaction in diagnostics, human `target_hash` fine-tuning gates, and curated dataset merge invariants.
- Gradio gallery clean-clone fallback (zero model load), live-inference error handling, HTML escaping, bounded temp-dir eviction, and persistent `QwenWorkerClient` daemon recovery.
- Embedded Colab notebook archive checksum and working-tree synchronization (`build_notebook.py --check`).

See [TESTING.md](TESTING.md) for the complete verification breakdown.

---

## 10. Known Limitations & Future Roadmap

### Known Limitations
- **Unmeasured ground-truth transcription accuracy**: Independent human ground-truth annotation (`evaluation/ground_truth.jsonl`) has not been completed; recognizer confidence scores (`0.88–0.99`) measure model probability, not character/word error rates.
- **Scanned form semantics (observed on noisy corporate & scientific forms)**:
  - Forms enclosed by an outer rectangular border can be grouped by `PP-DocLayout-L` + `SLANet_plus` into a single page-spanning table that merges field labels and values into shared cells rather than explicit `key -> value` pairs.
  - Hand-drawn selection circles around printed options (e.g., circled `"Yes"`/`"Organic"`) and filled checkboxes (`[x]`) are not parsed as boolean form widgets, and circled text can be flagged as small diagram ink.
  - Typewritten paragraphs spanning across pre-printed vertical table dividers are split at column boundaries, 2D chemical structures inside bordered table cells are absorbed into table cells rather than standalone figures, and cursive signatures / degraded 1970s–1990s photocopies require human review (`review_required = true`).
- **Local GPU & VLM benchmarking**: Live CUDA 12.6 and `Qwen2.5-VL-3B-Instruct` timings require `CC >= 7.0` and `>= 10 GiB` free VRAM (supported via Colab T4/L4/A100).
- **Evaluated scope**: Only raster page images (`.jpg`, `.jpeg`, `.png`, `.webp`) of English technical documents, catalogs, tabular schedules, and scanned administrative/scientific forms have been evaluated.

### Future Roadmap
- Dedicated form key-value (`question -> answer`) and checkbox/circled-option detection heads for boxed and unboxed forms.
- Native multi-page PDF ingestion and PDF/A text-layer export.
- Hosted GPU (T4/L4) ablation benchmarks for hybrid `Qwen2.5-VL-3B` verification (`Config C`) paired with human-annotated ground truth (CER/WER/TEDS).
- Multilingual PaddleOCR v5 recognition profiles and containerized Linux deployment images.

---

## 11. Documentation Reference

- **Installation & Dependency Profiles**: [docs/INSTALLATION_GUIDE.md](docs/INSTALLATION_GUIDE.md)
- **User Guide (Launchers, Gradio UI & CLI)**: [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- **Operational Handover & 37-Key Config Reference**: [docs/HANDOVER_DETAILS.md](docs/HANDOVER_DETAILS.md)
- **ExtractedPage Schema & Field Dictionary**: [src/DATA_DICTIONARY.md](src/DATA_DICTIONARY.md)
- **Engineering Notes & Verification Record**: [NOTES.md](NOTES.md) · [TESTING.md](TESTING.md)
