# User Guide — Batch Processing, Gradio App & Evaluation

This guide explains day-to-day usage of the Document AI toolkit through the Windows batch launchers, the interactive local Gradio web application, and the Python CLI.

For initial setup and dependency profiles, start with [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md). For JSONL schema contracts and downstream Python/Pandas ingestion recipes, see [HANDOVER_DETAILS.md](HANDOVER_DETAILS.md) and [src/DATA_DICTIONARY.md](../src/DATA_DICTIONARY.md).

---

## 1. Three Primary Windows Launchers

All three launchers support double-click execution (with interactive prompts when arguments are omitted), command-line automation, paths containing spaces, offline `.local\models` cache reuse, and automatic GPU-first environment selection (`.venv-gpu` when verified ready, falling back safely to `.venv` CPU):

| Launcher | Purpose |
|---|---|
| `setup_environment.bat` | Provisions or verifies `.venv` (and `.venv-gpu` when supported) and validates live Paddle inference kernels |
| `run_pipeline.bat` | Batch-processes a folder of `.jpg`, `.jpeg`, `.png`, or `.webp` document images (or refreshes/validates existing workspaces) |
| `run_app.bat` | Starts the local Gradio web interface (`127.0.0.1`) and opens your browser automatically once HTTP readiness succeeds |

---

## 2. Batch Document Processing (`run_pipeline.bat`)

### Interactive Mode (Double-Click or No Arguments)
Double-clicking `run_pipeline.bat` (or running `.\run_pipeline.bat` in an interactive console without arguments) prompts step-by-step for:
1. Input folder containing `.jpg`, `.jpeg`, `.png`, or `.webp` images
2. Output workspace folder (defaults to `<input_folder>\Document_AI_Output`)
3. Processing mode (`Full Reconciliation` vs. `Fast Single-Variant`)
4. Runtime device (`auto` GPU-first with CPU fallback, `gpu`, or `cpu`)

### Direct Command-Line Batch Runs
```powershell
# Standard Full Reconciliation run (auto GPU-first -> CPU fallback, automatic checkpoint resume)
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Run"

# Fast Mode (single grayscale OCR pass, region_limit=0 — ~2.5x faster than 3-variant Full Mode)
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Fast" --fast

# Explicit CPU or GPU device enforcement
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Run" --device cpu
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Run" --device gpu

# Quick 2-page smoke test (--mode sample)
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Smoke_Test" --mode sample

# Force full reprocessing from scratch (ignores existing checkpoints)
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Run" --force

# Rebuild simplified JSONL, per-page JSONs, summary & handover ZIP without running models
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Run" --export-only

# Validate saved outputs/pages.jsonl against strict Pydantic & input file contracts
.\run_pipeline.bat "D:\Datasets\Document Scans" "D:\Workspaces\Document_Run" --validate-only
```

### Interruption & Resume Behavior
- Every completed page writes an atomic validated checkpoint to `<workspace>\checkpoints\<page_id>.json` and intermediate stage progress to `<workspace>\cache\<page_id>.json`.
- If a batch is interrupted, rerun the **exact same command** to skip completed pages (`cached []`) and resume remaining or `partial` pages.
- Each workspace is protected by a `filelock` mutex (`<workspace>\.workspace.lock`) and `config\run.json` dataset-ownership checks so two concurrent runs cannot corrupt the same output folder.

---

## 3. Interactive Local Web Application (`run_app.bat` / `app.py`)

Launch the local Gradio interface:

```powershell
# Starts Gradio on 127.0.0.1:7860 (or next free port) and opens the browser when ready
.\run_app.bat

# Custom port, headless startup (no auto-browser), or explicit CPU thread cap
.\run_app.bat --port 7865 --no-browser --device auto
.\.venv\Scripts\python.exe app.py --host 127.0.0.1 --port 7860 --device auto --cpu-threads 6
```

### Tab 1 — Gallery & Precomputed Results (Zero Model Loading)
- Browse precomputed document bundles immediately without loading PaddleOCR or layout weights.
- On a clean checkout without private scans, the gallery loads the public synthetic technical schedule (`assets/samples/synthetic_demo/`).
- To populate representative samples from your own completed workspace into Git-ignored `assets/samples/local/`:
  ```powershell
  .\.venv\Scripts\python.exe -m scripts.export_gallery_samples --workspace "D:\Workspaces\Document_Run" --limit 5
  ```
- Switching diagnostic overlay layers (`Original`, `Layout Detection`, `Refined OCR`, `Text Blocks`, `Reading Order`, `Figures & Labels`, `Tables, Objects & Entries`, `Review Queue`, `Page Isolation`, `Excluded OCR`) updates only the image view from in-memory session state without reloading JSON artifacts.

### Tab 2 — Live Inference (Isolated Temporary Workspaces)
- Upload any `.jpg`, `.jpeg`, `.png`, or `.webp` page image and choose **Fast Mode** (`~11–13 s` on synthetic spec with oneDNN CPU acceleration) or **Full Reconciliation Mode** (`~25–30 s`).
- Live stage progress is session-isolated per request, temporary workspaces (`hda_gradio_*`) are automatically bounded and cleaned up, and all rendered OCR strings/filenames are HTML-escaped.
- Download the validated `ExtractedPage` JSON directly from the right-hand summary panel.

> **Confidence vs. Accuracy**: Mean OCR confidence shown in the UI reflects recognizer probability scores only. Always inspect `review_required` flags and original image crops for critical numbers, fractions, and prices.

---

## 4. Direct Python CLI & Performance Tuning

For scripted workflows, invoke `src.cli` directly:

```powershell
# Verify environment, active device, and model readiness
.\.venv\Scripts\python.exe -m src.cli --output-dir runs\env_check --command verify

# Inspect input image dimensions, SHA-256 duplicates, EXIF orientation, and skew angles
.\.venv\Scripts\python.exe -m src.cli --input-dir "D:\Scans" --output-dir runs\inspect --command inspect

# Run extraction with custom CPU thread count or MKL-DNN disabled
.\.venv\Scripts\python.exe -m src.cli --input-dir "D:\Scans" --output-dir runs\trial --cpu-threads 6
.\.venv\Scripts\python.exe -m src.cli --input-dir "D:\Scans" --output-dir runs\trial --no-mkldnn

# Step-by-step single-page stage debugging
.\.venv\Scripts\python.exe -m src.cli --input-dir "D:\Scans" --output-dir runs\debug --command debug --filename page_001.jpg --stage structure

# Diagnose a specific page checkpoint's timings, warnings, and tracebacks
.\.venv\Scripts\python.exe -m src.cli --config runs\trial\config\run.json --command diagnose --page-id <page_id>
```

### Optional Quality-Affecting Fast-Exit (`fast_exit_threshold`)
By default, `fast_exit_threshold` is `null` (disabled) so Full Mode always reconciles all three configured variants (`gray`, `normalized`, `denoised`). In custom JSON configs on clean modern scans, setting `"fast_exit_threshold": 0.96` skips remaining full-page variants when the first pass (`gray`) produces `>= 3` lines with zero review flags and mean recognizer confidence `>= 0.96`.

---

## 5. Quality Review, Fine-Tuning Gate & Ground-Truth Evaluation

1. **Primary outputs**:
   - `<workspace>\outputs\extraction_summary.json`: Run status totals and `asset_issues` count.
   - `<workspace>\outputs\extracted_pages.jsonl`: Simplified `ExtractedPage` records (`schema_version = "1.0"`).
   - `<workspace>\outputs\review_required.jsonl`: Pages flagged for human inspection.
   - `<workspace>\DATA_ENGINEERING_HANDOVER.zip`: Self-contained delivery archive.
2. **Human fine-tuning approval gate (`outputs/finetuning.jsonl`)**:
   - Empty by default (`0` rows). A page enters `finetuning.jsonl` only when its exact `target_hash` from `outputs/review_queue/index.jsonl` is recorded in `<workspace>\config\approved.json` (`{ "<page_id>": "<target_hash>" }`).
3. **Ground-truth evaluation (`--command evaluate`)**:
   - Full runs generate a 10-page stratified annotation template at `<workspace>\evaluation\ground_truth_template.jsonl`.
   - Copy to `<workspace>\evaluation\ground_truth.jsonl`, complete independent human annotations, set `"reviewed": true`, and run:
     ```powershell
     .\.venv\Scripts\python.exe -m src.cli --config "<workspace>\config\run.json" --command evaluate
     ```
   - A programmatic synthetic fixture (`assets/samples/synthetic_demo/synthetic_ground_truth.json`) is included purely for automated pipeline regression testing and must never be reported as historical document accuracy.
