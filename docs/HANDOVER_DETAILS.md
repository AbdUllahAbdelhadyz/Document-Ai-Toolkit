# Operational Guide, Data Engineering Handover & Configuration Reference

This guide preserves the complete operational setup, Google Colab execution workflow, output file layout, data-engineering ingestion recipes, human training-approval gate, 33-key configuration reference, CLI commands, and troubleshooting tables for the Document AI pipeline.

For an architectural overview, verified 300-page CPU metrics, benchmark findings, and quickstart commands, see the root [README.md](../README.md).

---

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Local Windows Setup & Execution](#local-windows-setup--execution)
3. [Google Colab Execution](#google-colab-execution)
4. [Workspace & Output File Layout](#workspace--output-file-layout)
5. [Data Engineering Handover & Ingestion](#data-engineering-handover--ingestion)
6. [Configuration Reference](#configuration-reference)
7. [Advanced Python CLI](#advanced-python-cli)
8. [Troubleshooting & Exit Codes](#troubleshooting--exit-codes)

---

## System Requirements

| Area | Verified or enforced | Planning advice and limits |
|---|---|---|
| Windows & Linux Python | Supports 64-bit CPython `3.10`, `3.11`, `3.12`, and `3.13` with verified binary wheel constraints (`config/windows-*.txt`, `config/linux-*.txt`). Primary tested runtime: Windows 11 x64 Python `3.12.10` (`Intel i7-8850H`, 6 physical / 12 logical cores). | Python `3.14+` is excluded until `paddlepaddle` ships `cp314` wheels. Use an AVX-capable x86_64 CPU for Paddle and oneDNN (`MKL-DNN`) acceleration. See [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md). |
| CPU and GPU | Separate mutually exclusive virtual environments: `.venv` (`paddlepaddle==3.2.2` CPU + oneDNN `v3.6.2`) and `.venv-gpu` (`paddlepaddle-gpu==3.2.2` `cu126`). Launchers probe actual `Conv2D/MatMul` kernel execution (`CC >= 7.0`, driver `>= 550.54.14`) and fall back safely to CPU. | On Pascal GPUs (e.g., `Quadro P1000`, `CC 6.1`), `auto` mode automatically selects `.venv` CPU with oneDNN enabled (`~3.5×` faster than non-oneDNN CPU). |
| RAM | Measured 300-page CPU peak RSS was `1,840.23 MiB` (median `1,564.88 MiB`) on a `15.7 GiB` RAM machine. | Aim for 16 GB or more, especially when running other desktop workloads or high-resolution scans. |
| Storage | Keep space for `.venv` (~1.1 GB), cached weights (~150 MB), stage cache, checkpoints, verified originals, crops, overlays and handover ZIP. | Full intermediate variants and diagnostic overlays across 300 pages used ~13.8 GiB (`outputs/visualizations` ~10.8 GiB; `DATA_ENGINEERING_HANDOVER.zip` `303.19 MiB`). Disable `save_intermediate` or `visualize` via CLI config when disk space is tight. |
| Internet | Initial package and missing weight downloads require network access. Colab requires online access and Drive permission. | Local cached weights under `.local\models` or `HDA_MODELS` are reused offline with `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True`. |
| Optional workers | Disabled by default. Kraken `7.3` uses CATMuS-Print Tiny. `Qwen/Qwen2.5-VL-3B-Instruct` uses an isolated `.venv-vlm` / `/content/hda_vlm` Torch `2.6.0` + Transformers `4.51.3` persistent daemon worker with a `10 GiB` free CUDA memory guard. | Check the [Qwen license](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/LICENSE) before enabling VLM assistance. In `device="auto"`, unavailable VLM hardware skips cleanly with a warning. |

---

## Local Windows Setup & Execution

1. Use a fresh checkout or extract the repository into a writable local directory. Keep `setup_environment.bat`, `run_pipeline.bat`, `requirements.txt`, `src` and `config` together. Do not copy another machine's `.venv`.
2. Open PowerShell or CMD in the repository folder. Quote paths containing spaces.
3. Run `.\setup_environment.bat`. Wait for **`SUCCESS. The CPU environment is ready.`** Setup creates or reuses `.venv`, installs [requirements.txt](../requirements.txt) and CPU Paddle under [config/windows-cpu.txt](../config/windows-cpu.txt), runs `pip check`, verifies imports and runs a CPU tensor check.
4. Place supported page images (`.jpg`, `.jpeg`, `.png`, `.webp`, case-insensitive) directly inside one input folder. Subfolders are ignored and source bytes are never modified.
5. Run `.\run_pipeline.bat "D:\Datasets\Documents"` and inspect `outputs\extraction_summary.json` under the printed workspace when finished.

### If Python 3.12 Is Missing

Python itself is installed separately from `pip` packages. You can keep another Python version as your system default. Choose **one** option, reopen PowerShell in the project folder, and rerun `.\setup_environment.bat`:

- **Python Install Manager**: `py install 3.12`
- **uv**: `uv python install 3.12`
- **Official Windows x64 installer**: Download Python 3.12 from [python.org/downloads/windows](https://www.python.org/downloads/windows/) (include `pip` and `py` launcher).

**Recommended Python Version (`3.12`)**: The toolkit supports 64-bit CPython `3.10–3.13` (`3.12` is preferred automatically by `setup_environment.bat` when multiple versions are installed). See [INSTALLATION_GUIDE.md](INSTALLATION_GUIDE.md) for the verified multi-Python wheel matrix and profile constraint files.

### Execution Examples

**Public synthetic single-page check** (available in a clean Git checkout):

```powershell
.\.venv\Scripts\python.exe -m scripts.export_gallery_samples --build-synthetic
```

**Default output workspace and automatic resume** (writes to `D:\Datasets\Documents\Document_AI_Output\`):

```powershell
.\run_pipeline.bat "D:\Datasets\Documents"
```

**Custom output workspace**:

```powershell
.\run_pipeline.bat "D:\Datasets\Documents" "D:\Results\Documents_Run"
```

Repeat the **exact same command** to resume after an interruption. Use a dedicated output workspace per input dataset (it cannot equal or sit inside the input folder, and concurrent writers are blocked via `config/run.json` ownership checks and `.windows.lock`).

**Export-only refresh** (rebuilds simplified JSONL, per-page JSONs, summary, and handover ZIP from saved `outputs/pages.jsonl` without loading models or altering checkpoints/approvals):

```powershell
.\run_pipeline.bat "D:\Datasets\Documents" "D:\Datasets\Documents\Document_AI_Output" --export-only
```

**Help commands**:

```powershell
.\setup_environment.bat --help
.\run_pipeline.bat --help
.\.venv\Scripts\python.exe -m src.cli --help
```

---

## Google Colab Execution

[Historical_Document_AI_Colab.ipynb](../Historical_Document_AI_Colab.ipynb) embeds a self-contained snapshot of the repository source and creates isolated Python 3.12 workers automatically.

1. In Google Drive, create `My Drive/book_image` and upload `.jpg`, `.jpeg`, `.png`, or `.webp` page images directly into it.
2. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and select `Historical_Document_AI_Colab.ipynb`.
3. Under **Runtime → Change runtime type**, select CPU or a compatible GPU (such as T4/L4/A100). Leave `device = 'auto'` to allow automatic CPU fallback if the CUDA driver check (`>= 550.54.14`) fails.
4. In **Section 2**, confirm:
   ```python
   config['input_dir'] = '/content/drive/MyDrive/book_image/'
   config['output_dir'] = '/content/drive/MyDrive/Historical_Document_AI/'
   config['mode'] = 'full'
   config['device'] = 'auto'
   ```
   For a quick two-page smoke test, set `config['mode'] = 'sample'` (`sample_limit = 2`), then switch back to `'full'` for the complete folder.
5. Run **Sections 2–4** (unpacks source, provisions isolated Python 3.12 worker, verifies Paddle device), **Section 5** (authorizes Google Drive), and **Section 6** (processes scans, writes checkpoints, validates schemas, and packages `DATA_ENGINEERING_HANDOVER.zip`).
6. After a session disconnect, reconnect and rerun **Sections 2–6** with identical paths (`resume=True`, `force=False`). To refresh exports only without inference, run **Sections 2–5** and execute `launch(config, 'export')`.
7. **Optional GPU benchmark (Section 21)**: Set `config['device'] = 'gpu'` and `config['enable_vlm'] = True` on a GPU runtime with `>= 10 GiB` free VRAM, then set `RUN_BENCHMARK = True` in Section 21 to benchmark `Qwen/Qwen2.5-VL-3B-Instruct` alongside single- and multi-variant OCR.

---

## Workspace & Output File Layout

All paths below are relative to the output **workspace**:

```text
Document_AI_Output/
├── DATA_ENGINEERING_HANDOVER.zip        portable delivery snapshot (when package_handover=true)
├── outputs/
│   ├── extraction_summary.json         page status totals and asset_issues count
│   ├── extracted_pages.jsonl           primary Data Engineer ingestion file (Schema v1.0)
│   ├── pages/<page_id>.json            indented per-page copy of each simplified record
│   ├── review_required.jsonl           subset of simplified records requiring human review
│   ├── extracted_page.schema.json      JSON Schema Draft 2020-12 contract
│   ├── DATA_DICTIONARY.md              field definitions, types, provenance and null semantics
│   ├── pages.jsonl                     complete technical evidence (Schema v1.1)
│   ├── originals/                      SHA-256-verified copies of source images
│   ├── figures/   symbols/             PNG crops extracted from original pixels
│   ├── ocr/       layout/              native predictor JSON outputs and layout render
│   ├── tables/    preprocessed/        SLANet_plus JSON, table crops and optional variants
│   ├── visualizations/                 diagnostic overlays (layout, ocr, blocks, order, figures, review)
│   ├── review_queue/index.jsonl        training target hashes and exclusion reasons
│   └── finetuning.jsonl                human-approved fine-tuning examples only
├── checkpoints/                        per-page validated Page records for resume
├── cache/                              stage caches and workspace-local model cache
├── config/                             run.json, page.schema.json and approved.json
├── logs/processing.log                 stage timing and exception tracebacks
├── reports/                            processing_report.json, model_benchmark.json,
│                                       environment_report.json, excluded.jsonl and notes
└── evaluation/                         evaluation_report.json, annotation.schema.json and template
```

- `complete + partial + failed == pages`. **`status = "complete"` means enabled pipeline stages finished — it does not verify OCR transcription accuracy.**
- In `extracted_pages.jsonl` and `outputs/pages/<page_id>.json`, `image` and `crop` paths use forward slashes relative to **`outputs/`**. In raw `outputs/pages.jsonl`, crop paths start at the **workspace root**.

---

## Data Engineering Handover & Ingestion

1. Extract `DATA_ENGINEERING_HANDOVER.zip` intact and read `README.md`, `outputs/extraction_summary.json`, and `outputs/DATA_DICTIONARY.md` (source copy at [src/DATA_DICTIONARY.md](../src/DATA_DICTIONARY.md)).
2. Verify counts and record integrity using Python's standard library:

```python
import hashlib
import json
from pathlib import Path

out = Path("outputs")


def rows(name):
    with (out / name).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


summary = json.loads((out / "extraction_summary.json").read_text(encoding="utf-8"))
pages = list(rows("extracted_pages.jsonl"))
by_id = {p["page_id"]: p for p in pages}
assert len(by_id) == len(pages) == summary["pages"]
assert [p for p in pages if p["review_required"]] == list(rows("review_required.jsonl"))
print(summary)
```

3. Inspect original vs. normalized text blocks, verify SHA-256 source images, resolve crops, and traverse relationships:

```python
for p in pages:
    if p["image"]:
        scan = out / p["image"]
        assert hashlib.sha256(scan.read_bytes()).hexdigest() == p["sha256"]
    lines = {line["id"]: line for line in p["lines"]}
    for b in p["text_blocks"]:
        evidence = [lines[key] for key in b["line_ids"]]
        print(b["order"], b["type"], b["text"], b["normalized"], b["review"])
    entries = {e["id"]: e for e in p["catalog_entries"]}
    for f in p["figures"]:
        crop = out / f["crop"] if f["crop"] else None
        print(crop, f["reference"], f["description"], f["description_source"], entries.get(f["description_entry"]))
    for table in p["tables"] + p["price_lists"]:
        for cell in table["cells"]:
            print(cell["row"], cell["column"], cell["text"], cell["bbox"])
```

4. Validate against Draft 2020-12 JSON Schema (`pip install pandas jsonschema` in an analysis environment):

```python
import pandas as pd
from jsonschema import Draft202012Validator

frame = pd.DataFrame.from_records(pages)
print(frame[["page_id", "filename", "status", "review_required"]].head())

schema = json.loads((out / "extracted_page.schema.json").read_text(encoding="utf-8"))
Draft202012Validator.check_schema(schema)
validator = Draft202012Validator(schema)
for p in pages:
    validator.validate(p)
    assert json.loads((out / "pages" / f"{p['page_id']}.json").read_text(encoding="utf-8")) == p
```

### Evidence Joining, Coordinate Conventions & Review Rules

- **Composite keys**: Region IDs (`l1`, `b1`, `t1`, `e1`, `f1`, `s1`) repeat across pages. Always key records by `(dataset, page_id, id)` and verify `sha256` across versions.
- **Coordinates**: All `bbox` fields are half-open `[left, top, right, bottom]` integer pixel coordinates in stored original image orientation (top-left origin `(0, 0)`). Table cells whose predicted polygon fell completely outside the parent table crop preserve logical `(row, column, rowspan, colspan)` topology with `bbox: null` and an explicit page warning.
- **Numeric strings**: Keep `price`, `price_text`, `item_number`, `printed_page_number`, and measurement `value` strings as strings to preserve leading zeros, currency punctuation, and rational fractions. See `metadata.critical_fields` in `pages.jsonl` and [src/DATA_DICTIONARY.md](../src/DATA_DICTIONARY.md).
- **Corrections storage**: Store human review corrections in a separate versioned ledger keyed by `(dataset, page_id, sha256, region_id)` rather than editing generated JSONL files directly.

### Human Approval Gate for Fine-Tuning (`outputs/finetuning.jsonl`)

`outputs/finetuning.jsonl` is empty by default (`0` rows) until a human reviewer verifies an entire page's training target (`outputs/review_queue/index.jsonl`) against the original scan and records `{ "<page_id>": "<exact_target_hash>" }` in `config/approved.json`, followed by a normal pipeline run. Changed image hashes or target structures automatically invalidate stale approvals. Figure descriptions are excluded from training targets.

### Independent 10-Page Ground-Truth Evaluation

Full runs propose 10 stratified non-development pages in `evaluation/ground_truth_template.jsonl` governed by `evaluation/annotation.schema.json`. Copy the template to `evaluation/ground_truth.jsonl`, annotate independently against the original images (`null` = unannotated, `[]` = verified absence), set `"reviewed": true` on completed rows, and run:

```powershell
.\.venv\Scripts\python.exe -m src.cli --config "<workspace>\config\run.json" --command evaluate
```

---

## Configuration Reference

<!-- config-start -->
All 37 keys have portable defaults in `config/default.json`. On Windows, `run_pipeline.bat` defaults to `mode="full"`, `device="auto"` (GPU-first `.venv-gpu` with verified `.venv` CPU fallback), `resume=true`, and `output_dir="<input_dir>\Document_AI_Output"` when not explicitly specified. On Google Colab, `Historical_Document_AI_Colab.ipynb` sets `output_dir="/content/drive/MyDrive/Historical_Document_AI"`. In the table below, **Auto** means default path or hardware discovery is available and **Opt** means optional.

| Key | Purpose | Type | Default | Allowed | Need | Example | Caution |
|---|---|---|---|---|---|---|---|
| `input_dir` | Scan folder | string/null | `null` | directory or Colab Drive lookup | Auto | `D:\Datasets\Scans` | Required locally via CLI/launcher; direct child files only. |
| `output_dir` | Workspace root | string | `runs/output` | writable directory | Auto | `D:\Results\Docs` | Launcher default is `INPUT\Document_AI_Output`. Use one per dataset. |
| `mode` | File selection | string | `full` | `full`, `sample` | Opt | `sample` | Sample refreshes exports using first `sample_limit` files. |
| `sample_limit` | First N sorted files | integer | `2` | ≥1 | Opt | `5` | Ignored in `full` mode. |
| `device` | Paddle device | string | `auto` | `auto`, `cpu`, `gpu` | Opt | `auto` | `auto` verifies CUDA 12.6 kernel execution and falls back to CPU. |
| `resume` | Reuse compatible checkpoints and cache | boolean | `true` | true/false | Opt | `true` | `false` (or `--no-resume`) repeats work. |
| `force` | Bypass checkpoint and stage reuse | boolean | `false` | true/false | Opt | `false` | `true` overrides `resume`. |
| `package_handover` | Write workspace ZIP | boolean | `true` | true/false | Opt | `false` | Disabling renames an earlier archive to `previous-<hash>.zip`. |
| `layout_model` | Region detector | string | `PP-DocLayout-L` | default or `PP-DocLayoutV2` | Opt | `PP-DocLayout-L` | Default pinned and SHA-verified. |
| `detection_model` | Text detector | string | `PP-OCRv5_mobile_det` | compatible Paddle model name | Opt | `PP-OCRv5_mobile_det` | Default pinned and SHA-verified. |
| `recognition_model` | Read detected text | string | `en_PP-OCRv5_mobile_rec` | compatible Paddle model name | Opt | `en_PP-OCRv5_mobile_rec` | English baseline. |
| `table_model` | Table structure | string/null | `SLANet_plus` | default, `SLANet`, `null` | Opt | `SLANet_plus` | `null` skips structure inference; spatial cells remain. |
| `layout_threshold` | Layout proposal cutoff | number | `0.35` | 0–1 | Opt | `0.35` | Higher values can miss faint regions. |
| `detection_threshold` | Text box cutoff | number | `0.4` | 0–1 | Opt | `0.4` | Higher values can miss small print. |
| `review_threshold` | Flag lower OCR scores | number | `0.82` | 0–1 | Opt | `0.82` | Confidence scores never auto-approve training data. |
| `symbol_threshold` | Gate OCR glyph transcription | number | `0.93` | 0–1 | Opt | `0.93` | Uncertain Unicode remains `null`. |
| `batch_size` | Recognition batch size | integer | `1` | ≥1 | Opt | `4` | Controls `text_recognition_batch_size`; pages remain serial. |
| `cpu_threads` | CPU inference threads | integer/null | `null` | ≥1 or `null` | Auto | `6` | `null` auto-selects physical core count (1–16) with oneDNN, or `4` without. |
| `enable_mkldnn` | oneDNN / MKL-DNN CPU acceleration | boolean | `true` | true/false | Opt | `true` | Measured `~3.5×` faster CPU execution on x86_64 with identical outputs; auto-disabled on GPU. |
| `fast_exit_threshold` | Optional single-variant early exit | number/null | `null` | 0–1 or `null` | Opt | `0.96` | Disabled (`null`) by default; skips extra variants only when 1st pass has 0 review flags and mean score ≥ threshold. |
| `reuse_vlm_worker` | Keep Qwen daemon loaded across pages | boolean | `true` | true/false | Opt | `true` | Reuses persistent `--daemon` subprocess with automatic crash/timeout restart. |
| `max_retries` | Extra stage attempts | integer | `2` | 0–6 | Opt | `1` | OOM, `TimeoutError`, and config/value errors do not retry. |
| `timeout` | Seconds per stage attempt | integer | `600` | ≥1 | Opt | `900` | Cooperatively enforced across OCR variants, regional crops, probes, tables, and subprocesses on Windows & Linux. |
| `variants` | Independent OCR inputs | string list | `["gray","normalized","denoised"]` | Nonempty subset of `rgb`, `gray`, `normalized`, `denoised`, `clahe`, `otsu`, `adaptive` | Opt | `["gray"]` | `--fast` sets `["gray"]` with `region_limit=0`. |
| `deskew` | Estimate page skew & unwarp regions | boolean | `true` | true/false | Opt | `true` | Deskews variants, skewed layout (`≥1.5°`), and regional/table crops (`≥1.0°`) while projecting all boxes back to upright EXIF-normalized pixels. |
| `region_limit` | Additional regional OCR cap | integer | `12` | ≥0 | Opt | `12` | `0` skips regional crops and `critical` retries. |
| `save_intermediate` | Save variants and table crop images | boolean | `true` | true/false | Opt | `false` | Disable on large runs when disk space is tight. |
| `visualize` | Render diagnostics and galleries | boolean | `true` | true/false | Opt | `false` | Disables diagnostic PNG overlays when `false`. |
| `visual_limit` | Inventory comparisons and gallery selection | integer | `2` | ≥1 | Opt | `3` | Does not limit extraction or per-page renders. |
| `enable_kraken` | Historical OCR alternatives | boolean | `false` | true/false | Opt | `false` | Requires Kraken and CATMuS weights; skips cleanly in `auto` mode if absent. |
| `kraken_bin` | Kraken executable override | string/null | `null` | executable path or `null` | Auto | `/content/hda_kraken/bin/kraken` | `null` resolves `HDA_KRAKEN_BIN`, `.venv-kraken`, Colab worker, or `PATH`. |
| `enable_vlm` | Local visual suggestions | boolean | `false` | true/false | Opt | `false` | Requires CUDA GPU (≥10 GiB free VRAM) and isolated `.venv-vlm` worker. |
| `vlm_python` | Qwen interpreter override | string/null | `null` | executable path or `null` | Auto | `/content/hda_vlm/bin/python` | `null` resolves `HDA_VLM_PYTHON`, `.venv-vlm`, or Colab `/content/hda_vlm`. |
| `vlm_limit` | Maximum VLM jobs per page | integer | `6` | ≥1 | Opt | `3` | Bounded by remaining stage timeout. |
| `max_tokens` | Generated token cap per VLM job | integer | `192` | ≥1 | Opt | `192` | Markdown JSON code fences are stripped automatically before validation. |
| `instruction` | Training prompt | string | Transcribe and structure the historical document using original pixel coordinates. | text | Opt | `Transcribe this page.` | Affects human-approved training examples only. |
| `training_format` | Training record shape | string | `structured` | `structured`, `messages` | Opt | `messages` | Consumer format for `outputs/finetuning.jsonl`. |
<!-- config-end -->

**Model weight lookup order**: `HDA_MODELS` environment variable → project `.local\models` (via batch launcher / `app.py`) → `<workspace>/cache/models/<model>/<revision>`. Missing model files (`inference.json`, `inference.yml`, `inference.pdiparams`) download automatically from pinned `PaddlePaddle/*` revisions on Hugging Face.

---

## Advanced Python CLI

Run from the repository root:

```powershell
# Sample 2-page CPU run into an isolated trial workspace
.\.venv\Scripts\python.exe -m src.cli --input-dir <scans_dir> --output-dir runs\trial --mode sample --device cpu

# Validate raw Page models against selected input filenames
.\.venv\Scripts\python.exe -m src.cli --config runs\trial\config\run.json --command validate

# Refresh simplified exports and handover ZIP from saved evidence without inference
.\.venv\Scripts\python.exe -m src.cli --command export --input-dir <scans_dir> --output-dir runs\trial

# Debug a single file through a specific stage (analysis, layout, ocr, figures, refinement,
# kraken, critical, blocks, tables, structure, symbols, relationships, vlm, visualizations)
.\.venv\Scripts\python.exe -m src.cli --input-dir <scans_dir> --output-dir runs\debug_ws --command debug --filename page_001.jpg --stage structure

# Diagnose a saved checkpoint's stage timings, warnings, and tracebacks
.\.venv\Scripts\python.exe -m src.cli --config runs\trial\config\run.json --command diagnose --page-id <page_id>
```

---

## Troubleshooting & Exit Codes

Check `$LASTEXITCODE` in PowerShell (or `echo %ERRORLEVEL%` in CMD) after running `setup_environment.bat` or `run_pipeline.bat`:

| Exit Code | `setup_environment.bat` | `run_pipeline.bat` |
|---:|---|---|
| `0` | Environment ready or `--help` | All selected pages `complete` (human review may still be required) or `--help` |
| `1` | Incomplete checkout or unwritable log | Startup, configuration, I/O, packaging, or unexpected runtime error |
| `2` | Invalid arguments or no compatible 64-bit CPython (`3.10–3.13`) found | Invalid usage, missing/empty input, invalid output path, or missing export prerequisites |
| `3` | Cannot create or validate isolated `.venv` | Missing `.venv`, Python version mismatch, or core package pin mismatch |
| `4` | `pip` dependency installation failed | Export preserved, but one or more pages finished `partial` or `failed` |
| `5` | `pip check`, import, hardware, or CPU tensor validation failed | Workspace locked (`.windows.lock`), unrecognized non-empty folder, or owned by another dataset |

| Symptom | Action |
|---|---|
| No compatible Python `3.10–3.13` | Install 64-bit CPython 3.12 (`py install 3.12`, `uv python install 3.12`, or python.org installer) and rerun `.\setup_environment.bat`. |
| Missing `VCRUNTIME140.dll` / `MSVCP140.dll` | Install or repair the [Microsoft Visual C++ x64 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). |
| Missing `torch` or CUDA error | Keep `enable_vlm` and `enable_kraken` `false` on Windows CPU. Core extraction uses PaddlePaddle CPU only. |
| Official layout preview warning | PaddleX may request `PingFang-SC-Regular.ttf`; page status still completes and custom diagnostic overlays in `outputs/visualizations/` still render locally. |
| Gradio localhost startup HTTP 400 / proxy issue | `app.py` sets `NO_PROXY=127.0.0.1,localhost` automatically and binds to `127.0.0.1` (`share=False`). Check local firewall rules if port `7860` is blocked, or pass `--port 7865`. |
| Partial or failed page | Inspect `outputs/extraction_summary.json`, `logs/processing.log`, and `--command diagnose --page-id <id>`. Fix corrupt input images in a separate copy and rerun to resume. |
