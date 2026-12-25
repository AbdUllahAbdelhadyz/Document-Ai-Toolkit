"""Rebuild or verify the uploadable Colab notebook from the source tree. No scan or weights embedded."""

import argparse
import base64
import hashlib
import json
import pprint
import re
import textwrap
import zlib
from pathlib import Path

import nbformat as nb
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK = ROOT / "Historical_Document_AI_Colab.ipynb"
COLAB_DEFAULT_OUTPUT_DIR = "/content/drive/MyDrive/Historical_Document_AI"


def get_embedded_file_paths(root: Path = ROOT) -> list[Path]:
    """Canonical list of repository files embedded into the self-contained Colab notebook."""
    root = Path(root)
    explicit = [
        root / "app.py",
        root / "bootstrap.py",
        root / "pyproject.toml",
        root / "requirements.txt",
        root / "requirements-cpu.txt",
        root / "requirements-gpu.txt",
        root / "requirements-demo.txt",
        root / "requirements-vlm.txt",
        root / "requirements-dev.txt",
        root / "src/DATA_DICTIONARY.md",
        root / "config/default.json",
        root / "config/linux-cpu.txt",
        root / "config/linux-cuda.txt",
        root / "config/windows-cpu.txt",
        root / "config/windows-cuda.txt",
        root / "config/vlm-constraints.txt",
        root / "NOTES.md",
        root / "TESTING.md",
        root / "README.md",
    ]
    found = [
        *sorted(root.glob("src/*.py")),
        *sorted(root.glob("scripts/*.py")),
        *sorted(root.glob("tests/*.py")),
        *sorted(root.glob("docs/*.md")),
        *(p for p in explicit if p.is_file()),
    ]
    seen: set[str] = set()
    unique: list[Path] = []
    for p in found:
        rel = p.relative_to(root).as_posix()
        if rel not in seen:
            seen.add(rel)
            unique.append(p)
    return unique


def build_notebook_object(root: Path = ROOT):
    root = Path(root)
    book = new_notebook(
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "colab": {"name": "Historical_Document_AI_Colab.ipynb", "provenance": []},
            "accelerator": "GPU",
        }
    )

    def add(cell):
        cell.id = f"hda-{len(book.cells):02}"
        book.cells.append(cell)

    def md(s):
        add(new_markdown_cell(textwrap.dedent(s).strip()))

    def code(s, hide=False):
        s = textwrap.dedent(s).strip()
        compile(s, "notebook", "exec")
        add(
            new_code_cell(
                s,
                metadata={"cellView": "form", "jupyter": {"source_hidden": True}}
                if hide
                else {},
            )
        )

    files = get_embedded_file_paths(root)
    bundle = {p.relative_to(root).as_posix(): p.read_text(encoding="utf8") for p in files}
    payload = json.dumps(bundle, ensure_ascii=False).encode("utf8")
    packed = base64.b64encode(zlib.compress(payload, 9)).decode("ascii")
    default = json.loads(bundle["config/default.json"])
    colab_cfg = dict(default, output_dir=COLAB_DEFAULT_OUTPUT_DIR)

    md("""
    # 1 · Historical Document AI

    Turn historical English book and catalog scans into structured text, tables, price lists, illustrations, symbols and evidence for review. **Run sections 2 through 6 for a complete delivery.** Later galleries and evaluation are optional. Run all also works.

    1. Upload this notebook alone. Put JPG, JPEG, PNG or WEBP files directly in `/content/drive/MyDrive/book_image/`. No subfolder search or image count is needed.
    2. Select a GPU runtime such as T4 if available, or CPU. Set the paths in section 2. **Full is the default.** For a trial set `mode` to `'sample'` and keep `sample_limit` at 2. Return to `'full'` for every image.
    3. Run setup and verification. Authorize Google Drive in section 5. Run section 6 once. Keep a single writer per workspace. Check the selected count before the first page.
    4. Open `outputs/extraction_summary.json` and `outputs/extracted_pages.jsonl` inside `My Drive/Historical_Document_AI` or your chosen workspace. Check `outputs/review_required.jsonl` against the scans. A completed page can still contain OCR mistakes.
    5. After a disconnect, reconnect and rerun 2–6 with identical settings, `resume=True` and `force=False`. The isolated runtime can be rebuilt. Drive keeps checkpoints. To refresh **only** the saved exports, run 2–5 then `launch(config, 'export')` in a new cell and stop there.

    **Troubleshooting.** For missing files check the Drive account, mount, spelling and direct file extensions. For downloads check internet and free space. For CUDA errors select CPU, set `device` to `'cpu'` and rerun from 2. Check `logs/processing.log` and page errors for damaged scans or partial results. Keep the workspace and rerun after fixing the cause.
    """)
    md("""
    ## 2 · User configuration — edit only this cell

    **Required each session.** Run to print mode and input. Leave `input_dir` as `None` for the first supported folder in My Drive (`book_image`, then `book_images`) or use `'/content/drive/MyDrive/book_image/'`. Leave `output_dir` at `'/content/drive/MyDrive/Historical_Document_AI'` on Colab or choose a dedicated folder.
    """)
    code(
        "config = "
        + pprint.pformat(colab_cfg, sort_dicts=False, width=95)
        + "\nconfig['output_dir'] = config.get('output_dir') or "
        + repr(COLAB_DEFAULT_OUTPUT_DIR)
        + "\nprint(config['mode'], config['input_dir'] or 'Drive auto-discovery')"
    )
    reference = (
        bundle["docs/HANDOVER_DETAILS.md"]
        .split("<!-- config-start -->", 1)[1]
        .split("<!-- config-end -->", 1)[0]
    )
    md(
        "<details><summary>Configuration reference for all settings</summary>\n\n"
        + reference.strip()
        + "\n\n</details>"
    )
    md("""
    ## 3 · Environment setup
    **Required after every restart. No edits.** Expect the file count and runtime directory. The collapsed cell contains the complete project as a compressed UTF-8 archive. It verifies the SHA-256 checksum and writes readable files to the runtime. The notebook starts isolated workers (CPython 3.10–3.13), leaving the Colab kernel packages untouched.
    """)
    code(
        """#@title Unpack the embedded Python source and documentation
import base64, hashlib, json, os, shutil, subprocess, sys, zlib
from pathlib import Path
COLAB = 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ
if not COLAB:
    try:
        import google.colab
        COLAB = True
    except ImportError:
        COLAB = False
WORK = Path('/content/hda_project') if COLAB else Path.cwd() / '.local/notebook_project'
WORK.mkdir(exist_ok=True, parents=True)
payload = zlib.decompress(base64.b64decode(
"""
        + "\n".join("    " + repr(packed[i : i + 100]) for i in range(0, len(packed), 100))
        + "\n))\nif hashlib.sha256(payload).hexdigest() != "
        + repr(hashlib.sha256(payload).hexdigest())
        + ": raise ValueError('Damaged notebook archive')"
        + """
sources = json.loads(payload)
for name, data in sources.items():
    path = WORK / name
    if not path.resolve().is_relative_to(WORK.resolve()): raise ValueError(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode('utf8'))
print(len(sources), 'files ready in', WORK)
""",
        True,
    )
    md("""
    ### Install the worker
    **Required each session. No edits.** Expect an isolated Python path. Allow time for downloads. If Colab asks for a restart, reconnect and rerun from section 2.
    """)
    code("""
    import runpy
    if COLAB:
        PY = runpy.run_path(str(WORK / 'bootstrap.py'))['setup'](config)
    else:
        PY = Path(sys.executable)
        if config['input_dir'] is None: config['input_dir'] = str(Path.cwd() / 'data_sample')
        if config['output_dir'].startswith('/content/') or config['output_dir'] == 'runs/output':
            config['output_dir'] = str(Path.cwd() / 'runs/notebook')
    print(PY)
    """)
    md("""
    ## 4 · Environment verification
    **Required each session. No edits.** Expect Python, selected device and package versions. The worker imports the modern Paddle interfaces, runs an actual Conv2D/MatMul readiness probe and collects device, CUDA, driver and package information.
    """)
    code("""
    def read_json(path):
        return json.loads(Path(path).read_text(encoding='utf8'))
    def launch(settings, command='run', *args):
        cfg = WORK / 'active.json'
        cfg.write_text(json.dumps(settings, ensure_ascii=False), encoding='utf8')
        subprocess.run([str(PY), '-u', '-m', 'src.cli', '--config', str(cfg), '--command', command, *args],
                       cwd=WORK, check=True)
    def run_pipeline(config):
        launch(config, 'run')
        return read_json(Path(config['output_dir']) / 'reports/processing_report.json')

    probe = WORK / 'probe'
    launch(dict(config, output_dir=str(probe)), 'verify')
    env = read_json(probe / 'reports/environment_report.json')
    print(env['python'], env['device'], env['cuda'])
    print(env['nvidia_smi'][:900])
    print({k: v for k,v in env['packages'].items() if k.lower().startswith(('paddle','numpy','pydantic','opencv'))})
    """)
    md("""
    ## 5 · Google Drive
    **Required each session. No edits.** Approve the Drive request and check the printed workspace. For export-only stop after this cell and run `launch(config, 'export')` separately.
    """)
    code("""
    if COLAB:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
    ROOT = Path(config['output_dir'])
    OUT = ROOT / 'outputs'
    if COLAB and not ROOT.resolve().is_relative_to(Path('/content/drive').resolve()):
        print("Warning: results outside mounted Drive can be lost on disconnection.")
    print('Workspace', ROOT)
    """)
    md("""
    ## 6 · Process the selected scans and create the delivery
    **Required for a normal run or resume. No edits.** Expect file counts, page progress, validation results and exact paths.
    """)
    code("""
    if ROOT.exists() and any(ROOT.iterdir()) and not (ROOT/'config/run.json').is_file():
        raise ValueError('Choose an empty output folder or a previous pipeline workspace.')
    result = run_pipeline(config)
    print('Processing report', result)
    for name in sources:
        dest = ROOT / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(WORK / name, dest)
    print('Structured data', OUT/'extracted_pages.jsonl')
    """)
    md("""
    ## 7 · Optional inventory and galleries

    **No edits.** Run after 6 for image checks and to initialize the following galleries.
    """)
    code("""
    from PIL import Image, ImageDraw
    if 'display' not in globals():
        from IPython.display import display
    def gallery(items, width=340, columns=3):
        if not config['visualize']: return
        items = [(str(k), Path(p)) for k,p in items if Path(p).is_file()]
        if not items: return
        cols = min(len(items),columns)
        rows = (len(items)+cols-1)//cols
        height = int(width*1.42)+32
        canvas = Image.new('RGB',(cols*width,rows*height),'#f3f1ec')
        pen = ImageDraw.Draw(canvas)
        for j,(label,path) in enumerate(items):
            x,y = j%cols*width,j//cols*height
            pen.text((x+7,y+5),label[:46],fill='#182c36',font_size=14)
            try:
                with Image.open(path) as im:
                    im.thumbnail((width-8,height-32))
                    canvas.paste(im.convert('RGB'),(x+(width-im.width)//2,y+25))
            except OSError as e: print(path,e)
        display(canvas)
    launch(config, 'inspect')
    inventory = read_json(ROOT / 'reports/inventory.json')
    limit = config['visual_limit']
    for row in inventory[:limit]: print(row)
    gallery([(r['filename'],r['path']) for r in inventory[:limit] if 'error' not in r],440,2)
    first = inventory[0]['page_id']
    """)
    md("""
    ## 8 · Preprocessing
    **Optional. No edits.** Run after section 7 in this session.
    """)
    code("""
    for r in inventory[:limit]:
        gallery([(n, ROOT / 'cache' / (r['page_id']+'_compare_'+n+'.png'))
                 for n in ['rgb','gray','normalized','denoised','clahe','otsu','adaptive']],300,4)
    """)
    md("""
    ## 9 · First-page layout
    **Optional. No edits.** Read the first saved checkpoint and compare layout overlays.
    """)
    code("""
    def debug(stage, filename=None):
        row = next(x for x in inventory if x['filename']==filename) if filename else inventory[0]
        launch(config, 'debug', '--filename', row['filename'], '--stage', stage, '--force')
        return read_json(ROOT / 'cache' / (row['page_id']+'_preview.json'))
    def diagnose(page_id):
        launch(config,'diagnose','--page-id',page_id)
    def overlays(page, names):
        gallery([(n,OUT/'visualizations'/(page['page_id']+'_'+n+'.png')) for n in names],450,2)
    def checkpoint(page_id):
        return read_json(ROOT / 'checkpoints' / (page_id+'.json'))
    page = checkpoint(first)
    print(page['models'])
    print('Overlaps',page['metadata'].get('overlaps',[])[:12])
    print(page['layout'][:5])
    gallery([('Official',OUT/'layout'/(first+'_layout.png')),
             ('Native boxes',OUT/'visualizations'/(first+'_layout.png'))],460,2)
    """)
    md("""
    ## 10 · OCR and reading order
    **Optional. No edits.** Inspect the page boundary and excluded OCR before reading the ordered blocks.
    """)
    code("""
    print(page['metadata'].get('variants'))
    print(page['metadata'].get('order_method'))
    for b in page['text_blocks'][:12]: print(b['order'], b['type'], (b['text'] or '')[:115])
    print(page['target_page'],page['quality'].get('excluded'))
    overlays(page,['target','raw_ocr','ocr','suppressed','blocks','order'])
    """)
    md("""
    ## 11 · Tables and catalog entries
    **Optional. No edits.** Ruled regions and aligned columns use spatial cells and optional SLANet_plus structure.
    """)
    code("""
    def show_tables(page):
        for t in page['tables'][:4]:
            print(t['id'], t['method'], t['bbox'])
            for cell in t['cells'][:24]: print(cell['row'],cell['column'],cell['rowspan'],cell['colspan'],cell['text'])
        for e in page['catalog_entries'][:12]:
            print(e['item_number'], e['product_name'],e['price_text'],e['currency'],e['currency_source'],e['figure_reference'])
            for m in e['measurements']:
                print('   ', m['line_id'], m['text'], m['value'], m['unit'], m['alternatives'], 'review', m['review'])
        for t in page['price_lists']: print(t['columns'],t['entry_ids'])
        overlays(page,['catalog'])
        gallery([(t['id'],OUT/'tables'/(page['page_id']+'_'+t['id']+'.png')) for t in page['tables'][:4]])
    show_tables(page)
    """)
    md("""
    ## 12 · Illustrations
    **Optional. No edits.** Connected ink groups and layout proposals are checked against OCR evidence.
    """)
    code("""
    def show_figures(page):
        overlays(page,['figures'])
        gallery([(f['id']+'  ref '+str(f['reference']),ROOT/f['crop']) for f in page['figures'][:9]],280,3)
        for f in page['figures'][:9]: print(f['id'],f['reference'],f['description'],f['description_source'],f['description_entry'])
    show_figures(page)
    """)
    md("""
    ## 13 · Scientific symbols
    **Optional. No edits.** Only isolated OCR signs or conservative component candidates are proposed.
    """)
    code("""
    def show_symbols(page):
        print('Symbol candidates',len(page['symbols']))
        gallery([(s['id']+' '+str(s['unicode'])+' '+str(s['word']),ROOT/s['crop']) for s in page['symbols'][:12]],165,4)
    show_symbols(page)
    """)
    md("""
    ## 14 · Optional local workers
    **Optional. No edits.** Kraken uses [CATMuS-Print Tiny](https://zenodo.org/records/10602357) on flagged lines. Qwen runs in FP16 with a 10 GiB free-VRAM guard.
    """)
    code("""
    print({k:page['metadata'].get('stages',{}).get(k) for k in ['kraken','vlm']})
    print('Generated suggestions', page['generated'][:3])
    print('Kraken alternatives', [a for l in page['lines'] for a in l['alternatives'] if 'CATMuS' in a['source']][:4])
    """)
    md("""
    ## 15 · Relationships
    **Optional. No edits.** Each candidate points to evidence on the same page.
    """)
    code("""
    for link in page['relationships'][:18]: print(link)
    print('Refinement',page['metadata'].get('refined_regions',[])[:2])
    """)
    md("""
    ## 16 · JSON validation
    **Optional. No edits.** The worker applies Pydantic validation to every stage and final record.
    """)
    code("""
    schema = read_json(ROOT/'config/page.schema.json')
    print('Page fields',list(schema['properties']))
    print('Quality', page['quality'])
    print('Warnings',page['warnings'][:10], 'Errors',page['errors'])
    """)
    md("""
    ## 17 · Single-page test
    **Optional. No edits.** Inspect the first checkpoint before scaling.
    """)
    code("""
    def summary(p):
        print(p['filename'],p['status'],round(p['seconds'],2),'s',
              {k:len(p[k]) for k in ('lines','text_blocks','tables','catalog_entries','figures','symbols')})
        if p['errors']: print(p['errors'])
    summary(page)
    for k,v in page['metadata'].get('stages',{}).items(): print(k,v['status'],round(v.get('seconds',0),2))
    overlays(page,['review'])
    """)
    md("""
    ## 18 · More pages
    **Optional. No edits.** Inspect additional selected pages up to `visual_limit`.
    """)
    code("""
    for r in inventory[1:limit]:
        p = checkpoint(r['page_id'])
        summary(p)
        overlays(p,['layout','target','raw_ocr','ocr','suppressed','blocks','order','review'])
        show_tables(p)
        show_figures(p)
        show_symbols(p)
    """)
    md("""
    ## 19 · Ten-page evaluation
    **Optional. No cell edits.** Rerun after annotation changes with sections 2–5 loaded.
    """)
    code("""
    launch(config,'evaluate')
    print(json.dumps(read_json(ROOT/'evaluation/evaluation_report.json'),indent=2)[:4000])
    """)
    md("""
    ## 20 · Final exports and reports
    **Optional. No edits.** Recheck the current selection after sections 2–6.
    """)
    code("""
    launch(config,'validate')
    print(read_json(OUT/'extraction_summary.json'))
    for f in [OUT/'pages.jsonl', OUT/'extracted_pages.jsonl', OUT/'review_required.jsonl',
              OUT/'extracted_page.schema.json', OUT/'DATA_DICTIONARY.md',
              OUT/'finetuning.jsonl',ROOT/'reports/NOTES.md',
              ROOT/'reports/model_benchmark.json', ROOT/'evaluation/evaluation_report.json']:
        print(f, f.stat().st_size,'bytes')
    print(read_json(ROOT/'reports/processing_report.json'))
    print((ROOT/'reports/development_report.md').read_text(encoding='utf8')[:1600])
    """)
    md("""
    ## 21 · Optional controlled OCR & Qwen2.5-VL benchmark
    **Optional. No edits required for preview.** Defaults to `RUN_BENCHMARK = False` (`--dry-run`).
    """)
    code("""
    RUN_BENCHMARK = False
    MANIFEST_PATH = WORK / 'config/benchmark_manifest.json'
    bench_args = [str(PY), '-u', '-m', 'scripts.benchmark_vlm_vs_ocr']
    if not MANIFEST_PATH.is_file():
        bench_args.append('--check-env')
    else:
        bench_args += [
            '--manifest', str(MANIFEST_PATH),
            '--configs', 'A', 'B1', 'B2', 'C',
        ]
        if config.get('input_dir'):
            bench_args += ['--input-dir', str(config['input_dir'])]
        if not RUN_BENCHMARK:
            bench_args.append('--dry-run')
        else:
            bench_out = ROOT / 'benchmark_runs'
            bench_args += [
                '--output-dir', str(bench_out),
                '--report-json', str(ROOT / 'reports/benchmark_ocr_vs_vlm_colab.json'),
                '--report-md', str(ROOT / 'reports/BENCHMARK_OCR_VS_VLM_COLAB.md'),
            ]
    subprocess.run(bench_args, cwd=WORK, check=True)
    """)

    nb.validate(book)
    return book, len(payload), len(bundle)


def verify_notebook_sync(
    notebook_path: Path = DEFAULT_NOTEBOOK,
    root: Path = ROOT,
) -> tuple[bool, list[str]]:
    """Verify embedded notebook archive matches on-disk repository files byte-for-byte."""
    notebook_path = Path(notebook_path)
    root = Path(root)
    issues: list[str] = []
    if not notebook_path.is_file():
        return False, [f"Notebook file missing: {notebook_path}"]

    book = nb.read(notebook_path, as_version=4)
    nb.validate(book)

    unpack_src = None
    for cell in book.cells:
        if cell.cell_type == "code" and "zlib.decompress(base64.b64decode(" in cell.source:
            unpack_src = cell.source
            break
    if not unpack_src:
        return False, ["Could not locate embedded source unpack cell in notebook."]

    m_b64 = re.search(r"b64decode\(\s*((?:\s*'[^']*')+|\s*(?:\s*\"[^\"]*\")+)\s*\)", unpack_src)
    m_sha = re.search(r"hexdigest\(\)\s*!=\s*['\"]([0-9a-f]{64})['\"]", unpack_src)
    if not m_b64 or not m_sha:
        return False, ["Could not parse base64 payload or SHA-256 guard in unpack cell."]

    b64_chunks = re.findall(r"['\"]([^'\"]*)['\"]", m_b64.group(1))
    raw_bytes = zlib.decompress(base64.b64decode("".join(b64_chunks)))
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if actual_sha != m_sha.group(1):
        issues.append(f"Embedded payload SHA-256 mismatch: expected {m_sha.group(1)}, got {actual_sha}")

    embedded: dict[str, str] = json.loads(raw_bytes.decode("utf8"))
    expected_files = {
        p.relative_to(root).as_posix(): p.read_text(encoding="utf8")
        for p in get_embedded_file_paths(root)
    }

    missing_in_nb = sorted(set(expected_files) - set(embedded))
    extra_in_nb = sorted(set(embedded) - set(expected_files))
    out_of_sync = sorted(
        k for k in (set(expected_files) & set(embedded)) if expected_files[k] != embedded[k]
    )

    if missing_in_nb:
        issues.append(f"Files missing from notebook archive: {missing_in_nb}")
    if extra_in_nb:
        issues.append(f"Stale extra files in notebook archive: {extra_in_nb}")
    if out_of_sync:
        issues.append(f"Files out of sync with working tree: {out_of_sync}")

    return len(issues) == 0, issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify notebook sync without writing")
    parser.add_argument("--notebook", default=str(DEFAULT_NOTEBOOK))
    args = parser.parse_args()

    nb_path = Path(args.notebook)
    if args.check:
        ok, issues = verify_notebook_sync(nb_path, ROOT)
        if ok:
            print(f"Notebook archive is synchronized ({len(get_embedded_file_paths(ROOT))} files verified).")
            return 0
        for issue in issues:
            print("ERROR:", issue)
        return 1

    book, payload_bytes, count = build_notebook_object(ROOT)
    nb.write(book, nb_path)
    ok, issues = verify_notebook_sync(nb_path, ROOT)
    if not ok:
        raise RuntimeError(f"Notebook verification failed after write: {issues}")
    print(len(book.cells), "cells", count, "embedded files", payload_bytes, "source bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
