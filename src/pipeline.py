"""Serial, restartable processing. Exactly one checkpoint per named input."""

import gc
import logging
import signal
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import psutil

from . import critical, objects, refinement, text
from . import imaging as im
from .engines import Engines, ocr, parse_layout, version
from .handover import write_handover
from .schema import Config, Page, atomic, digest, jsonl, load, save, validate

STAGES = [
    "analysis",
    "layout",
    "ocr",
    "figures",
    "refinement",
    "kraken",
    "critical",
    "blocks",
    "tables",
    "structure",
    "symbols",
    "relationships",
    "vlm",
    "visualizations",
]

_DEADLINE_STATE = threading.local()


def check_deadline() -> None:
    """Cooperatively enforce per-stage time budgets on Windows and worker threads."""
    expires_at = getattr(_DEADLINE_STATE, "expires_at", None)
    limit = getattr(_DEADLINE_STATE, "seconds", None)
    if expires_at is not None and time.monotonic() > expires_at:
        raise TimeoutError(f"Exceeded {limit} seconds")


def remaining_deadline(default: float) -> float:
    """Return remaining seconds in the active stage budget, or raise TimeoutError if expired."""
    expires_at = getattr(_DEADLINE_STATE, "expires_at", None)
    limit = getattr(_DEADLINE_STATE, "seconds", None)
    if expires_at is None:
        return float(default)
    rem = expires_at - time.monotonic()
    if rem <= 0:
        raise TimeoutError(f"Exceeded {limit} seconds")
    return max(0.05, rem)


@contextmanager
def deadline(seconds):
    def expired(*_):
        raise TimeoutError(f"Exceeded {seconds} seconds")

    enabled = (
        hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    prev_expires = getattr(_DEADLINE_STATE, "expires_at", None)
    prev_seconds = getattr(_DEADLINE_STATE, "seconds", None)
    start = time.monotonic()
    _DEADLINE_STATE.expires_at = start + seconds
    _DEADLINE_STATE.seconds = seconds
    if enabled:
        old = signal.signal(signal.SIGALRM, expired)
        if seconds >= 1 and float(seconds).is_integer():
            signal.setitimer(signal.ITIMER_REAL, seconds)
        else:
            signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
        if time.monotonic() - start > seconds:
            expired()
    finally:
        _DEADLINE_STATE.expires_at = prev_expires
        _DEADLINE_STATE.seconds = prev_seconds
        if enabled:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


def attempt(task, c, label):
    for n in range(c.max_retries + 1):
        try:
            with deadline(c.timeout):
                return task()
        except Exception as e:
            logging.exception("%s attempt %s", label, n + 1)
            oom = isinstance(e, MemoryError) or any(
                k in str(e).lower()
                for k in [
                    "out of memory",
                    "resourceexhausted",
                    "cuda_error_out_of_memory",
                ]
            )
            if oom:
                gc.collect()
                if (
                    "paddle" in sys.modules
                    and sys.modules["paddle"].device.is_compiled_with_cuda()
                ):
                    sys.modules["paddle"].device.cuda.empty_cache()
            if (
                n >= c.max_retries
                or oom
                or isinstance(
                    e, (ImportError, FileNotFoundError, ValueError, TimeoutError)
                )
            ):
                raise
            time.sleep(min(60, 2**n * (5 if "429" in str(e) else 1)))


def page_id(f):
    return "p_" + digest(f.name)[:20]


def signature(c):
    ignored = {
        "mode",
        "sample_limit",
        "resume",
        "force",
        "visual_limit",
        "package_handover",
        "training_format",
        "instruction",
        "max_retries",
        "timeout",
        "cpu_threads",
        "enable_mkldnn",
        "reuse_vlm_worker",
    }
    return digest(
        [
            c.model_dump(exclude=ignored),
            {
                f.name: im.checksum(f)
                for f in sorted(Path(__file__).parent.glob("*.py"))
            },
            {
                x: version(x)
                for x in [
                    "paddleocr",
                    "paddlex",
                    "paddlepaddle",
                    "paddlepaddle-gpu",
                    "numpy",
                    "opencv-contrib-python",
                ]
            },
        ]
    )


def do_stage(stage, p, rgb, c, eng):
    if stage == "analysis":
        p.quality = im.analyze(rgb)
        p.blank = (
            "blank"
            if p.quality["uniform_white"]
            else ("candidate" if p.quality["blank_candidate"] else "nonblank")
        )
        p.metadata["angle"] = im.skew(rgb) if c.deskew else 0.0
    elif stage == "layout":
        angle = float(p.metadata.get("angle", 0.0) or 0.0)
        if abs(angle) >= 1.5:
            rgb_rot, m_rot = im.prepare(rgb, "rgb", angle)
            inv_rot = im.cv2.invertAffineTransform(m_rot)
            p.layout = parse_layout(eng.predict("layout", rgb_rot, p, "layout"), p, inv_m=inv_rot)
        else:
            p.layout = parse_layout(eng.predict("layout", rgb, p, "layout"), p)
    elif stage == "ocr":
        p.lines = ocr(rgb, p, c, eng)
    elif stage == "refinement":
        refinement.refine(rgb, p, c)
    elif stage == "critical":
        critical.verify(rgb, p, c, eng)
    elif stage == "blocks":
        p.catalog_entries = text.catalog(p)
        p.price_lists = text.price_lists(p)
        p.text_blocks = text.blocks(p)
    elif stage == "tables":
        p.tables = text.tables(rgb, p, c, eng)
    elif stage == "structure":
        for t in p.tables:
            check_deadline()
            text.recognize_table(rgb, t, p, eng)
    elif stage == "figures":
        p.figures = objects.figures(rgb, p, c)
    elif stage == "symbols":
        p.symbols = objects.symbols(rgb, p, c)
    elif stage == "relationships":
        p.relationships = objects.relationships(p)
    elif stage == "visualizations":
        im.render(rgb, p, c)
    elif stage in ("kraken", "vlm"):
        from .optional import kraken, vlm

        if stage == "kraken":
            kraken(rgb, p, c)
        else:
            vlm(rgb, p, c, eng=eng)
    else:
        raise ValueError(stage)


class Peak:
    def __init__(self):
        self.stop = threading.Event()
        self.mb = 0.0

    def sample(self):
        proc = psutil.Process()
        while True:
            try:
                rss = proc.memory_info().rss + sum(
                    q.memory_info().rss for q in proc.children(recursive=True)
                )
                self.mb = max(self.mb, rss / 2**20)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                logging.debug("Child exited during sampling")
            if self.stop.wait(0.25):
                break

    def __enter__(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def safe_checkpoint(path, key):
    if path.exists():
        try:
            data = Page.model_validate(load(path))
            if data.metadata.get("cache_key") == key:
                return data
        except (OSError, ValueError):
            logging.exception("Rebuilding damaged checkpoint %s", path)
    return None


def process(f, c, eng, sig, seen, through=None, progress_callback=None):
    start = time.monotonic()
    pid = page_id(f)
    dest = c.root / f"checkpoints/{pid}.json"
    cache = c.root / f"cache/{pid}.json"
    p = Page(page_id=pid, filename=f.name, metadata={"stages": {}, "path": str(f)})
    try:
        sha = im.checksum(f)
        key = digest([sha, sig, str(f)])
        duplicate = seen.setdefault(sha, pid)
        dup = None if duplicate == pid else duplicate
        p.metadata.update(
            sha256=sha, cache_key=key, duplicate_of=dup, bytes=f.stat().st_size
        )
        resume = c.resume and not c.force
        if resume and not through:
            prev = safe_checkpoint(dest, key)
            if (
                prev
                and prev.status == "complete"
                and all((c.root / x.crop).exists() for x in prev.figures + prev.symbols)
            ):
                if prev.metadata.get("duplicate_of") != dup:
                    prev.metadata["duplicate_of"] = dup
                    save(dest, prev.model_dump())
                return prev, True
        exif_rot = im.exif_orientation(f)
        if exif_rot != 1:
            p.metadata["exif_orientation"] = exif_rot
        rgb = im.read(f)
        p.height, p.width = rgb.shape[:2]
        cached = safe_checkpoint(cache, key) if resume else None
        if (
            cached
            and all((c.root / x.crop).exists() for x in cached.figures + cached.symbols)
            and (
                not through
                or len(cached.metadata["stages"]) <= STAGES.index(through) + 1
            )
        ):
            p = cached
            p.metadata["duplicate_of"] = dup
        with Peak() as peak:
            for stage_idx, stage in enumerate(STAGES):
                stages = p.metadata["stages"]
                if stage in stages:
                    if stage == through:
                        break
                    continue
                disabled = (
                    stage == "vlm"
                    and not c.enable_vlm
                    or stage == "kraken"
                    and not c.enable_kraken
                    or stage == "structure"
                    and (not c.table_model or not p.tables)
                    or stage == "visualizations"
                    and not c.visualize
                )
                if disabled or (p.blank == "blank" and stage != "visualizations"):
                    stages[stage] = {"status": "skipped"}
                else:
                    t = time.monotonic()
                    logging.info("%s %s", pid, stage)
                    if progress_callback is not None:
                        try:
                            progress_callback(stage, stage_idx, len(STAGES))
                        except Exception:
                            logging.debug("Progress callback error ignored", exc_info=True)
                    try:

                        def work(p=p, stage=stage):
                            draft = p.model_copy(deep=True)
                            do_stage(stage, draft, rgb, c, eng)
                            return validate(draft)

                        p = attempt(work, c, stage)
                        stages = p.metadata["stages"]
                        stages[stage] = {
                            "status": "ok",
                            "seconds": time.monotonic() - t,
                        }
                    except Exception as e:
                        logging.exception("Stage failed on %s", f)
                        model_key = {
                            "structure": "table",
                            "ocr": "ocr",
                            "layout": "layout",
                        }.get(stage)
                        if (
                            isinstance(eng, Engines)
                            and model_key
                            and model_key not in eng.loaded
                        ):
                            eng.disabled[model_key] = (
                                f"Initialization failed earlier in this run: {e}"
                            )
                        p.errors.append(f"{stage}: {type(e).__name__}: {e}")
                        stages[stage] = {
                            "status": "failed",
                            "seconds": time.monotonic() - t,
                            "trace": traceback.format_exc(),
                        }
                    for key in {
                        "layout": ["layout"],
                        "ocr": ["detection", "recognition"],
                        "structure": ["table"],
                    }.get(stage, []):
                        if key in eng.verified:
                            p.models[key] = eng.verified[key]
                    p.models["packages"] = {
                        x: version(x)
                        for x in [
                            "paddlepaddle",
                            "paddlepaddle-gpu",
                            "paddleocr",
                            "paddlex",
                        ]
                    }
                    if not p.errors and stage in (
                        "analysis",
                        "layout",
                        "ocr",
                        "critical",
                        "structure",
                        "relationships",
                        "vlm",
                    ):
                        p.seconds += time.monotonic() - start
                        save(cache, p.model_dump())
                        start = time.monotonic()
                if stage == through:
                    break
        p.metadata["peak_rss_mib"] = max(peak.mb, p.metadata.get("peak_rss_mib", 0))
        p.status = "partial" if p.errors or through else "complete"
        if all(
            p.metadata["stages"].get(k, {}).get("status") == "failed"
            for k in ("layout", "ocr")
        ):
            p.status = "failed"
        p.quality.update(
            uncertain_lines=sum(l.review for l in p.lines),
            unread_lines=sum(not l.text for l in p.lines),
            order_verified=False,
            review_reason="Unverified extraction"
            if p.blank != "blank"
            else "Uniform white raster",
        )
        p.review = p.blank != "blank" or bool(p.errors or p.warnings)
        if p.layout and p.lines:
            p.metadata["refined_regions"] = [
                dict(
                    layout_id=r.id,
                    text_ids=[
                        b.id
                        for b in p.text_blocks
                        if im.inside(r.bbox, im.center(b.bbox))
                    ],
                    figure_ids=[
                        f.id for f in p.figures if im.inside(r.bbox, im.center(f.bbox))
                    ],
                    entry_ids=[
                        e.id
                        for e in p.catalog_entries
                        if im.inside(r.bbox, im.center(e.bbox))
                    ],
                )
                for r in p.layout
                if r.label.lower() in ("image", "figure", "illustration", "table")
            ]
        if through:
            p.metadata["preview_through"] = through
    except Exception as e:
        logging.exception("Failed page %s", f)
        p.status = "failed"
        p.errors.append(f"{type(e).__name__}: {e}")
        p.metadata["trace"] = traceback.format_exc()
    p.seconds += time.monotonic() - start
    if not through or through in ("relationships", "vlm", "visualizations"):
        objects.describe_figures(p)
    p = validate(p)
    save(c.root / f"cache/{pid}_preview.json" if through else dest, p.model_dump())
    return p, False


FIELDS = [
    "printed_page_number",
    "blank",
    "text_blocks",
    "tables",
    "catalog_entries",
    "price_lists",
    "figures",
    "symbols",
    "relationships",
]


def target(p):
    data = p.model_dump(mode="json")
    # Keep the evidence needed by line IDs and links. No generated descriptions.
    result = {k: data[k] for k in FIELDS}
    result["lines"] = [{k: l[k] for k in ["id", "bbox", "text"]} for l in data["lines"]]
    for key in [
        "figures",
        "symbols",
        "relationships",
        "tables",
        "catalog_entries",
        "price_lists",
        "text_blocks",
    ]:
        for r in result[key]:
            for attr in ("review", "crop", "description_source", "method", "score"):
                r.pop(attr, None)
            if key == "figures":
                r.pop("description", None)
                r.pop("description_entry", None)
                r.pop("needs_vlm", None)
            if key == "text_blocks":
                for attr in ("layout_ids", "normalization_notes", "reason"):
                    r.pop(attr, None)
            if key == "catalog_entries":
                for measurement in r["measurements"]:
                    measurement.pop("alternatives", None)
                    measurement.pop("review", None)
    return result


def export(pages, c, skipped, wall, eng):
    out = c.root / "outputs"
    reports = c.root / "reports"
    if len({p.page_id for p in pages}) != len(pages):
        raise ValueError("Duplicate page IDs")
    for p in pages:
        objects.describe_figures(p)
    jsonl(out / "pages.jsonl", [validate(p).model_dump() for p in pages])
    approved = c.root / "config/approved.json"
    if not approved.exists():
        save(approved, {})
    approvals = load(approved)
    trusted = []
    excluded = []
    queue = []
    for p in pages:
        answer = target(p)
        key = digest([p.metadata.get("sha256"), answer])
        reasons = []
        if p.status != "complete" or p.errors:
            reasons.append(p.status)
        if p.metadata.get("duplicate_of"):
            reasons.append("duplicate")
        if (
            p.blank in ("candidate", "unknown")
            or any(not l.text for l in p.lines)
            or any(not e.line.text for e in p.excluded_ocr)
        ):
            reasons.append("unresolved")
        if not p.lines and p.blank != "blank":
            reasons.append("missing OCR")
        if approvals.get(p.page_id) != key:
            reasons.append("target not reviewed and approved")
        if reasons:
            excluded.append(dict(page_id=p.page_id, reasons=reasons))
        else:
            sample = dict(image=p.metadata["path"], page_id=p.page_id)
            if c.training_format == "structured":
                sample.update(instruction=c.instruction, response=answer)
            else:
                sample.update(
                    messages=[
                        dict(role="user", content=c.instruction),
                        dict(role="assistant", content=answer),
                    ]
                )
            trusted.append(sample)
        if reasons or p.review:
            queue.append(
                dict(
                    page_id=p.page_id,
                    filename=p.filename,
                    target_hash=key,
                    warnings=p.warnings,
                    errors=p.errors,
                    review_lines=[l.id for l in p.lines if l.review],
                    excluded_ocr=[
                        dict(id=e.line.id, category=e.category, reason=e.reason)
                        for e in p.excluded_ocr
                    ],
                    approved_target=approvals.get(p.page_id) == key,
                    unresolved_measurements=[
                        dict(
                            entry=e.id,
                            line_id=m.line_id,
                            text=m.text,
                            alternatives=m.alternatives,
                        )
                        for e in p.catalog_entries
                        for m in e.measurements
                        if m.value is None
                    ],
                    critical_lines=list(p.metadata.get("critical_fields", {})),
                    derived_descriptions=[
                        f.id for f in p.figures if f.description_source
                    ],
                    unresolved_figures=[f.id for f in p.figures if f.needs_vlm],
                    exclusions=reasons,
                )
            )
    jsonl(out / "finetuning.jsonl", trusted)
    jsonl(out / "review_queue/index.jsonl", queue)
    jsonl(reports / "excluded.jsonl", excluded)
    summary = dict(
        pages=len(pages),
        complete=sum(p.status == "complete" for p in pages),
        failed=sum(p.status == "failed" for p in pages),
        partial=sum(p.status == "partial" for p in pages),
        resumed=skipped,
        review=sum(p.review for p in pages),
        trusted=len(trusted),
        current_run_seconds=wall,
    )
    save(reports / "processing_report.json", summary)
    save(
        reports / "model_benchmark.json",
        dict(
            initialization_seconds=eng.cost,
            pages=[
                dict(
                    page_id=p.page_id,
                    models=p.models,
                    seconds=p.seconds,
                    peak_rss_mib=p.metadata.get("peak_rss_mib"),
                    inference=p.metadata.get("inference_seconds"),
                    variants=p.metadata.get("variants"),
                )
                for p in pages
            ],
        ),
    )
    atomic(
        reports / "development_report.md",
        "# Run summary\n\n"
        + "\n".join(f"- {k} = {v}" for k, v in summary.items())
        + "\n\n"
        + "\n".join(
            f"- {p.filename} | {p.status} | {len(p.lines)} lines | {len(p.figures)} drawings | {len(p.catalog_entries)} entries | {p.seconds:.2f} s | {p.errors}"
            for p in pages
        ),
    )
    write_handover(c, pages, scope=f"{c.mode} run")


def run_pipeline(
    config,
    *,
    through=None,
    filename=None,
    engine=None,
    first_only=False,
    progress_callback=None,
):
    c = config if isinstance(config, Config) else Config.model_validate(config)
    if through and through not in STAGES:
        raise ValueError(through)
    files = c.discover()
    if first_only:
        files = files[:1]
    if filename:
        if not through:
            raise ValueError("Use a preview stage for single-file debugging")
        files = [f for f in files if f.name == filename]
        if not files:
            raise FileNotFoundError(filename)
    c.initialize()
    logger = logging.getLogger()
    handler = logging.FileHandler(c.root / "logs/processing.log", encoding="utf8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    old = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    owns_engine = engine is None
    eng = engine or Engines(c)
    start = time.monotonic()
    try:
        sig = signature(c)
        pages = []
        seen = {}
        skipped = 0
        for i, f in enumerate(files):
            print(f"[{i + 1}/{len(files)}] {f.name}", flush=True)
            try:
                p, skip = process(
                    f,
                    c,
                    eng,
                    sig,
                    seen,
                    through,
                    progress_callback=progress_callback,
                )
            except Exception as e:
                logging.exception("Page boundary %s", f)
                p = Page(
                    page_id=page_id(f),
                    filename=f.name,
                    errors=[str(e)],
                    metadata={"trace": traceback.format_exc()},
                )
                skip = False
            skipped += int(skip)
            pages.append(p)
            print("cached" if skip else p.status, p.errors, flush=True)
        if not through and not first_only:
            if files != c.discover() or [p.filename for p in pages] != [
                f.name for f in files
            ]:
                raise RuntimeError(
                    "Input selection changed during processing. Rerun to resume."
                )
            export(pages, c, skipped, time.monotonic() - start, eng)
        return pages
    finally:
        if owns_engine and hasattr(eng, "close"):
            eng.close()
        logger.removeHandler(handler)
        handler.close()
        logger.setLevel(old)


def diagnose(config, pid):
    c = config if isinstance(config, Config) else Config.model_validate(config)
    p = Page.model_validate(load(c.root / f"checkpoints/{pid}.json"))
    return dict(
        filename=p.filename,
        errors=p.errors,
        warnings=p.warnings,
        stages=p.metadata.get("stages"),
        trace=p.metadata.get("trace"),
        quality=p.quality,
    )
