"""Manual ground truth only. Null means unannotated, [] means reviewed and empty."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from .imaging import iou
from .schema import Box, Model, Page, jsonl, load, records, save


class Annotation(Model):
    id: str
    bbox: Box
    type: str | None = None
    order: int | None = None
    reference: str | None = None
    word: str | None = None
    spans: list[tuple[int, int, int, int]] | None = None
    numeric: dict[str, str] = {}


class Truth(Model):
    page_id: str
    filename: str
    sha256: str | None
    reviewed: bool = False
    text: str | None = None
    text_blocks: list[Annotation] | None = None
    lines: list[Annotation] | None = None
    figures: list[Annotation] | None = None
    symbols: list[Annotation] | None = None
    catalog_entries: list[Annotation] | None = None
    tables: list[Annotation] | None = None
    relationships: list[tuple[str, str, str]] | None = None
    notes: str = ""


def ratio(a, b):
    return a / b if b else None


def match(truth, pred):
    pairs = sorted(
        (
            (iou(a.bbox, b.bbox), i, j)
            for i, a in enumerate(truth)
            for j, b in enumerate(pred)
        ),
        reverse=True,
    )
    seen = set()
    found = {}
    for score, i, j in pairs:
        if score < 0.5:
            break
        if i not in found and j not in seen:
            found[i] = (pred[j], score)
            seen.add(j)
    return found


def metrics(pairs):
    counts = Counter()

    def add(name, success, n=1):
        counts[name + ".num"] += success
        counts[name + ".den"] += n

    for gt, p in pairs:
        if gt.text is not None:
            ordered_blocks = sorted(
                (b for b in p.text_blocks if b.order is not None),
                key=lambda b: b.order,
            )
            transcript = "\n".join(b.text or "" for b in ordered_blocks)
            for name, a, b in [
                ("CER", gt.text, transcript),
                ("WER", gt.text.split(), transcript.split()),
            ]:
                if len(a) > 0:
                    add(name, Levenshtein.distance(a, b), len(a))
                elif name == "CER":
                    add("empty_text_exact_match", int(len(b) == 0), 1)
                    add("empty_text_hallucinated_chars", len(b), 1)
        mapping = {}
        ids = set()
        for name in [
            "text_blocks",
            "figures",
            "symbols",
            "tables",
            "catalog_entries",
            "lines",
        ]:
            gt_items = getattr(gt, name)
            if gt_items is None:
                continue
            pred = getattr(p, name)
            matched = match(gt_items, pred)
            add(name + "_precision", len(matched), len(pred))
            add(name + "_recall", len(matched), len(gt_items))
            if not gt_items:
                add(name + "_empty_exact", int(len(pred) == 0), 1)
            order = []
            for i, a in enumerate(gt_items):
                if a.id in ids:
                    raise ValueError(f"{gt.page_id}: duplicate annotation ID {a.id}")
                ids.add(a.id)
                b, score = matched.get(i, (None, 0))
                if b:
                    mapping[b.id] = a.id
                    add(name + "_IoU", score)
                if name == "text_blocks":
                    if a.type is not None:
                        add("block_class_accuracy", int(bool(b and a.type == b.type)))
                    if a.order is not None:
                        order.append((a.order, b.order if b else None))
                if name == "figures" and a.reference is not None:
                    add(
                        "figure_reference_accuracy",
                        int(bool(b and b.reference == a.reference)),
                    )
                if name == "symbols" and a.word is not None:
                    add("symbol_word_accuracy", int(bool(b and b.word == a.word)))
                if name == "tables" and a.spans is not None:
                    spans = (
                        [(c.row, c.column, c.rowspan, c.colspan) for c in b.cells]
                        if b
                        else []
                    )
                    add(
                        "table_structure_exact",
                        int(bool(b and sorted(spans) == sorted(a.spans))),
                    )
                for key, value in a.numeric.items():
                    if name == "tables":
                        row, col = map(int, key.split(","))
                        val = (
                            next(
                                (
                                    c.text
                                    for c in b.cells
                                    if (c.row, c.column) == (row, col)
                                ),
                                None,
                            )
                            if b
                            else None
                        )
                    else:
                        val = getattr(b, key, None)
                    add("numeric_exact", int(val == value))
            for (x, y), (r, s) in combinations(order, 2):
                if x != r:
                    add(
                        "pairwise_order_accuracy",
                        int(y is not None and s is not None and (x - r) * (y - s) > 0),
                    )
        if gt.relationships is not None:
            expected = set(gt.relationships)
            if any(a not in ids or b not in ids for a, _, b in expected):
                raise ValueError("Unknown ground truth endpoint")
            actual = {
                (
                    mapping.get(l.source, "?" + l.source),
                    l.kind,
                    mapping.get(l.target, "?" + l.target),
                )
                for l in p.relationships
            }
            add("relationship_precision", len(actual & expected), len(actual))
            add("relationship_recall", len(actual & expected), len(expected))
            add("relationship_set_accuracy", int(actual == expected))
    return {
        k[:-4]: dict(
            value=ratio(counts[k[:-4] + ".num"], n),
            numerator=counts[k[:-4] + ".num"],
            denominator=n,
        )
        for k, n in counts.items()
        if k.endswith(".den")
    }


def choose(pages, dev):
    choices = []
    used = set(dev)

    def tags(p):
        s = {
            p.blank,
            "dense" if len(p.lines) > 40 else "sparse",
            "difficult" if p.quality.get("uncertain_lines", 0) > 10 else "ordinary",
        }
        s.update(b.type for b in p.text_blocks)
        s.update(
            k
            for k in ("figures", "symbols", "catalog_entries", "tables")
            if getattr(p, k)
        )
        if abs(p.metadata.get("angle", 0)) > 0.5:
            s.add("skew")
        return s

    positions = {p.page_id: i for i, p in enumerate(pages)}
    pool = [
        p
        for p in pages
        if p.width
        and p.status != "failed"
        and p.metadata.get("sha256")
        and p.metadata["sha256"] not in used
    ]
    covered = set()
    while pool and len(choices) < 10:
        p = max(
            pool,
            key=lambda p: (
                len(tags(p) - covered),
                min(
                    [abs(positions[p.page_id] - positions[x.page_id]) for x in choices]
                    or [0]
                ),
            ),
        )
        covered.update(tags(p))
        choices.append(p)
        pool = [x for x in pool if x.metadata["sha256"] != p.metadata["sha256"]]
    return choices


def evaluate(c, pages=None):
    folder = c.root / "evaluation"
    errors = []
    validated = []
    source = (
        (c.root / "outputs/pages.jsonl").read_text(encoding="utf8").splitlines()
        if pages is None
        else pages
    )
    for i, item in enumerate(source, 1):
        try:
            validated.append(
                Page.model_validate(
                    json.loads(item) if isinstance(item, str) else item.model_dump()
                )
            )
        except ValueError as exc:
            errors.append(dict(line=i, error=str(exc)[:400]))
    pages = validated
    devpath = folder / "development_hashes.json"
    shipped = Path(__file__).parent.parent / "config/development_hashes.json"
    dev = set(load(devpath) if devpath.exists() else [])
    if shipped.exists():
        dev.update(load(shipped))
    if c.mode == "sample":
        dev.update(p.metadata["sha256"] for p in pages if "sha256" in p.metadata)
    save(devpath, sorted(dev))
    selected = choose(pages, dev) if c.mode == "full" else []
    template = selected if selected else pages[:2]
    jsonl(
        folder / "ground_truth_template.jsonl",
        [
            Truth(
                page_id=p.page_id, filename=p.filename, sha256=p.metadata.get("sha256")
            ).model_dump()
            for p in template
        ],
    )
    manual = folder / "ground_truth.jsonl"
    index = {p.page_id: p for p in pages}
    pairs = []
    ignored = []
    if manual.exists():
        unique = set()
        for row in records(manual):
            gt = Truth.model_validate(row)
            p = index.get(gt.page_id)
            if (
                not gt.reviewed
                or not p
                or not gt.sha256
                or gt.sha256 != p.metadata.get("sha256")
                or gt.sha256 in dev
                or gt.filename != p.filename
            ):
                ignored.append(gt.page_id)
                continue
            if gt.sha256 in unique:
                raise ValueError("Duplicate ground truth")
            unique.add(gt.sha256)
            pairs.append((gt, p))
    n = len(source)
    report = dict(
        selected=[p.page_id for p in selected],
        reviewed=len(pairs),
        ignored=ignored,
        status="ten reviewed pages"
        if len(pairs) == 10
        else "pending ten reviewed pages",
        manual_metrics=metrics(pairs) if pairs else None,
        automated=dict(
            pages=n,
            schema_validity=ratio(len(pages), n),
            invalid_records=errors,
            completion_rate=ratio(sum(p.status == "complete" for p in pages), n),
            manual_review_percent=ratio(100 * sum(p.review for p in pages), n),
            mean_seconds=ratio(sum(p.seconds for p in pages), len(pages)),
            peak_rss_mib=max(
                (p.metadata.get("peak_rss_mib", 0) for p in pages), default=0
            )
            or None,
        ),
    )
    save(folder / "evaluation_report.json", report)
    save(folder / "annotation.schema.json", Truth.model_json_schema())
    return report
