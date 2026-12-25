"""Candidate extraction. Image evidence is preserved even for ambiguous matches."""

import re
import unicodedata

import cv2

from .imaging import (
    area,
    center,
    clip,
    crop,
    gray,
    inside,
    intersect,
    iou,
    on_adjacent_page,
    sanitize_box,
    union,
    write,
)
from .schema import Figure, Link, Symbol

FIG = r"(?i)\bfig(?:ure)?\.?\s*(\d+[a-z]?)\b"


def ref(text):
    m = re.fullmatch(
        r"(?i)\s*(?:fig(?:ure)?\.?\s*)?(\d{1,5}[a-z]?)[.)]?\s*", text or ""
    )
    return m[1] if m else None


def ink_mask(rgb):
    g = gray(rgb)
    k = max(9, (g.shape[1] // 45) | 1)
    diff = cv2.morphologyEx(
        g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    return (diff > 43).astype("uint8")


def components(mask):
    stats = cv2.connectedComponentsWithStats(mask, 8)[2]
    for x, y, w, h, n in stats[1:].tolist():
        yield (x, y, x + w, y + h), n


def drawings(rgb, lines, layout):
    """Join nearby ink before measuring extent. Ignore thin rules and page frames."""
    h, w = rgb.shape[:2]
    m = ink_mask(rgb)
    for l in lines:
        if (
            len(l.text or "") > 5
            and l.bbox[3] - l.bbox[1] < h * 0.05
            and (l.score or 0) > 0.55
        ):
            crop(m, l.bbox)[:] = 0
    k = max(3, int(w * 0.008) | 1)
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    parts = []
    for b, n in components(m):
        x, y, r, s = b
        if (
            x < w * 0.017
            or r > w * 0.983
            or y < h * 0.02
            or s > h * 0.98
            or r - x > w * 0.89
            or s - y > h * 0.79
        ):
            continue
        if (
            n < 0.00065 * w * h
            or s - y < 0.045 * h
            or r - x < 0.024 * w
            or s - y > 9 * (r - x)
        ):
            continue
        if any(
            intersect(b, l.bbox) > 0.8 * area(b) and l.label == "table" for l in layout
        ):
            continue
        parts.append(b)
    groups = []
    for b in sorted(parts, key=area, reverse=True):
        for g in groups:
            if any(intersect(clip(a, w, h, w * 0.014), b) > 0 for a in g):
                g.append(b)
                break
        else:
            groups.append([b])
    results = []
    for group in groups:
        b = union(group)
        if area(b) < w * h * 0.005:
            continue
        evidence = [
            l for l in lines if inside(b, center(l.bbox)) and len(l.text or "") > 8
        ]
        if sum(intersect(b, l.bbox) for l in evidence) > 0.17 * area(b):
            continue
        results.append((clip(b, w, h, w * 0.009), "connected ink"))
    for r in layout:
        if r.label.lower() not in ("image", "figure", "illustration", "chart"):
            continue
        b = r.bbox
        if any(intersect(b, a) > 0.3 * min(area(a), area(b)) for a, _ in results):
            continue
        text = [l for l in lines if inside(b, center(l.bbox)) and len(l.text or "") > 5]
        if len(text) >= 3 or sum(area(l.bbox) for l in text) > 0.15 * area(b):
            continue
        results.append((b, "layout only"))
    return sorted(results, key=lambda x: (x[0][1], x[0][0]))


def nearest_label(b, items, w, h):
    x, y, r, s = b
    candidates = []
    for l in items:
        u, v = center(l.bbox)
        gap = min(abs(v - s), abs(v - y) + 0.018 * h)
        if x - 0.018 * w <= u <= r + 0.018 * w and gap < 0.044 * h:
            candidates.append((gap + 0.18 * abs(u - (x + r) / 2), l))
    candidates.sort(key=lambda t: t[0])
    if not candidates or (
        len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.005 * w
    ):
        return None
    return candidates[0][1]


def figures(rgb, p, c):
    out = []
    refs = [l for l in p.lines if ref(l.text) and (l.score or 0) > 0.45]
    used = set()
    for b, method in drawings(rgb, p.lines, p.layout):
        i = f"f{len(out) + 1}"
        path = f"outputs/figures/{p.page_id}_{i}.png"
        write(c.root / path, crop(rgb, b))
        l = nearest_label(b, [l for l in refs if l.id not in used], p.width, p.height)
        if l:
            used.add(l.id)
        out.append(
            Figure(
                id=i,
                bbox=b,
                crop=path,
                method=method,
                reference=ref(l.text) if l else None,
                reference_line=l.id if l else None,
            )
        )
    return out


def symbols(rgb, p, c):
    out = []
    mask = ink_mask(rgb)
    w, h = p.width, p.height
    words = [
        l for l in p.lines if re.fullmatch(r"[^\W\d_]{2,}", (l.text or "").strip())
    ]

    def add(b, method, u=None, score=None):
        if any(iou(b, s.bbox) > 0.3 for s in out):
            return
        i = f"s{len(out) + 1}"
        path = f"outputs/symbols/{p.page_id}_{i}.png"
        write(c.root / path, crop(rgb, b))
        x, y, r, t = b
        near = [
            l
            for l in words
            if abs(center(l.bbox)[1] - (y + t) / 2) < 0.55 * (t - y)
            and 0 <= l.bbox[0] - r < 0.05 * w
        ]
        l = near[0] if len(near) == 1 else None
        out.append(
            Symbol(
                id=i,
                bbox=b,
                crop=path,
                unicode=u,
                word=l.text if l else None,
                word_line=l.id if l else None,
                score=score,
                method=method,
            )
        )

    for l in p.lines:
        t = (l.text or "").strip()
        if (
            len(t) == 1
            and (unicodedata.category(t) in ("Sm", "So") or t in "°µΩ")
            and t not in "+-=<>|~©®™"
        ):
            add(
                l.bbox,
                "OCR",
                t if (l.score or 0) >= c.symbol_threshold else None,
                l.score,
            )
    for b, n in components(mask):
        if on_adjacent_page(p.target_page, b):
            continue
        x, y, r, s = b
        if not (
            0.05 * w < x < 0.92 * w
            and 0.05 * h < y < 0.95 * h
            and 0.009 * h < s - y < 0.04 * h
            and 0.55 < (r - x) / (s - y) < 1.65
            and 0.12 < n / area(b) < 0.7
        ):
            continue
        if any(
            intersect(b, l.bbox) > 0.2 * area(b) for l in p.lines + p.figures + p.tables
        ):
            continue
        if not any(
            0.55 < (s - y) / (l.bbox[3] - l.bbox[1]) < 2
            and abs(center(l.bbox)[1] - (s + y) / 2) < 0.4 * (s - y)
            and 2 < l.bbox[0] - r < 0.03 * w
            for l in words
        ):
            continue
        contours = cv2.findContours(
            crop(mask, b), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        if len(contours) >= 3:
            padded, _, _ = sanitize_box(b, w, h, pad=1)
            if padded is not None:
                add(padded, "unread isolated ink candidate")
    return out


def relationships(p):
    links = []
    by_id = {l.id: l for l in p.lines}

    # A connected assembly may start much higher than its neighbor. Use label
    # baselines to form rows while retaining original IDs and crop paths.
    def anchor(f):
        return by_id[f.reference_line].bbox if f.reference_line else f.bbox

    rows = []
    for f in sorted(p.figures, key=lambda f: anchor(f)[1]):
        b = anchor(f)
        if not rows or abs(b[1] - anchor(rows[-1][0])[1]) > max(
            b[3] - b[1], anchor(rows[-1][0])[3] - anchor(rows[-1][0])[1]
        ):
            rows.append([])
        rows[-1].append(f)
    p.figures = [f for row in rows for f in sorted(row, key=lambda f: anchor(f)[0])]
    suffixes = {}
    for entry in p.catalog_entries:
        match = re.fullmatch(r"(\d+)([a-zA-Z]?)", entry.item_number or "")
        if match and any(fig.reference == match[1] for fig in p.figures):
            suffixes.setdefault(match[2], set()).add(match[1])

    def link(a, b, kind, why):
        links.append(Link(source=a.id, target=b, kind=kind, evidence=why))

    for f in p.figures:
        f.needs_vlm = True
        if f.reference_line:
            link(f, f.reference_line, "printed_reference", "near drawing edge")
        caps = [b for b in p.text_blocks if b.type == "caption"]
        cap = nearest_label(f.bbox, caps, p.width, p.height)
        if cap and cap.text:
            n = re.search(FIG, cap.text)
            if not n or not f.reference or n[1] == f.reference:
                link(f, cap.id, "caption", "adjacent caption")
                f.caption = cap.text
        if not f.reference:
            continue
        labels = [x for x in p.figures if x.reference == f.reference]
        source = by_id.get(f.reference_line)
        if len(labels) != 1 or (
            source
            and any(
                ref(a.get("text")) not in (None, f.reference)
                for a in source.alternatives
            )
        ):
            p.warnings.append(f"{f.id} ambiguous printed figure number")
            continue
        explicit = [e for e in p.catalog_entries if e.figure_reference == f.reference]
        series = [
            e
            for e in p.catalog_entries
            if not e.figure_reference
            and e.bbox[1] > f.bbox[3]
            and not re.search(FIG, e.description or "")
            and any(
                e.item_number == f.reference + suffix and len(nums) >= 2
                for suffix, nums in suffixes.items()
            )
        ]
        if explicit:
            for e in explicit:
                link(f, e.id, "catalog", "explicit figure reference")
        elif len(series) == 1:
            series[0].figure_reference = f.reference
            link(
                f,
                series[0].id,
                "catalog",
                "unique repeated suffix series below printed figure",
            )
        elif series:
            p.warnings.append(f"{f.id} competing catalog series")
    for s in p.symbols:
        if s.word_line:
            link(s, s.word_line, "word", "aligned unique neighboring word")
    for t in p.tables:
        above = [
            b
            for b in p.text_blocks
            if b.type == "heading"
            and 0 <= t.bbox[1] - b.bbox[3] < 0.06 * p.height
            and t.bbox[0] <= center(b.bbox)[0] <= t.bbox[2]
        ]
        if above:
            link(
                t,
                max(above, key=lambda b: b.bbox[3]).id,
                "heading",
                "nearest aligned preceding heading",
            )
    for f in p.text_blocks:
        if f.type != "footnote":
            continue
        mark = re.match(r"(\*+|†+|‡+|\[\d+\]|[¹²³])", f.text or "")
        if mark:
            for b in p.text_blocks:
                if (
                    b.type == "paragraph"
                    and mark[1] in (b.text or "")
                    and b.bbox[3] <= f.bbox[1]
                ):
                    link(b, f.id, "footnote", "matching printed marker " + mark[1])
    return links


UNAVAILABLE = "Figure description unavailable. Manual review required."


def figure_context(p, f):
    """Use only an existing, unambiguous catalog link and the associated caption."""
    ids = [
        r.target for r in p.relationships if r.source == f.id and r.kind == "catalog"
    ]
    caption = " ".join((f.caption or "").split())
    if len(caption) > 160:
        caption = caption[:160].rsplit(" ", 1)[0] + "…"
    if not re.search(r"[A-Za-z]{2,}", re.sub(FIG, "", caption)):
        caption = ""
    if len(ids) != 1:
        return caption, None, ""
    entry = next((e for e in p.catalog_entries if e.id == ids[0]), None)
    if entry is None:
        return caption, None, ""
    name = (entry.product_name or "").strip()
    excerpt = re.split(r"\.\s+|\n", entry.description or name)[0]
    if name and not excerpt.startswith(name):
        excerpt = name + (
            ", " + excerpt.split(", ", 1)[1]
            if excerpt.lower().startswith("with ") and ", " in excerpt
            else ""
        )
    excerpt = re.split(r",\s+(?=\S*\d)", excerpt)[0]
    if re.search(r"\b(?:as above|ditto)\b", excerpt, re.IGNORECASE):
        excerpt = name
    if len(excerpt) > 100:
        excerpt = excerpt[:100].rsplit(",", 1)[0] if "," in excerpt[:100] else name
    excerpt = excerpt.strip(" ,.")
    if not re.search(r"[A-Za-z]{2,}", excerpt):
        return caption, None, ""
    return caption, entry.id, excerpt + "."


def describe_figures(p):
    """Fill gaps after optional crop captioning without changing evidence or links."""
    for f in p.figures:
        if (f.description or "").strip():
            continue
        caption, entry_id, excerpt = figure_context(p, f)
        if excerpt:
            f.description = excerpt
            f.description_entry = entry_id
            f.description_source = "linked_catalog_text"
        elif caption:
            f.description = f"The printed caption reads “{caption.rstrip('.')}”."
            f.description_source = "generated"
        else:
            f.description = UNAVAILABLE
            f.description_source = None
            f.review = True
