"""Heuristic reading order and structure. Native line transcriptions stay intact."""

import re
import unicodedata
from statistics import median

import cv2
import numpy as np

from .engines import body
from .imaging import (
    area,
    box_corners,
    center,
    crop,
    gray,
    inside,
    intersect,
    iou,
    on_adjacent_page,
    prepare,
    project,
    sanitize_box,
    sanitize_polygon_box,
    union,
    warp_crop,
)
from .measurements import MEASURE, measurements
from .objects import FIG, ref
from .schema import Block, Cell, Entry, PriceList, Table


def height(l):
    return l.bbox[3] - l.bbox[1]


def row_groups(lines):
    rows = []
    for l in sorted(lines, key=lambda a: center(a.bbox)[1]):
        if rows and abs(
            center(l.bbox)[1] - median(center(t.bbox)[1] for t in rows[-1])
        ) < 0.52 * min(height(l), median(map(height, rows[-1]))):
            rows[-1].append(l)
        else:
            rows.append([l])
    return [sorted(g, key=lambda a: a.bbox[0]) for g in rows]


def join(g):
    return " ".join(l.text or "" for l in g).strip()


def ordered(lines, w):
    # A persistent interior gutter with substantial ink on both sides.
    for x in [w * f for f in (0.5, 0.45, 0.55, 0.4, 0.6)]:
        left = [l for l in lines if l.bbox[2] < x]
        right = [l for l in lines if l.bbox[0] > x]
        cross = [l for l in lines if l not in left + right]
        if (
            min(len(left), len(right)) >= 5
            and len(cross) < 0.1 * len(lines)
            and all(l.bbox[1] < min(a.bbox[1] for a in left + right) for l in cross)
        ):
            return [
                *row_groups(cross),
                *row_groups(left),
                *row_groups(right),
            ], "two-column gutter"
    return row_groups(lines), "top to bottom, left to right within rows"


def normalize(line):
    original = line.text or ""
    t = unicodedata.normalize("NFC", original).replace("ſ", "s")
    notes = ["NFC or long s"] if t != original else []
    # A historical f/s ambiguity is eligible only with an attested aligned reading.
    tokens = t.split()
    for alt in line.alternatives:
        words = (alt.get("text") or "").split()
        if len(words) != len(tokens) or (alt.get("score") or 0) < 0.9:
            continue
        for j, (a, b) in enumerate(zip(tokens, words, strict=True)):
            if (
                a != b
                and len(a) >= 4
                and len(a) == len(b)
                and all(
                    x == y or (x, y) == ("f", "s") for x, y in zip(a, b, strict=True)
                )
            ):
                notes.append(f"{a} → {b} ({alt.get('id', alt['source'])}, review)")
                tokens[j] = b
    if tokens != t.split():
        words = iter(tokens)
        t = re.sub(r"\S+", lambda m: next(words), t)
    return t, notes


def blocks(p):
    if not p.lines:
        return []
    h = median(map(height, p.lines))
    rows, method = ordered(p.lines, p.width)
    p.metadata["order_method"] = method
    roles = {}
    for e in p.catalog_entries:
        for i in e.line_ids:
            roles[i] = ("catalog_description", e.id)
        if e.item_number:
            roles[e.line_ids[0]] = ("catalog_identifier", e.id)
        last = e.line_ids[-1]
        if last != e.line_ids[0]:
            roles[last] = ("price", e.id)
    refs = {f.reference_line for f in p.figures}
    result = []
    prev = None
    body = [l for l in p.lines if l.bbox[2] - l.bbox[0] > 6 * h]
    last_y = max((center(l.bbox)[1] for l in body), default=p.height - h)
    # A short footnote or final paragraph line should not shift the outer margin.
    right = max((l.bbox[2] for l in body), default=p.width)
    for row in rows:
        for l in row:
            x, y, r, _ = l.bbox
            t = (l.text or "").strip()
            labels = sorted(
                [a for a in p.layout if inside(a.bbox, center(l.bbox))],
                key=lambda a: area(a.bbox),
            )
            names = {a.label.lower() for a in labels}
            region = next((a.id for a in labels if a.label.lower() == "text"), None)
            bottom = center(l.bbox)[1] > last_y + 0.3 * h
            kind, why = "paragraph", "body line geometry"
            if l.id in refs:
                kind, why = "figure_reference", "matched drawing reference"
            elif l.id in roles:
                kind, entry = roles[l.id]
                if kind == "price" and not PRICE.fullmatch(t.strip(".·… ")):
                    kind = "catalog_description"
                why = "catalog row " + entry
            elif l.reason == "possible figure annotation retained":
                kind, why = "annotation", l.reason
            elif re.fullmatch(r"(?i)no\.?", t) and any(
                abs(e.bbox[0] - x) < h and 0 < e.bbox[1] - y < 2 * h
                for e in p.catalog_entries
            ):
                kind, why = "heading", "item column header"
            elif names & {"figure_title", "figure_caption", "caption"} or re.match(
                FIG, t
            ):
                kind, why = "caption", "caption layout or explicit figure prefix"
            elif bottom and (
                re.fullmatch(r"[A-Za-z]{1,3}\s*\d{1,2}", t)
                or re.fullmatch(r"[A-Za-z]{1,2}", t)
                and any(
                    b.bbox[0] >= x
                    and abs(b.bbox[0] - r) < h
                    and re.fullmatch(r"\d{1,2}", b.text or "")
                    for b in row
                )
            ):
                kind, why = "signature", "footer letter and gathering numeral"
            elif (
                bottom
                and t.isdigit()
                and prev
                and result[-1].type == "signature"
                and prev in row
                and abs(x - prev.bbox[2]) < h
            ):
                kind, why = "signature", "adjacent signature numeral"
            elif re.fullmatch(r"\d{1,5}|[ivxlcdmIVXLCDM]{2,7}", t) and (
                "page_number" in names
                or y < 0.15 * p.height
                or bottom
                and len(row) == 1
            ):
                kind, why = "page_number", "isolated margin numeral"
            elif (
                t
                and not ref(t)
                and (
                    "footnote" in names
                    or (
                        y > p.height * 0.62
                        and re.match(r"^(?:[*†‡¹²³]|\[\d+\])\s*\w+", t)
                    )
                )
            ):
                kind, why = "footnote", "note region or explicit note marker"
            elif re.search(r"(?i)[a-z].*(?:\.{3,}|,\s*\d+,\s*)\s*\d+$", t):
                kind, why = "index_entry", "leader or page-number series"
            elif bottom and t.isalpha() and len(t) > 1 and abs(right - r) < 2 * h:
                kind, why = "catchword", "isolated word at foot aligned to body end"
            elif names & {"header", "running_header"} or (
                y < 0.15 * p.height
                and len(t) < 45
                and t.isupper()
                and len(t) > 2
                and not names & {"title", "doc_title", "section_title"}
            ):
                kind, why = (
                    "running_header",
                    "header layout or short uppercase line above body",
                )
            elif not t or ref(t) or len(t) < 3 or height(l) > 2.6 * h:
                kind, why = "other_text", "isolated short or atypical reading"
            elif names & {"title", "doc_title", "paragraph_title", "section_title"} or (
                height(l) > 1.28 * h and len(t) < 70 and t[0].isalpha() and not region
            ):
                kind, why = "heading", "title region or prominent standalone text"
            merge = False
            if prev and result[-1].type == kind:
                px, _, pr, ps = prev.bbox
                if kind == "signature":
                    merge = prev in row and abs(x - pr) < h
                elif kind == "catalog_description":
                    merge = result[-1].reason == why
                elif kind in ("paragraph", "footnote"):
                    merge = (
                        prev not in row
                        and -0.55 * h < y - ps < 0.8 * h
                        and -1.8 * h < x - px < 0.52 * h
                        and (not region or region in result[-1].layout_ids)
                        and pr - px > 4 * h
                    )
            normalized, notes = normalize(l)
            if merge:
                block = result[-1]
                sep = " " if prev in row else "\n"
                block.text += sep + t
                block.normalized += sep + normalized
                block.line_ids.append(l.id)
                block.bbox = union([block.bbox, l.bbox])
                block.review |= l.review
            else:
                n = len(result) + 1
                block = Block(
                    id=f"b{n}",
                    type=kind,
                    bbox=l.bbox,
                    text=l.text,
                    normalized=normalized or None,
                    line_ids=[l.id],
                    order=n,
                    reason=why,
                    review=l.review or kind != "paragraph",
                )
                result.append(block)
            block.normalization_notes.extend(notes)
            block.layout_ids.extend(
                a.id for a in labels if a.id not in block.layout_ids
            )
            prev = l
    numbers = {b.text for b in result if b.type == "page_number"}
    p.printed_page_number = next(iter(numbers)) if len(numbers) == 1 else None
    if len(numbers) > 1:
        p.warnings.append("Conflicting page numbers")
    return result


ITEM = re.compile(
    r"^\s*(?:No\.?\s*)?(\d{1,6}[a-zA-Z]?)(?:[.)](?!\d)|\s+[-—]|$|\s+(?=[A-Z]))\s*",
    re.IGNORECASE,
)
PRICE = re.compile(
    r"(?<![\d/])([$£€])?\s*(\d+(?:,\d{3})*(?:[.,]\s?\d{2})|\d+\s*[sd]\.|(?:\d+\s+)?\d+/\d+)\s*$",
    re.IGNORECASE,
)


def price_support(group, lines, h, token, columns):
    """Check the terminal row independently of the order of detected prices."""
    row = group[-1]
    last = row[-1]
    y = center(last.bbox)[1]
    separate = bool(PRICE.fullmatch(last.text.strip(".·… ")))
    leaders = bool(re.search(r"[.·…]{2,}\s*[$£€]?\s*\d", join(row)))
    candidates = [
        l
        for l in lines
        if l is not last
        and l.bbox[0] < last.bbox[0]
        and abs(center(l.bbox)[1] - y) < h
        and not PRICE.fullmatch(l.text.strip(".·… "))
    ]
    distances = {l.id: abs(center(l.bbox)[1] - y) for l in candidates}
    problems = []
    if separate:
        nearby = [l for l in columns if abs(center(l.bbox)[1] - y) <= 10 * h]
        edges = [l.bbox[2] for l in nearby]
        if len(edges) >= 3 and abs(last.bbox[2] - median(edges)) > h and not leaders:
            problems.append("price outside local column")
        near = min((distances[l.id] for l in row[:-1] if l.id in distances), default=h)
        if near > 0.55 * h or any(
            distances[l.id] <= near + 0.12 * h for l in candidates if l not in row
        ):
            problems.append("no unique aligned description")
    elif not (leaders or token[1] or len(group) == 1):
        problems.append("unmarked embedded amount on continuation")
    if any(PRICE.search(l.text) for l in row[:-1]) or PRICE.search(
        join(row)[: PRICE.search(join(row)).start()].rstrip()
    ):
        problems.append("competing prices")
    readings = [
        m for a in last.alternatives if (m := PRICE.search(a.get("text") or ""))
    ]
    if any(m[2] != token[2] for m in readings):
        problems.append("conflicting price digits")
    markers = {m[1] for m in [token, *readings] if m[1]}
    if len(markers) > 1:
        problems.append("conflicting currency markers")
    return dict(
        line_id=last.id,
        price_text=token[0].strip(),
        separate=separate,
        leaders=leaders,
        column_edge=median(edges) if separate else None,
        vertical_distances=distances,
        problems=problems,
        markers=sorted(markers),
    )


def catalog(p):
    entries = []
    if not p.lines:
        return entries
    h = median(map(height, p.lines))
    refs = {f.reference_line for f in p.figures}
    lines = [l for l in p.lines if l.text and l.id not in refs and height(l) <= 2.1 * h]
    columns = [l for l in lines if PRICE.fullmatch(l.text.strip(".·… "))]
    audit = p.metadata["catalog_checks"] = {}
    pending = []
    for row in row_groups(lines):
        t = join(row)
        n = ITEM.match(t)
        price = PRICE.search(t)
        if pending and row[0].bbox[1] - pending[-1][0].bbox[3] > 1.6 * h:
            pending = []
        # An indented continuation can start with a measurement.
        if (
            n
            and not MEASURE.match(t)
            and (not pending or row[0].bbox[0] <= pending[0][0].bbox[0] + h)
        ):
            pending = [row]
        elif pending:
            pending.append(row)
        elif price and (
            price[1] or len(row) > 1 and PRICE.fullmatch(row[-1].text.strip())
        ):
            pending = [row]
        if not pending or not price:
            continue
        if (
            "/" in price[2]
            and not price[1]
            and not PRICE.fullmatch(row[-1].text.strip())
        ):
            continue
        group = pending
        pending = []
        g = [line for row in group for line in row]
        t = "\n".join(map(join, group))
        n = ITEM.match(t)
        price = PRICE.search(t)
        desc = t[n.end() if n else 0 : price.start()].strip()
        desc = re.sub(r"[\s.·…]{3,}$", "", desc).strip()
        if not re.search("[a-zA-Z]", desc):
            continue
        num = n[1] if n else None
        check = price_support(group, lines, h, price, columns)
        entry_id = f"e{len(entries) + 1}"
        audit[entry_id] = check
        if num:
            check.update(item_line=g[0].id, item_span=n.span(1))
            if any(
                (other := ITEM.match(a.get("text") or "")) and other[1] != num
                for a in g[0].alternatives
            ) or any(
                ITEM.match(l.text) and not MEASURE.match(l.text)
                for l in group[0][1:]
                if not PRICE.search(l.text)
            ):
                check["problems"].append("competing identifiers")
                num = None
        if check["problems"]:
            p.warnings.append(entry_id + " " + ", ".join(check["problems"]))
        supported = not check["problems"]
        currency = price[1] if supported else None
        references = set(re.findall(FIG, desc))
        if len(references) > 1:
            p.warnings.append(entry_id + " multiple printed figure references")
        parts = re.split(r",\s*|\n|\.\s+", desc)
        name = parts[0].strip()
        # Keep short identifying modifiers before the explanation.
        for part in parts[1:]:
            if not (
                1 <= len(part.split()) <= 3 and part.replace(" ", "").isalpha()
            ) or re.match(r"(?i)(?:for|with|as|from|by|and|of|the|to)\b", part):
                break
            name += ", " + part
        sources = [g[0].id]
        if n and not g[0].text[n.end() :].strip() and len(g) > 1:
            sources = [g[1].id]
        if (
            entries
            and num
            and entries[-1].product_name
            and entries[-1].item_number
            and abs(entries[-1].bbox[0] - g[0].bbox[0]) < h
            and g[0].bbox[1] - entries[-1].bbox[3] < 2 * h
        ):
            prev = entries[-1]
            base = prev.product_name.split(",")[0].split(" with ")[0]
            if re.match(r"(?i)^with\b", name):
                name = base + " " + name
                sources = prev.product_source[:1] + sources
            elif name.split(",")[0] in prev.product_name.split(", ")[1:]:
                name = base + ", " + name
                sources = prev.product_source[:1] + sources
        measures = measurements(g, p.metadata.get("critical_fields"))
        entries.append(
            Entry(
                id=entry_id,
                bbox=union([l.bbox for l in g]),
                text=t,
                item_number=num,
                product_name=name if name and len(name) < 80 else None,
                product_source=sources,
                description=desc,
                price=price[2] if supported else None,
                price_text=price[0].strip() if supported else None,
                currency=currency,
                currency_source="printed" if currency else None,
                currency_evidence=[g[-1].id] if currency else [],
                measurements=measures,
                units=measures[0].unit if measures else None,
                figure_reference=next(iter(references))
                if len(references) == 1
                else None,
                line_ids=[l.id for l in g],
            )
        )
    return entries


def price_lists(p):
    """Keep source boxes for merged OCR spans. Adjacent cells can share a line."""
    by_id = {l.id: l for l in p.lines}
    runs = []
    for e in p.catalog_entries:
        if e.currency_source == "inferred_column":
            e.currency = e.currency_source = None
            e.currency_evidence = []
        last = by_id[e.line_ids[-1]]
        h = height(last)
        if (
            not runs
            or abs(by_id[runs[-1][-1].line_ids[-1]].bbox[2] - last.bbox[2]) > h
            or abs(runs[-1][-1].bbox[0] - e.bbox[0]) > 2 * h
            or e.bbox[1] - runs[-1][-1].bbox[3] > 3 * h
        ):
            runs.append([])
        runs[-1].append(e)
    out = []
    for run in runs:
        if len(run) < 2:
            continue
        table = PriceList(
            id=f"pl{len(out) + 1}",
            bbox=union([e.bbox for e in run]),
            columns=["item_number", "description", "price"],
            entry_ids=[e.id for e in run],
            cells=[],
        )
        printed = {e.currency for e in run if e.currency}
        checks = p.metadata.get("catalog_checks", {})
        for e in run:
            printed.update(checks.get(e.id, {}).get("markers", []))
        right = median(by_id[e.line_ids[-1]].bbox[2] for e in run)
        aligned = [
            e
            for e in run
            if e.price
            and PRICE.fullmatch(by_id[e.line_ids[-1]].text.strip(".·… "))
            and abs(by_id[e.line_ids[-1]].bbox[2] - right)
            <= 0.5 * height(by_id[e.line_ids[-1]])
        ]
        evidence = [i for e in aligned for i in e.currency_evidence]
        for i, e in enumerate(run):
            if (
                not e.currency
                and len(printed) == 1
                and e in aligned
                and not checks.get(e.id, {}).get("markers")
                and any(a.currency_source == "printed" for a in aligned)
            ):
                e.currency = next(iter(printed))
                e.currency_source = "inferred_column"
                e.currency_evidence = evidence
            lines = [by_id[k] for k in e.line_ids]
            first, last = lines[0], lines[-1]
            body = lines.copy()
            if len(body) > 1 and e.item_number and ITEM.fullmatch(first.text):
                body.pop(0)
            if len(body) > 1 and PRICE.fullmatch(last.text.strip(".·… ")):
                body.pop()
            for j, (value, source) in enumerate(
                [
                    (e.item_number, [first] if e.item_number else []),
                    (e.description, body),
                    (e.price_text, [last]),
                ]
            ):
                table.cells.append(
                    Cell(
                        row=i,
                        column=j,
                        text=value,
                        line_ids=[l.id for l in source],
                        bbox=union([l.bbox for l in source]) if source else None,
                    )
                )
        out.append(table)
    return out


def table_candidates(rgb, p, entries):
    boxes = []

    def add(b, method):
        if on_adjacent_page(p.target_page, b):
            return
        if not any(
            iou(b, r) > 0.35 or intersect(b, r) > 0.8 * min(area(b), area(r))
            for r, _ in boxes
        ):
            boxes.append((b, method))

    for l in p.layout:
        if l.label.lower() == "table":
            add(l.bbox, "layout")
    w, h = p.width, p.height
    angle = float(p.metadata.get("angle", 0.0) or 0.0)
    use_deskew = abs(angle) >= 1.0
    if use_deskew:
        g, m_rot = prepare(rgb, "gray", angle)
        inv_rot = cv2.invertAffineTransform(m_rot)
    else:
        g = gray(rgb)
        inv_rot = None
    gh, gw = g.shape[:2]
    bw = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 14
    )
    hor = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1, max(18, gw // 18)), np.uint8))
    ver = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((max(18, gh // 30), 1), np.uint8))
    for cnt in cv2.findContours(hor | ver, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, a, b = cv2.boundingRect(cnt)
        if (
            a > 0.2 * gw
            and b > 0.05 * gh
            and cv2.connectedComponents((hor & ver)[y : y + b, x : x + a])[0] > 7
        ):
            inner = hor[y + int(0.06 * b) : y + int(0.94 * b), x : x + a]
            if (np.count_nonzero(inner, axis=1) > 0.52 * a).any():
                cand_box = (x, y, x + a, y + b)
                if inv_rot is not None:
                    try:
                        _, cand_box = project(box_corners(cand_box), inv_rot, w, h)
                    except ValueError:
                        continue
                add(cand_box, "ruled grid")
    excluded = {i for e in entries for i in e.line_ids}
    rows = row_groups(
        [l for l in p.lines if l.id not in excluded and height(l) < 0.045 * h]
    )
    run = []
    for row in rows + [[]]:
        if run and (
            len(row) < 2
            or row[0].bbox[1] - run[-1][0].bbox[3] > height(run[-1][0]) * 2
            or sum(
                any(abs(l.bbox[0] - t.bbox[0]) < 0.035 * w for t in run[-1])
                for l in row
            )
            < 2
        ):
            if len(run) >= 3 and any(
                re.search(r"\d", join(g)) or len(g) >= 3 for g in run
            ):
                padded, _, _ = sanitize_box(
                    union([l.bbox for g in run for l in g]), w, h, pad=4
                )
                if padded is not None:
                    add(padded, "aligned columns")
            run = []
        if len(row) >= 2:
            run.append(row)
    return boxes


def spatial_cells(lines, h):
    cols = []
    cells = []
    for row in row_groups(lines):
        for l in row:
            x = l.bbox[0]
            if all(abs(x - u) > h for u in cols):
                cols.append(x)
    cols.sort()
    for i, row in enumerate(row_groups(lines)):
        for l in row:
            j = min(range(len(cols)), key=lambda k: abs(cols[k] - l.bbox[0]))
            cells.append(
                Cell(row=i, column=j, text=l.text, bbox=l.bbox, line_ids=[l.id])
            )
    return cells


def structure(data, b, lines, warnings=None, table_id=None):
    tokens = data["structure"]
    tags = re.findall(r"<tr\b[^>]*>|<t[dh]\b[^>]*>", "".join(tokens), re.IGNORECASE)
    polygons = data["bbox"]
    occupied = set()
    row = -1
    cells = []
    prefix = f"{table_id}: " if table_id else ""
    for tag in tags:
        if tag.lower().startswith("<tr"):
            row += 1
            col = 0
            continue
        if row < 0 or len(cells) >= len(polygons):
            raise ValueError("Cell count or row mismatch")
        while (row, col) in occupied:
            col += 1

        def span(key, tag=tag):
            match = re.search(key + r"""\s*=\s*["']?(\d+)""", tag)
            return int(match[1]) if match else 1

        rs, cs = span("rowspan"), span("colspan")
        if not 0 < max(rs, cs) <= 500:
            raise ValueError("Invalid span")
        occupied.update(
            (r, c) for r in range(row, row + rs) for c in range(col, col + cs)
        )
        idx = len(cells)
        box, notes, err = sanitize_polygon_box(
            polygons[idx], b[2], b[3], min_x=b[0], min_y=b[1], offset=b[:2]
        )
        if err is not None:
            if warnings is not None:
                warnings.append(
                    f"{prefix}cell ({row},{col}) index {idx} bbox set to null ({err})"
                )
        else:
            flagged = [
                n
                for n in notes
                if n in ("inverted coordinates normalized", "negative coordinates clamped")
            ]
            if flagged and warnings is not None:
                warnings.append(
                    f"{prefix}cell ({row},{col}) index {idx} {', '.join(flagged)}"
                )
        cells.append(Cell(row=row, column=col, rowspan=rs, colspan=cs, bbox=box))
        col += cs
    if not cells or len(cells) != len(polygons):
        raise ValueError("Missing cell geometry")
    located = [c for c in cells if c.bbox is not None]
    if located:
        for l in lines:
            cell = max(located, key=lambda a: intersect(a.bbox, l.bbox))
            if intersect(cell.bbox, l.bbox) > 0.32 * area(l.bbox):
                cell.line_ids.append(l.id)
                cell.text = "\n".join(filter(None, [cell.text, l.text])) or None
    return cells


def tables(rgb, p, c, eng):
    entries = p.catalog_entries
    out = []
    for i, (b, method) in enumerate(table_candidates(rgb, p, entries)):
        if c.save_intermediate:
            from .imaging import write

            write(c.root / f"outputs/tables/{p.page_id}_t{i + 1}.png", crop(rgb, b))
        lines = sorted(
            [l for l in p.lines if inside(b, center(l.bbox))], key=lambda l: l.bbox[1]
        )
        table = Table(
            id=f"t{i + 1}",
            bbox=b,
            method=method + " + spatial",
            cells=spatial_cells(lines, p.width * 0.027),
        )
        out.append(table)
    p.catalog_entries = entries
    return out


def _unwarp_table_polygons(polygons, inv_m):
    """Map cell boxes/polygons from deskewed table-crop pixels back to unrotated table-crop pixels."""
    mapped = []
    for poly in polygons:
        if isinstance(poly, (str, bytes, dict)) or poly is None:
            mapped.append(poly)
            continue
        try:
            seq = poly.tolist() if isinstance(poly, np.ndarray) else list(poly)
        except TypeError:
            mapped.append(poly)
            continue
        if not seq:
            mapped.append(poly)
            continue
        if isinstance(seq[0], (list, tuple)) and all(
            isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in seq
        ):
            pts = np.asarray(seq, dtype=float)
            if not np.isfinite(pts).all():
                mapped.append(poly)
                continue
            back = pts @ inv_m[:, :2].T + inv_m[:, 2]
            mapped.append(back.tolist())
        elif len(seq) == 4 and all(isinstance(v, (int, float, np.number)) for v in seq):
            vals = [float(v) for v in seq]
            if not all(np.isfinite(vals)) or vals[2] == vals[0] or vals[3] == vals[1]:
                mapped.append(poly)
                continue
            corners = box_corners(vals)
            back = corners @ inv_m[:, :2].T + inv_m[:, 2]
            mapped.append(back.reshape(-1).tolist())
        elif len(seq) >= 6 and len(seq) % 2 == 0 and all(
            isinstance(v, (int, float, np.number)) for v in seq
        ):
            pts = np.asarray(seq, dtype=float).reshape(-1, 2)
            if not np.isfinite(pts).all():
                mapped.append(poly)
                continue
            back = pts @ inv_m[:, :2].T + inv_m[:, 2]
            mapped.append(back.reshape(-1).tolist())
        else:
            mapped.append(poly)
    return mapped


def recognize_table(rgb, t, p, eng):
    table_crop = crop(rgb, t.bbox)
    angle = float(p.metadata.get("angle", 0.0) or 0.0)
    inv_crop = None
    if abs(angle) >= 1.0:
        table_crop, _, inv_crop = warp_crop(table_crop, angle)
    data = body(eng.predict("table", table_crop, p, t.id), "structure")
    if inv_crop is not None and isinstance(data.get("bbox"), list):
        data = {**data, "bbox": _unwarp_table_polygons(data["bbox"], inv_crop)}
    t.structure = data["structure"]
    t.score = data.get("structure_score")
    lines = sorted(
        [l for l in p.lines if inside(t.bbox, center(l.bbox))], key=lambda l: l.bbox[1]
    )
    before = len(p.warnings)
    t.cells = structure(data, t.bbox, lines, warnings=p.warnings, table_id=t.id)
    t.method = t.method.replace("spatial", eng.c.table_model)
    if len(p.warnings) > before or any(c.bbox is None for c in t.cells):
        t.review = True
