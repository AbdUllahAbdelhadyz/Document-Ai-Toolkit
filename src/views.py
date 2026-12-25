"""Quality overlays. The raster stays at native scale and legends sit below it."""

import textwrap
from collections import Counter
from statistics import median

import numpy as np
from PIL import Image, ImageDraw

from .imaging import intersect, write

PALETTE = [
    "#00675c",
    "#b33717",
    "#1849ac",
    "#832477",
    "#8a4c00",
    "#00577a",
    "#493b89",
    "#79322b",
    "#37550a",
]


def quality_views(rgb, p, c):
    w, h = p.width, p.height
    root = c.root / "outputs/visualizations"
    size = max(15, w // 55)
    by_id = {l.id: l for l in p.lines}

    def draw(name, title, items):
        labels = Counter(key for _, key, _ in items)
        colors = {k: PALETTE[i % len(PALETTE)] for i, k in enumerate(labels)}
        legend = []
        for k, n in labels.items():
            legend.extend(
                (colors[k], s)
                for s in textwrap.wrap(
                    f"{k}  ({n})", width=max(12, int(w / size * 1.45))
                )
            )
        img = Image.new("RGB", (w, h + (size + 9) * (len(legend) + 2)), "#faf9f4")
        img.paste(Image.fromarray(rgb))
        pen = ImageDraw.Draw(img)
        pen.text((10, h + 6), title, fill="#142431", font_size=size + 3)
        for i, (color, line) in enumerate(legend):
            y = h + (size + 9) * (i + 1) + 8
            pen.rectangle((10, y + 2, 24, y + size), fill=color)
            pen.text((32, y), line, fill="#142431", font_size=size)
        used = []
        for obj, key, tag in items:
            color = colors[key]
            box = getattr(obj, "bbox", obj)
            if getattr(obj, "polygon", None):
                pen.polygon([tuple(pt) for pt in obj.polygon], outline=color, width=1)
            else:
                pen.rectangle(box, outline=color, width=max(2, size // 7))
            if not tag:
                continue
            x, y, r, s = box
            tw = int(pen.textlength(tag, font_size=size)) + 9
            th = size + 6
            for u, v in [
                (x - tw - 2, y),
                (r + 2, y),
                (x, y - th - 1),
                (x, s + 1),
                (r - tw, y - th),
                (x, y),
            ]:
                badge = (u, v, u + tw, v + th)
                if (
                    u < 0
                    or v < 0
                    or u + tw > w
                    or v + th > h
                    or any(intersect(badge, b) for b in used)
                ):
                    continue
                pen.rounded_rectangle(badge, radius=3, fill=color)
                pen.text((u + 4, v + 1), tag, fill="white", font_size=size)
                used.append(badge)
                break
        write(root / f"{p.page_id}_{name}.png", np.asarray(img))

    boundary = []
    if p.target_page:
        boundary = [(p.target_page.bbox, "Target page - " + p.target_page.side, None)]
        if p.target_page.gutter:
            boundary.append((p.target_page.gutter, "Gutter shadow", None))
    draw("target", "Page isolation", boundary)
    draw(
        "raw_ocr",
        "Native detections in original coordinates",
        [
            (l, "Regional" if l.source.startswith("crop") else l.source, None)
            for l in p.raw_lines
        ],
    )
    draw(
        "ocr",
        "Refined OCR",
        [
            (l, "Check reading" if l.review else "Accepted reading", None)
            for l in p.lines
        ],
    )
    draw(
        "suppressed",
        "Excluded readings and reasons",
        [
            (e.line, e.category.replace("_", " ") + " - " + e.reason, None)
            for e in p.excluded_ocr
        ],
    )
    draw(
        "blocks",
        "Text blocks",
        [(b, b.type.replace("_", " "), None) for b in p.text_blocks],
    )
    draw(
        "order",
        "Reading order",
        [(b, "Sequence", str(b.order)) for b in p.text_blocks if b.order],
    )
    figures = [(f, "Illustration", f.reference or f.id) for f in p.figures]
    figures.extend(
        (by_id[f.reference_line], "Printed reference", None)
        for f in p.figures
        if f.reference_line in by_id
    )
    draw("figures", "Figures and printed labels", figures)
    catalog = [(e, "Catalog row", e.item_number or e.id) for e in p.catalog_entries]
    for table in p.price_lists:
        for j, key in enumerate(table.columns):
            # Standalone cells alone supply column edges. Shared boxes are
            # evidence for two values, not estimates of character positions.
            cells = [
                cell
                for cell in table.cells
                if cell.column == j
                and cell.bbox
                and not any(
                    set(cell.line_ids) & set(other.line_ids)
                    for other in table.cells
                    if cell != other
                )
            ]
            if cells:
                x = int(median(cell.bbox[0] for cell in cells))
                r = int(median(cell.bbox[2] for cell in cells))
                catalog.append(
                    (
                        (x, table.bbox[1], r, table.bbox[3]),
                        key.replace("_", " ") + " column (estimate)",
                        None,
                    )
                )
    draw("catalog", "Price list rows and aligned columns", catalog)
    objects = figures + [(o, "Table or symbol", o.id) for o in p.tables + p.symbols]
    draw("objects", "Objects and catalog", objects + catalog)
    draw(
        "review",
        "Review queue",
        [
            (o, "Review", None)
            for o in p.lines + p.figures + p.symbols + p.tables + p.layout
            if o.review
        ],
    )
