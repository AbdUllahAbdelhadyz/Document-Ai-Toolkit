"""Reconcile native OCR in original pixels, then separate non-document evidence."""

import re
from collections import Counter
from statistics import median

import cv2
import numpy as np
from rapidfuzz.fuzz import ratio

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
    union,
)
from .objects import ref
from .schema import Exclusion, TargetPage


def height(l):
    return l.bbox[3] - l.bbox[1]


def width(l):
    return l.bbox[2] - l.bbox[0]


def compact(l):
    return "".join((l.text or "").casefold().split())


def match(a, b):
    """Match readings of one line, including truncated reads and crop-edge slivers."""
    x, y = a.bbox, b.bbox
    overlap = intersect(x, y) / min(area(x), area(y))
    if overlap < 0.52:
        return
    dy = abs(center(x)[1] - center(y)[1])
    h = max(height(a), height(b))
    short, long = sorted((compact(a), compact(b)), key=len)
    similarity = ratio(short, long)
    if dy < 0.46 * h and min(height(a), height(b)) >= 0.52 * h:
        if iou(x, y) > 0.43 or (overlap > 0.74 and similarity >= 72):
            return "aligned duplicate" if short == long else "overlapping alternative"
        if (
            overlap > 0.7
            and len(short) >= 3
            and (
                short in long
                or ratio(short, long[: len(short)]) >= 85
                or ratio(short, long[-len(short) :]) >= 85
            )
        ):
            return "contained partial reading"
        if (
            overlap > 0.85
            and len(short) == 1
            and len(long) == 2
            and short in long
            and " " in (a.text or "") + (b.text or "")
        ):
            return "component of grouped reading"
    if (
        a.source.startswith("crop")
        and height(a) < 0.50 * height(b)
        and width(b) > 3 * height(b)
        and (a.score or 0) < 0.82
        and overlap > 0.65
    ):
        return "thin regional fragment overlapping complete line"


def reconcile(raw):
    # Group by geometry before choosing a reading. Larger complete spans win over
    # clipped prefixes even if a very short fragment has a higher native score.
    groups = []
    for l in sorted(
        raw,
        key=lambda v: (bool(v.text), (v.score or 0) > 0.5, width(v), height(v)),
        reverse=True,
    ):
        candidates = []
        for group in groups:
            anchor = group[0][0]
            reason = match(l, anchor)
            if reason:
                candidates.append((iou(l.bbox, anchor.bbox), group, reason))
        if candidates:
            _, group, reason = max(candidates, key=lambda t: t[0])
            group.append((l, reason))
        else:
            groups.append([(l, None)])
    result = []
    for group in groups:
        votes = Counter(compact(l) for l, _ in group)
        longest = max(1, max(len(compact(line)) for line, _ in group))

        def rank(pair, longest=longest, votes=votes):
            l, _ = pair
            t = compact(l)
            # Reward legible dimension syntax, never replace characters by guesswork.
            dims = len(re.findall(r"\d+[x×]\d+", t))
            completeness = min(1, len(t) / longest)
            return (
                (l.score or 0)
                + 0.28 * completeness
                + 0.04 * (len(t) == longest and longest > 10)
                + 0.014 * min(3, votes[t])
                + 0.055 * dims
                + 0.045 * bool(re.fullmatch(r"[a-z]+\s+\d+", (l.text or "").lower()))
            )

        best = max(group, key=rank)[0]
        l = best.model_copy(deep=True)
        l.id = f"l{len(result) + 1}"
        l.reason = (
            "selected on alignment, completeness, agreement and score"
            if len(group) > 1
            else "single detection"
        )
        l.evidence_ids = [best.id]
        for other, reason in group:
            if other is best:
                continue
            l.evidence_ids.append(other.id)
            l.alternatives.append(
                dict(
                    id=other.id,
                    text=other.text,
                    source=other.source,
                    score=other.score,
                    bbox=other.bbox,
                    reason=match(other, best)
                    or reason
                    or "alternate reading of same span",
                )
            )
            l.review |= other.text != best.text
        result.append(l)
    return sorted(result, key=lambda l: (center(l.bbox)[1], l.bbox[0]))


def isolate(g, lines, h):
    """Require repeated clipping, a dominant text body and a persistent shadow."""
    H, W = g.shape
    full = (0, 0, W, H)
    # Fit paper support using brightness projections. Enclose all OCR by default.
    threshold, _ = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)
    cutoff = min(threshold, float(np.percentile(g, 80)) * 0.82)
    ys = np.flatnonzero(np.median(g, axis=1) > cutoff)
    xs = np.flatnonzero(np.median(g, axis=0) > cutoff)
    paper = (
        (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
        if len(xs) and len(ys)
        else full
    )
    bounds = union([paper] + [l.bbox for l in lines])
    body = [
        l
        for l in lines
        if width(l) > 6 * h and 0.6 * h < height(l) < 1.8 * h and (l.score or 0) > 0.65
    ]
    uncertain = False
    for left in (True, False):

        def edges(l, left=left):
            return (l.bbox[0], l.bbox[2]) if left else (W - l.bbox[2], W - l.bbox[0])

        clipped = [
            l
            for l in lines
            if edges(l)[0] <= 0.18 * h and width(l) < 4 * h and height(l) < 1.7 * h
        ]
        if not clipped:
            continue
        uncertain = True
        if len(clipped) < 3 or len(body) < 4:
            continue
        a = max(edges(l)[1] for l in clipped)
        b = min(edges(l)[0] for l in body)
        top = min(l.bbox[1] for l in clipped)
        bottom = max(l.bbox[3] for l in clipped)
        if b - a < h or bottom - top < 4 * h or median(width(l) for l in body) < 3 * a:
            continue
        roi = (g if left else g[:, ::-1])[top:bottom, a:b]
        valleys = []
        for strip in np.array_split(roi, max(3, int(len(roi) / (4 * h)))):
            profile = np.median(strip, axis=0)
            j = int(profile.argmin())
            if j < h * 0.22 or len(profile) - j - 1 < h * 0.22:
                continue
            depth = (
                min(np.median(profile[:j]), np.median(profile[j + 1 :])) - profile[j]
            )
            if depth > max(12, 3 * np.median(abs(np.diff(profile)))):
                valleys.append(j + a)
        if len(valleys) < max(3, 0.65 * int(len(roi) / (4 * h))) or np.ptp(valleys) > h:
            continue
        lo, hi = min(valleys), max(valleys) + 1
        if not left:
            lo, hi = W - hi, W - lo
        if any(l.bbox[0] < hi and l.bbox[2] > lo for l in lines):
            continue
        x, y, r, s = bounds
        # Find the far paper edge before darker stacks of leaves or binding.
        # Never tighten this side past any OCR evidence.
        end = max(edges(l)[1] for l in lines)
        outer = np.median((g if left else g[:, ::-1])[top:bottom, end:], axis=0)
        if len(outer) > 2 * h:
            dark = outer < np.median(outer[: int(h)]) * 0.84
            run = np.flatnonzero(
                np.convolve(dark.astype(float), np.ones(int(h)), mode="valid")
                >= 0.9 * int(h)
            )
            if len(run):
                if left:
                    r = min(r, end + int(run[0]) + 1)
                else:
                    x = max(x, W - end - int(run[0]) - 1)
        return TargetPage(
            bbox=(lo, y, r, s) if left else (x, y, hi, s),
            gutter=(lo, y, hi, s),
            side="right" if left else "left",
            reason="clipped edge column separated from dominant lines by a persistent vertical shadow",
        )
    if not uncertain and body:
        # A binding can be visible in the empty margin with no facing text.
        # Require a broad, moderate trough to avoid thin dark printer's rules.
        x, y, r, s = bounds
        profile = np.median(g[y:s], axis=0)
        seams = []
        for a, b in [
            (x, min(l.bbox[0] for l in lines)),
            (max(l.bbox[2] for l in lines), r),
        ]:
            if b - a < 2 * h:
                continue
            strip = profile[a:b]
            base = np.median(strip)
            dark = np.flatnonzero(strip < base * 0.88)
            for run in np.split(dark, np.where(np.diff(dark) > 1)[0] + 1):
                if (
                    0.25 * h <= len(run) <= h
                    and run[0] > 0.35 * h
                    and len(strip) - run[-1] > 0.35 * h
                    and strip[run].min() > base * 0.58
                ):
                    seams.append((int(run[0]) + a, int(run[-1]) + a + 1))
        if len(seams) == 1:
            lo, hi = seams[0]
            left = hi <= min(l.bbox[0] for l in lines)
            return TargetPage(
                bbox=(lo, y, r, s) if left else (x, y, hi, s),
                gutter=(lo, y, hi, s),
                side="right" if left else "left",
                reason="probable binding shadow in empty outer margin, all OCR retained",
            )
    return TargetPage(
        bbox=bounds,
        side="uncertain" if uncertain or not lines else "single",
        reason="insufficient separation evidence, retained entire text extent"
        if uncertain or not lines
        else "paper projection enclosing all detected text",
    )


def watermarks(g, lines, h):
    # Large, pale lettering on a curved stamp can cross multiple drawings.
    # Require a cluster with multiple slants and a low proportion of dark ink.
    paper = np.percentile(g, 75)
    faint = []
    anchors = []
    for l in lines:
        if not l.text or len(l.polygon) < 2:
            continue
        a = crop(g, l.bbox)
        dark = float((a < paper * 0.76).mean())
        dx, dy = np.subtract(l.polygon[1], l.polygon[0])
        tilted = abs(dy) > 0.23 * abs(dx)
        if (
            dark < 0.17
            and height(l) > 1.55 * h
            and sum(c.isalpha() for c in l.text) >= 2
            and tilted
        ):
            anchors.append(l)
        if dark < 0.1 and (height(l) > 1.8 * h or (tilted and (l.score or 0) < 0.45)):
            faint.append(l)
    ids = set()
    for a in anchors:
        near = [
            b
            for b in anchors
            if intersect(clip(a.bbox, g.shape[1], g.shape[0], 6 * h), b.bbox)
        ]
        if len(near) < 2 or not any(
            (b.polygon[1][1] - b.polygon[0][1]) * (a.polygon[1][1] - a.polygon[0][1])
            < 0
            for b in near
        ):
            continue
        zone = clip(union([b.bbox for b in near]), g.shape[1], g.shape[0], h)
        ids.update(b.id for b in near + faint if inside(zone, center(b.bbox)))
    return ids


def refine(rgb, p, c=None):
    lines = reconcile(p.raw_lines)
    g = gray(rgb)
    h = median(
        [height(l) for l in lines if width(l) > 2 * height(l) and (l.score or 0) > 0.7]
        or [height(l) for l in lines]
        or [1]
    )
    page = p.target_page = isolate(g, lines, h)
    if page.side == "uncertain":
        p.warnings.append("Page isolation uncertain, check margins and reading order")

    # Exclude candidate figures located on an isolated adjacent facing page so they
    # do not contaminate target-page figures, annotations, or handover crops.
    if page.gutter and p.figures:
        kept_figures = []
        excluded_figs = []
        for f in p.figures:
            if on_adjacent_page(page, f.bbox):
                excluded_figs.append({"id": f.id, "bbox": f.bbox, "reason": page.reason})
                if c is not None and f.crop:
                    (c.root / f.crop).unlink(missing_ok=True)
            else:
                kept_figures.append(f)
        if excluded_figs:
            p.figures = kept_figures
            p.metadata["excluded_adjacent_figures"] = excluded_figs

    stamps = watermarks(g, lines, h)
    refs = set()
    originals = {l.id: l for l in p.lines}
    for f in p.figures:
        old = originals.get(f.reference_line)
        if old:
            candidates = [
                l
                for l in lines
                if ref(l.text) == f.reference
                and intersect(l.bbox, old.bbox)
                and inside(page.bbox, center(l.bbox))
            ]
            best = max(candidates, key=lambda l: iou(l.bbox, old.bbox), default=None)
            f.reference_line = best.id if best else None
            if best:
                refs.add(best.id)
            else:
                f.reference = None
    p.lines = []
    for l in lines:

        def exclude(category, reason, l=l):
            p.excluded_ocr.append(Exclusion(category=category, line=l, reason=reason))

        t = l.text or ""
        score = l.score or 0
        overlap = max(
            (intersect(l.bbox, f.bbox) / area(l.bbox) for f in p.figures), default=0
        )
        if page.gutter and not intersect(page.bbox, l.bbox):
            exclude("adjacent_page", page.reason)
        elif l.id in refs:
            l.reason = "printed reference aligned with illustration edge"
            p.lines.append(l)
        elif l.id in stamps:
            exclude("watermark", "pale lettering in a cluster with opposing slants")
        elif re.fullmatch(r"[.·…]{2,}", t) and any(
            b.bbox[0] > l.bbox[2]
            and abs(center(b.bbox)[1] - center(l.bbox)[1]) < h
            and re.search(r"\d+[.,]\d\d$", b.text or "")
            for b in lines
        ):
            exclude("suppressed", "isolated price leader dots")
        elif (
            score < 0.6
            and t.strip() in {"-", "|", "_", "—"}
            and max(width(l), height(l)) > 5 * min(width(l), height(l))
            and (crop(g, l.bbox) < np.median(g) * 0.75).mean() > 0.35
        ):
            exclude("suppressed", "weak elongated stroke on a dense border or rule")
        elif (
            overlap > 0.55
            and t in ("-", "|", "_")
            and score < 0.7
            and (crop(g, l.bbox) < np.median(g) * 0.75).mean() > 0.4
        ):
            exclude("suppressed", "weak stroke on dense equipment ink")
        elif (
            overlap > 0.55
            and len(t) <= 3
            and (
                score < 0.65
                or height(l) > 1.45 * h
                and len(l.evidence_ids) == 1
                and score < 0.96
            )
            and not re.fullmatch(r"[^\w\s]|[µΩ°]", t)
        ):
            exclude("suppressed", "weak or oversized isolated glyph on equipment ink")
        elif l.source.startswith("crop") and height(l) < 0.5 * h and score < 0.6:
            exclude("uncertain", "tiny low-confidence regional fragment")
        elif not t:
            exclude("uncertain", "missing transcription")
        else:
            if overlap > 0.55:
                l.reason = "possible figure annotation retained"
                l.review = True
            p.lines.append(l)
    p.quality.update(
        raw_detections=len(p.raw_lines),
        reconciled=len(lines),
        excluded=dict(Counter(e.category for e in p.excluded_ocr)),
    )
