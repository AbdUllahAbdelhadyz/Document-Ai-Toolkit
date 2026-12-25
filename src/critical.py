"""Bounded recognition of suspect spans after isolation and before any derived text."""

import itertools
import re

import cv2
import numpy as np

from . import imaging as im
from .measurements import UNITS, alternatives, conflict, parse, spans
from .schema import digest

# Whitespace only. Require independent support at the proposed boundary.
BOUNDARY = re.compile(
    rf"\b(?:(?P<word>of|by|to|at|from)(?P<number>\d+(?:[.,]\d+)?)(?=\s*(?:{UNITS})\b)"
    r"|(?P<label>No\.?)(?P<model>\d+)(?!\w)"
    r"|(?P<term>[a-z]{3,}(?:-[a-z]{3,})*?)(?P<suffix>and|with|the|for))\b",
    re.IGNORECASE,
)
VARIANTS = (("gray", 2), ("normalized", 4), ("clahe", 2), ("otsu", 4))


def band(line, start, end, width, height):
    """Estimate a search window only. Never export it as a measured word box."""
    x, y, r, s = line.bbox
    step = (r - x) / len(line.text)
    left, right = x + start * step, x + end * step
    if len(line.polygon) == 4:
        a, b, c, d = line.polygon
        mid = (start + end) / (2 * len(line.text))
        cy = ((a[1] + d[1]) * (1 - mid) + (b[1] + c[1]) * mid) / 2
        h = (d[1] + c[1] - a[1] - b[1]) / 2
        if h > 0:
            y, s = cy - h / 2, cy + h / 2
    pad = max(4 * step, (r - x) * 0.065, 0.75 * (s - y))
    return im.clip(
        (max(x - 2, left - pad), y - 1, min(r + 2, right + pad), s + 1), width, height
    )


def ink_runs(g, box):
    patch = im.crop(g, box)
    ink = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    cols = np.flatnonzero(ink.any(axis=0))
    runs = []
    for group in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
        if not len(group):
            continue
        i, j = int(group[0]), int(group[-1]) + 1
        rows = np.flatnonzero(ink[:, i:j].any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        runs.append((i, top, j, bottom))
    return ink, runs


def stacks(g, box, angle: float = 0.0, page_w: int | None = None, page_h: int | None = None):
    """Find a narrow, two-storey glyph extending below adjacent baseline digits."""
    x, y, _, _ = box
    patch = im.crop(g, box)
    inv_rot = None
    if abs(angle) >= 1.0 and patch.size > 0:
        paper = int(np.percentile(patch, 85))
        patch, _, inv_rot = im.warp_crop(patch, angle, border_value=paper)
    ink = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    cols = np.flatnonzero(ink.any(axis=0))
    runs = []
    for group in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
        if not len(group):
            continue
        i, j = int(group[0]), int(group[-1]) + 1
        rows = np.flatnonzero(ink[:, i:j].any(axis=1))
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        runs.append((i, top, j, bottom))

    found = []
    for left, current in itertools.pairwise(runs):
        _u, v, r, s = left
        i, t, j, b = current
        h, w = b - t, j - i
        cap = s - v
        if not (
            cap >= 6
            and 1.2 * cap <= h <= 1.85 * cap
            and 3 <= w <= 0.65 * h
            and i - r < 0.45 * cap
            and abs(t - v) <= 0.3 * cap
            and b - s >= 0.18 * cap
        ):
            continue
        glyph = ink[t:b, i:j]
        # A horizontal divider and substantial ink in BOTH halves are necessary.
        third = h // 3
        if (
            glyph[third:-third].astype(bool).sum(axis=1).max() >= 0.72 * w
            and min(np.count_nonzero(glyph[:third]), np.count_nonzero(glyph[-third:]))
            >= third
        ):
            if inv_rot is not None and page_w and page_h:
                corners = im.box_corners((i, t, j, b))
                back = corners @ inv_rot[:, :2].T + inv_rot[:, 2] + np.array([x, y])
                sb, _, err = im.sanitize_box(
                    [*back.min(axis=0), *back.max(axis=0)], page_w, page_h
                )
                if err is None and sb is not None:
                    found.append(sb)
            else:
                found.append((x + i, y + t, x + j, y + b))
    return found


def digit_examples(probes, region):
    """Compare a weak digit to independently read, isolated numerals on this page."""
    glyph = im.crop(probes.g, region)
    examples = []
    for line in probes.page.lines:
        if (
            line.review
            or (line.score or 0) < 0.95
            or not re.fullmatch(r"[0-9]{2,8}", line.text or "")
            or not any(a.get("text") == line.text for a in line.alternatives)
        ):
            continue
        _, runs = ink_runs(probes.g, line.bbox)
        if len(runs) != len(line.text):
            continue
        x, y = line.bbox[:2]
        for digit, (i, t, j, b) in zip(line.text, runs, strict=True):
            if b - t < 6 or j - i < 3:
                continue
            box = x + i, y + t, x + j, y + b
            sample = cv2.resize(
                im.crop(probes.g, box), glyph.shape[::-1], interpolation=cv2.INTER_AREA
            )
            corr = float(cv2.matchTemplate(sample, glyph, cv2.TM_CCOEFF_NORMED)[0, 0])
            examples.append(
                {"digit": digit, "correlation": corr, "line_id": line.id, "bbox": box}
            )
        if len(examples) >= 80:
            break
    return sorted(examples, key=lambda a: -a["correlation"])


class Probes:
    def __init__(self, g, p, c, engine):
        self.g, self.page, self.config, self.engine = g, p, c, engine
        self.remaining = min(72, 6 * c.region_limit)
        self.cache = {}

    def read(self, line, box, digits=0):
        key = (line.id, box, digits)
        if key in self.cache:
            return self.cache[key]
        readings = self.cache[key] = []
        if not self.remaining or not hasattr(self.engine, "recognize_region"):
            return readings
        roi = im.crop(self.g, box)
        if roi.size > 120000 or max(roi.shape) > 1200 or np.ptp(roi) < 15:
            return readings
        angle = float(self.page.metadata.get("angle", 0.0) or 0.0)
        if abs(angle) >= 1.0 and not digits:
            paper_bg = int(np.percentile(roi, 85))
            roi, _, _ = im.warp_crop(roi, angle, border_value=paper_bg)
        if self.config.visualize:
            name = "_".join(map(str, box))
            im.write(
                self.config.root
                / f"outputs/visualizations/{self.page.page_id}_{line.id}_{name}.png",
                roi,
            )
        if digits:
            # A tiny isolated glyph needs a paper margin at recognition height.
            paper = int(
                np.percentile(
                    im.crop(self.g, im.clip(box, self.page.width, self.page.height, 4)),
                    85,
                )
            )
            v = cv2.resize(
                roi, None, fx=digits, fy=digits, interpolation=cv2.INTER_CUBIC
            )
            margin = max(2, round(v.shape[0] * (0.18 if digits == 8 else 0.08)))
            v = cv2.copyMakeBorder(
                v, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=paper
            )
            variants = [
                ("gray", digits, v),
                ("contrast", digits, cv2.normalize(v, None, 0, 255, cv2.NORM_MINMAX)),
            ]
        else:
            variants = (
                (
                    name,
                    k,
                    cv2.resize(
                        im.variant(roi, name),
                        None,
                        fx=k,
                        fy=k,
                        interpolation=cv2.INTER_CUBIC,
                    ),
                )
                for name, k in VARIANTS
            )
        from .pipeline import check_deadline

        for name, scale, image in variants:
            if not self.remaining:
                break
            check_deadline()
            self.remaining -= 1
            evidence = (
                "critical:"
                + digest(
                    [
                        self.page.page_id,
                        self.page.metadata.get("sha256"),
                        self.config.recognition_model,
                        line.id,
                        box,
                        name,
                        scale,
                        digits,
                    ]
                )[:20]
            )
            t, score = self.engine.recognize_region(image)
            readings.append(
                {
                    "id": evidence,
                    "bbox": box,
                    "variant": name,
                    "scale": scale,
                    "text": t,
                    "score": score,
                }
            )
        return readings


def suffix_gap(g, box, term, suffix):
    """A short function word at line end must occupy a separate group of ink."""
    x, y, r, s = box
    ink = cv2.threshold(
        im.crop(g, box), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )[1]
    cols = np.flatnonzero(ink.any(axis=0))
    if len(cols) < 4:
        return
    end = int(cols[-1]) + 1
    pitch = (s - y) * 0.36
    gaps = [
        (int(i) + 1, int(j))
        for i, j in itertools.pairwise(cols)
        if j - i - 1 >= max(2, pitch * 0.4)
    ]

    def before(n):
        return [
            j for i, j in gaps if abs(end - j - n * pitch) <= max(0.7, n * 0.12) * pitch
        ]

    starts, splits = before(len(term) + len(suffix)), before(len(suffix))
    if len(starts) == len(splits) == 1:
        return (max(x, x + starts[0] - 2), y, r, s), x + splits[0]


def boundaries(line, probes):
    edits = []
    original = line.text
    for m in BOUNDARY.finditer(original):
        a, b = [v for v in m.groups() if v]
        if m["suffix"] and not (
            a.islower() and b.islower() and ("-" in a or len(a) >= 5)
        ):
            continue
        proposed = a + " " + b
        pattern = re.compile(
            r"(?<!\w)" + re.escape(a) + r"\s+" + re.escape(b) + r"(?!\w)"
        )
        sources = [
            alt.get("id", alt.get("source"))
            for alt in line.alternatives
            if (alt.get("score") or 0) >= 0.85
            and pattern.search(alt.get("text") or "")
            and "".join(alt["text"].split()) == "".join(original.split())
        ]
        box = band(line, *m.span(), probes.page.width, probes.page.height)
        gap = (
            suffix_gap(probes.g, box, a, b)
            if m["suffix"] and m.end() == len(original)
            else None
        )
        if gap:
            box = gap[0]
        readings = probes.read(line, box)
        votes = [
            r["id"]
            for r in readings
            if pattern.search(r["text"]) and r["score"] >= 0.85
        ]
        accepted = bool(sources or len(votes) >= 2 or (gap and votes))
        edits.append(
            {
                "original": m[0],
                "proposed": proposed,
                "start": m.start(),
                "bbox": box,
                "readings": readings,
                "support": sources + votes,
                "gap_x": gap[1] if gap else None,
                "accepted": accepted,
            }
        )
    for edit in reversed(edits):
        if edit["accepted"]:
            i = edit["start"]
            line.text = (
                line.text[:i]
                + edit["proposed"]
                + line.text[i + len(edit["original"]) :]
            )
    return edits


def split_stack(probes, line, box, record):
    x, y, r, s = box
    digits = []
    for role, region in [
        ("numerator", (x, y, r, (y + s + 1) // 2)),
        ("denominator", (x, (y + s) // 2, r, s)),
    ]:
        results = record[role] = probes.read(
            line, region, 8 if role == "numerator" else 4
        )
        votes = [
            a["text"]
            for a in results
            if re.fullmatch("[0-9]", a["text"]) and a["score"] >= 0.85
        ]
        digit = votes[0] if len(votes) == 2 and len(set(votes)) == 1 else None
        if not digit and len(results) == 2:
            # A template can corroborate a literal OCR digit. Never map a
            # letter to a digit on its own or break a tie between two digits.
            examples = record[role + "_examples"] = digit_examples(probes, region)
            candidates = {
                r["text"] for r in results if re.fullmatch("[0-9]", r["text"])
            }
            if len(candidates) == 1 and len({e["digit"] for e in examples}) >= 5:
                best = examples[0]
                other = next(e for e in examples if e["digit"] != best["digit"])
                if (
                    best["digit"] in candidates
                    and best["correlation"] >= 0.8
                    and best["correlation"] - other["correlation"] >= 0.25
                    and any(
                        r["text"] == best["digit"] and r["score"] >= 0.5
                        for r in results
                    )
                ):
                    digit = best["digit"]
        digits.append(digit)
    if all(digits) and 0 < int(digits[0]) < int(digits[1]):
        return "/".join(digits)


def stack_reading(m, candidates, fraction):
    if not fraction:
        return
    # Require the same whole part and trailing axes in context without the
    # unresolved glyph. Do not turn an arbitrary OCR suffix into a fraction.
    matches = []
    for token in candidates:
        number = token[1]
        if m[1][-1].isalpha() and number.endswith(m[1][-1]) and m[1][-1].lower() != "x":
            number = number[:-1]
        if not re.fullmatch(r"[0-9]+(?:\s*[x×]\s*[0-9]+)*", number):
            continue
        first = re.match("[0-9]+", number)[0]
        axes = number[len(first) :]
        if not m[1].endswith(axes) or bool(axes) != bool(re.search("[x×]", m[1])):
            continue
        prefix = m[1][: len(m[1]) - len(axes)]
        if len(prefix) not in (len(first), len(first) + 1):
            continue
        if not all(
            a == b or (a in "lI" and b == "1")
            for a, b in zip(prefix, first, strict=False)
        ):
            continue
        matches.append(first + " " + fraction + axes)
    if len(set(matches)) == 1 and len(matches) >= 2:
        return matches[0]


def check_measure(line, m, probes):
    alts = alternatives(line, m)
    disputed = any(conflict(m, a) for a in alts)
    parsed = parse(m[1])
    joined = m.end(1) == m.start(2)
    box = band(line, *m.span(), probes.page.width, probes.page.height)
    angle = float(probes.page.metadata.get("angle", 0.0) or 0.0)
    geometry = stacks(probes.g, box, angle=angle, page_w=probes.page.width, page_h=probes.page.height)
    suspect = disputed or not parsed or joined or bool(geometry)
    readings = probes.read(line, box) if suspect else []
    regional = []
    for r in readings:
        tokens = [n for n in spans(r["text"]) if n[2].casefold() == m[2].casefold()]
        if len(tokens) == 1:
            r["candidate"] = tokens[0][0]
            if r["score"] >= 0.85:
                regional.append(tokens[0])
    record = {
        "original": m[0],
        "bbox": box,
        "native": alts,
        "stack_boxes": geometry,
        "readings": readings,
        "review": True,
    }
    refined = m[0]
    reason = "valid syntax, no conflicting reading"
    if geometry:
        parsed = None
        reason = "possible stacked fraction, insufficient evidence"
        if len(geometry) == 1:
            fraction = split_stack(probes, line, geometry[0], record)
            replacement = stack_reading(m, regional, fraction)
            if replacement and all(
                a["unit"].casefold() == m[2].casefold() for a in alts
            ):
                refined = replacement + m[0][len(m[1]) :]
                parsed = parse(replacement)
                reason = "stack geometry, both isolated digits and repeated whole-part readings"
    elif not parsed:
        reason = "invalid expression"
    elif disputed:
        reason = "conflicting readings"
        if (
            all(
                not conflict(m, a) or (a["unit"] == m[2] and not parse(a["expression"]))
                for a in alts
            )
            and sum(parse(t[1]) == parsed for t in regional) >= 2
            and all(
                parse(t[1]) in (parsed, None) or re.sub(r"[x×\s]", "", m[1]) == t[1]
                for t in regional
            )
        ):
            reason = (
                "regional readings support valid expression over malformed alternatives"
            )
        else:
            parsed = None
    elif joined:
        if any(parse(t[1]) and parse(t[1]) != parsed for t in regional):
            reason = "conflicting regional readings at unit boundary"
            parsed = None
        else:
            reason = "compact unit boundary retained"
    choices = {
        m[0],
        *(a["text"] for a in alts),
        *(r["candidate"] for r in readings if "candidate" in r),
    }
    record.update(
        refined=refined,
        parsed=parsed,
        reason=reason,
        alternatives=sorted(choices - {refined}),
    )
    return record


def verify(rgb, p, c, engine):
    probes = Probes(im.gray(rgb), p, c, engine)
    audit = p.metadata["critical_fields"] = {}

    # Schedule malformed or disputed numbers before spacing-only checks.
    def priority(line):
        for m in spans(line.text):
            if not parse(m[1]) or any(conflict(m, a) for a in alternatives(line, m)):
                return 0
        return 1

    for line in sorted(p.lines, key=priority):
        original = line.text
        if not original:
            continue
        edits = boundaries(line, probes)
        records = {}
        matches = list(spans(line.text))
        for i, m in enumerate(matches):
            records[str(i)] = check_measure(line, m, probes)
        for i, m in reversed(list(enumerate(matches))):
            line.text = (
                line.text[: m.start()]
                + records[str(i)]["refined"]
                + line.text[m.end() :]
            )
        if not records and not edits:
            continue
        audit[line.id] = {
            "original": original,
            "refined": line.text,
            "source": line.evidence_ids[:1],
            "measurements": records,
            "boundaries": edits,
        }
        if edits or any(not r["parsed"] or r["readings"] for r in records.values()):
            line.review = True
        if line.text != original:
            line.review = True
            line.score = None
            line.reason = (
                "regional refinement, original reading in metadata.critical_fields"
            )
    p.quality["critical_probes"] = sum(map(len, probes.cache.values()))
