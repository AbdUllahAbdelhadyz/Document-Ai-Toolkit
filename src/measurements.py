"""Lossless measurement spans. A candidate need not be a valid number."""

import re
import unicodedata
from fractions import Fraction

from .schema import Measurement

VULGAR = "¼½¾⅐⅑⅒⅓⅔⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞"
SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
SUB = "₀₁₂₃₄₅₆₇₈₉"
SLASH = "/⁄∕"
UNITS = (
    r"(?:lbs?|pounds?)\.?\s*(?:(?:to\s+the|per)\s+(?:square|sq\.?)\s+inch|/\s*in[²2])"
    r"|p\.?s\.?i|lbs?|pounds?|oz|ft|feet|foot|inches|inch|in|yds?|kg|cm|mm|bar|kpa|mpa"
)
# Keep malformed components together so a valid tail cannot become a new value.
ATOM = (
    rf"(?:[0-9IlOSB?]{{1,32}}(?:[a-wyz?]{{1,2}}[0-9]{{0,16}})?|[.,][0-9]+)"
    rf"(?:[.,][0-9]+)?(?:\s*[{VULGAR}]|\s*[{SUP}]+[{SLASH}]?[{SUB}]*"
    rf"|\s*[{SUB}]+|(?:[ -]+[0-9]+)?\s*[{SLASH}]{{1,2}}\s*[\d?IlO]*)?"
    rf"|[{VULGAR}]|[{SUP}]+[{SLASH}]?[{SUB}]+|[{SLASH}][0-9]+"
)
MEASURE = re.compile(
    rf"(?<![\w/⁄])((?:{ATOM})(?:\s*[x×]\s*(?:{ATOM})?){{0,4}}?)\s*({UNITS})\b\.?",
    re.IGNORECASE,
)


def spans(text):
    for m in MEASURE.finditer(text or ""):
        if any(c.isnumeric() or c == "?" for c in m[1]) or re.fullmatch(
            r"[IlOSB]{2,}(?:\s*[x×]\s*[IlOSB]+)*", m[1]
        ):
            yield m


def parse(expression):
    """Return normalized dimensions and exact rational strings, or abstain."""
    parts, values = [], []
    for token in re.split("[xX×]", expression):
        s = token.strip().replace(",", ".")
        s = re.sub(
            rf"[{VULGAR}]", lambda m: " " + unicodedata.normalize("NFKC", m[0]), s
        )
        s = re.sub(rf"([{SUP}]+)[{SLASH}]?([{SUB}]+)", r" \1/\2", s)
        if re.search(rf"[{SUP}{SUB}]", re.sub(rf"[{SUP}]+/[{SUB}]+", "", s)):
            return None
        s = re.sub(rf"\s*[{SLASH}]\s*", "/", unicodedata.normalize("NFKC", s)).strip()
        if len(s) > 64:
            return None
        if re.fullmatch(r"[0-9]*\.?[0-9]+", s):
            value = Fraction(s)
        elif m := re.fullmatch(r"(?:([0-9]+)[ -]+)?([0-9]+)/([0-9]+)", s):
            if not int(m[3]) or (m[1] and int(m[2]) >= int(m[3])):
                return None
            value = int(m[1] or 0) + Fraction(int(m[2]), int(m[3]))
            s = s.replace("-", " ")
        else:
            return None
        parts.append(s)
        values.append(str(value))
    return {"normalized": " × ".join(parts), "exact": values}


def alternatives(line, m):
    """Match by position within comparable spans, even with dropped measurements."""
    out = []
    for a in line.alternatives:
        t = a.get("text") or ""
        if not t or not line.text:
            continue
        matches = list(spans(t))
        if not matches:
            continue
        pos = m.start() / len(line.text)
        best = min(matches, key=lambda n: abs(n.start() / len(t) - pos))
        if abs(best.start() / len(t) - pos) <= max(0.045, 2 / len(t)):
            out.append(
                {
                    "id": a.get("id", a.get("source")),
                    "text": best[0],
                    "expression": best[1],
                    "unit": best[2],
                    "score": a.get("score"),
                }
            )
    return out


def conflict(m, other):
    return m[2].casefold() != other["unit"].casefold() or (
        m[1] != other["expression"] and parse(m[1]) != parse(other["expression"])
    )


def measurements(lines, audit=None):
    out = []
    for line in lines:
        records = (audit or {}).get(line.id, {}).get("measurements", {})
        for i, m in enumerate(spans(line.text)):
            record = records.get(str(i))
            alts = alternatives(line, m)
            resolved = parse(m[1]) and not any(conflict(m, a) for a in alts)
            choices = {a["text"] for a in alts}
            if record and record["refined"] == m[0]:
                resolved = record["parsed"]
                choices.update(record["alternatives"])
            out.append(
                Measurement(
                    text=m[0],
                    value=m[1] if resolved else None,
                    unit=m[2],
                    line_id=line.id,
                    alternatives=sorted(choices - {m[0]}),
                )
            )
    return out
