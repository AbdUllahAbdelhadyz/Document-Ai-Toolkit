import hashlib
import io
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .schema import atomic, valid_box


def checksum(path):
    with Path(path).open("rb") as f:
        digest_fn = getattr(hashlib, "file_digest", None)
        if callable(digest_fn):
            return digest_fn(f, "sha256").hexdigest()
        h = hashlib.sha256()
        while chunk := f.read(65536):
            h.update(chunk)
        return h.hexdigest()


def exif_orientation(path) -> int:
    """Return EXIF Orientation tag (1 = normal upright) without decoding full raster."""
    try:
        with Image.open(path) as img:
            val = img.getexif().get(0x0112, 1)
            return int(val) if isinstance(val, int) and 1 <= val <= 8 else 1
    except Exception:
        return 1


def read(path):
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if "A" in img.getbands() or "transparency" in img.info:
            top = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", top.size, "white"), top)
        return np.asarray(img.convert("RGB")).copy()


def write(path, arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    atomic(path, buf.getvalue())


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb


def crop(a, b):
    return a[b[1] : b[3], b[0] : b[2]]


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def inside(b, p):
    return b[0] <= p[0] < b[2] and b[1] <= p[1] < b[3]


def intersect(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    n = intersect(a, b)
    return n / (area(a) + area(b) - n) if n else 0


def union(boxes):
    return tuple(fn(b[i] for b in boxes) for i, fn in enumerate((min, min, max, max)))


def clip(box, w, h, pad=0):
    a, b, c, d = box
    return valid_box(
        (
            max(0, math.floor(a - pad)),
            max(0, math.floor(b - pad)),
            min(w, math.ceil(c + pad)),
            min(h, math.ceil(d + pad)),
        )
    )


def _is_real_number(v):
    return isinstance(v, (int, float, np.number)) and not isinstance(
        v, (bool, np.bool_)
    )


def sanitize_box(box, w, h, *, min_x=0, min_y=0, pad=0):
    """Normalize and clamp raw XYXY coordinates before schema validation.

    Returns (valid_xyxy_tuple | None, notes, error_reason | None).
    Never fabricates geometry for zero-area, non-finite, malformed, or completely
    out-of-bounds boxes.
    """
    if (
        not all(_is_real_number(v) for v in (w, h, min_x, min_y, pad))
        or not all(math.isfinite(float(v)) for v in (w, h, min_x, min_y, pad))
        or min_x < 0
        or min_y < 0
        or min_x >= w
        or min_y >= h
    ):
        return None, [], "invalid bounds"
    if isinstance(box, (str, bytes, dict)) or box is None:
        return None, [], "malformed bounding box"
    try:
        vals = list(box)
    except TypeError:
        return None, [], "malformed bounding box"
    if len(vals) != 4 or not all(_is_real_number(v) for v in vals):
        return None, [], "malformed bounding box"
    x1, y1, x2, y2 = (float(v) for v in vals)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None, [], "non-finite coordinates"

    notes = []
    if x1 > x2 or y1 > y2:
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        notes.append("inverted coordinates normalized")

    if pad <= 0 and (x2 - x1 <= 0 or y2 - y1 <= 0):
        return None, notes, "zero-area bounding box"

    px1, py1, px2, py2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    if px2 <= min_x or px1 >= w or py2 <= min_y or py1 >= h:
        return None, notes, "out-of-bounds bounding box"

    if px1 < min_x or py1 < min_y:
        notes.append("negative coordinates clamped")
    if px1 < min_x or py1 < min_y or px2 > w or py2 > h:
        notes.append("out-of-bounds coordinates clamped")

    bx1 = max(int(math.ceil(min_x)), math.floor(px1))
    by1 = max(int(math.ceil(min_y)), math.floor(py1))
    bx2 = min(int(math.floor(w)), math.ceil(px2))
    by2 = min(int(math.floor(h)), math.ceil(py2))
    if not (0 <= bx1 < bx2 and 0 <= by1 < by2):
        return None, notes, "zero-area bounding box"
    return valid_box((bx1, by1, bx2, by2)), notes, None


def sanitize_polygon_box(poly, w, h, *, min_x=0, min_y=0, offset=(0, 0)):
    """Extract and sanitize an XYXY box from a 4-value box or 2D/flat polygon."""
    if isinstance(poly, (str, bytes, dict)) or poly is None:
        return None, [], "malformed bounding box"
    if (
        not isinstance(offset, (tuple, list, np.ndarray))
        or len(offset) != 2
        or not all(_is_real_number(v) and math.isfinite(float(v)) for v in offset)
    ):
        return None, [], "invalid offset"
    ox, oy = float(offset[0]), float(offset[1])
    try:
        seq = poly.tolist() if isinstance(poly, np.ndarray) else list(poly)
    except TypeError:
        return None, [], "malformed bounding box"
    if not seq:
        return None, [], "malformed bounding box"
    flat = []
    if isinstance(seq[0], (list, tuple)):
        for pt in seq:
            if (
                not isinstance(pt, (list, tuple))
                or len(pt) != 2
                or not all(_is_real_number(v) for v in pt)
            ):
                return None, [], "malformed bounding box"
            flat.extend(float(v) for v in pt)
    else:
        if not all(_is_real_number(v) for v in seq):
            return None, [], "malformed bounding box"
        flat = [float(v) for v in seq]

    if len(flat) < 4 or len(flat) % 2 != 0:
        return None, [], "malformed bounding box"
    if not all(math.isfinite(v) for v in flat):
        return None, [], "non-finite coordinates"
    if len(flat) == 4:
        raw = (flat[0] + ox, flat[1] + oy, flat[2] + ox, flat[3] + oy)
        return sanitize_box(raw, w, h, min_x=min_x, min_y=min_y)
    xs = [v + ox for v in flat[0::2]]
    ys = [v + oy for v in flat[1::2]]
    return sanitize_box(
        (min(xs), min(ys), max(xs), max(ys)), w, h, min_x=min_x, min_y=min_y
    )


def analyze(rgb):
    g = gray(rgb)
    lo, hi = cv2.minMaxLoc(g)[:2]
    return dict(
        brightness=float(g.mean()),
        contrast=float(g.std()),
        blur_laplacian_variance=float(cv2.Laplacian(g, cv2.CV_32F).var()),
        blank_candidate=bool(lo > 180 and hi - lo < 9 and g.std() < 1.2),
        uniform_white=bool(lo == hi and lo >= 245 and rgb.min() == rgb.max()),
        intensity_range=[lo, hi],
    )


def variant(rgb, name):
    if name == "rgb":
        return rgb
    g = gray(rgb)
    if name == "gray":
        return g
    if name == "normalized":
        # Estimate the paper field at reduced size, then divide in full resolution.
        small = cv2.resize(
            g,
            (max(1, g.shape[1] // 8), max(1, g.shape[0] // 8)),
            interpolation=cv2.INTER_AREA,
        )
        bg = cv2.GaussianBlur(
            cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)),
            (0, 0),
            3,
        )
        return cv2.divide(g, np.maximum(cv2.resize(bg, g.shape[::-1]), 1), scale=245)
    if name == "denoised":
        return cv2.bilateralFilter(g, 5, 18, 18)
    if name == "clahe":
        return cv2.createCLAHE(1.6, (8, 8)).apply(g)
    if name == "otsu":
        return cv2.threshold(g, 0, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)[1]
    if name == "adaptive":
        return cv2.adaptiveThreshold(
            g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 13
        )
    raise ValueError(name)


def skew(rgb):
    g = gray(rgb)
    scale = min(1, 1600 / max(g.shape))
    if scale < 1:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = g.shape
    ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    connected = cv2.morphologyEx(
        ink, cv2.MORPH_CLOSE, np.ones((1, max(3, w // 80)), np.uint8)
    )
    segments = cv2.HoughLinesP(
        cv2.Canny(connected, 50, 150),
        1,
        np.pi / 720,
        max(20, w // 22),
        minLineLength=max(25, w // 9),
        maxLineGap=max(4, w // 60),
    )
    votes = []
    for x, y, r, s in [] if segments is None else segments.reshape(-1, 4):
        slope = math.degrees(math.atan2(int(s - y), int(r - x)))
        if abs(slope) <= 9 and 0.05 * h < y < 0.95 * h:
            votes.append((slope, y))
    if len(votes) < 5:
        return 0.0
    angle = float(np.median([x for x, _ in votes]))
    support = [y for x, y in votes if abs(x - angle) < 0.65]
    return (
        angle
        if abs(angle) > 0.32
        and len(support) >= 0.7 * len(votes)
        and np.ptp(support) > 0.18 * h
        else 0.0
    )


def rotation(w, h, angle):
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    new = np.ceil(np.abs(m[:, :2]) @ [w, h]).astype(int)
    m[:, 2] += (new - [w, h]) / 2
    return m, tuple(map(int, new))


def prepare(rgb, name, angle):
    v = variant(rgb, name)
    m, size = rotation(rgb.shape[1], rgb.shape[0], angle)
    if angle:
        border = (255, 255, 255) if v.ndim == 3 else 255
        v = cv2.warpAffine(
            v, m, size, flags=cv2.INTER_CUBIC, borderValue=border
        )
    return v, m


def warp_crop(arr, angle, border_value=None):
    """Rotate an RGB or grayscale crop by angle, returning (warped, forward_2x3, inverse_2x3)."""
    h, w = arr.shape[:2]
    m, size = rotation(w, h, angle)
    if not angle:
        return arr, m, cv2.invertAffineTransform(m)
    if border_value is None:
        border_value = (255, 255, 255) if arr.ndim == 3 else 255
    warped = cv2.warpAffine(
        arr, m, size, flags=cv2.INTER_CUBIC, borderValue=border_value
    )
    return warped, m, cv2.invertAffineTransform(m)


def box_corners(box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=float,
    )


def on_adjacent_page(target_page, bbox) -> bool:
    """True when target_page isolated a two-page gutter and bbox lies on the excluded facing page."""
    if target_page is None or getattr(target_page, "gutter", None) is None:
        return False
    tb = target_page.bbox
    inter = intersect(tb, bbox)
    if inter == 0:
        return True
    if not inside(tb, center(bbox)) and inter < 0.25 * max(1, area(bbox)):
        return True
    return False


def project(points, m, w, h):
    a = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(a) < 3 or not np.isfinite(a).all():
        raise ValueError("Malformed polygon")
    raw = a @ m[:, :2].T + m[:, 2]
    b, _, err = sanitize_box([*raw.min(axis=0), *raw.max(axis=0)], w, h)
    if err is not None:
        raise ValueError(err)
    p = np.clip(raw, 0, [w, h])
    return p.tolist(), b


def overlay(rgb, items, path):
    img = Image.fromarray(rgb)
    pen = ImageDraw.Draw(img)
    size = max(13, img.width // 85)
    for _i, (b, label, review) in enumerate(items):
        color = "#d43b19" if review else "#007a78"
        pen.rectangle(
            (b[0], b[1], b[2] - 1, b[3] - 1), outline=color, width=max(2, size // 8)
        )
        xy = (b[0], max(0, b[1] - size - 2))
        label = label.encode("ascii", "replace").decode()
        pen.rectangle(pen.textbbox(xy, label, font_size=size), fill=color)
        pen.text(xy, label, fill="white", font_size=size)
    write(path, np.asarray(img))


def render(rgb, p, c):
    from .views import quality_views

    quality_views(rgb, p, c)
    root = c.root / "outputs/visualizations"
    items = []
    for r in p.layout:
        label = f"{r.id} {r.label} " + ("?" if r.score is None else f"{r.score:.5f}")
        items.append((r.bbox, label, r.review))
    overlay(rgb, items, root / f"{p.page_id}_layout.png")
