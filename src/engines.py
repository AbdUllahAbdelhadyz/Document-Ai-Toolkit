import importlib.metadata as md
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .imaging import (
    area,
    box_corners,
    center,
    checksum,
    crop,
    inside,
    intersect,
    iou,
    prepare,
    project,
    sanitize_box,
    warp_crop,
    write,
)
from .objects import drawings
from .schema import Layout, Line, atomic, save

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
REVISIONS = {
    "PP-DocLayout-L": "ca760c3336d922ee63cdbff85003181222e3911c",
    "PP-OCRv5_mobile_det": "0d63e78e2b680928f6b1747d76a08db6e645efb7",
    "en_PP-OCRv5_mobile_rec": "267c36e24c331595590fe7bd72bde2436fd286f2",
    "SLANet_plus": "bae6e5f8c3c4e7da0c0b7639fdf3228fe76184e2",
}


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def device(c):
    from .runtime import verify_paddle_inference_readiness

    res = verify_paddle_inference_readiness(c.device)
    return res["resolved_device"]


def verify(c):
    import paddle
    import paddleocr
    import paddlex
    from paddleocr import LayoutDetection, PaddleOCR, TableStructureRecognition

    from .runtime import verify_paddle_inference_readiness

    assert all(
        (LayoutDetection, PaddleOCR, TableStructureRecognition, paddleocr, paddlex)
    )
    readiness = verify_paddle_inference_readiness(c.device, use_cache=False)
    d = readiness["resolved_device"]
    try:
        smi = subprocess.check_output(["nvidia-smi"], text=True, timeout=12)
    except (OSError, subprocess.SubprocessError) as e:
        smi = str(e)
    info = {
        "python": sys.version,
        "device": d,
        "readiness_reason": readiness["reason"],
        "cuda": paddle.version.cuda(),
        "nvidia_smi": smi,
        "packages": {p.name: p.version for p in md.distributions()},
    }
    if c.device == "auto" and d == "cpu":
        print(f"GPU auto-selection fallback: {readiness['reason']}")
    print(d, paddle.__version__, paddleocr.__version__, paddlex.__version__)
    return info


class Engines:
    def __init__(self, c):
        self.c = c
        self.loaded = {}
        self.verified = {}
        self.cost = {}
        self.disabled = {}
        self.vlm_client = None

    def get_vlm_client(self, vlm_exe: Path):
        from .optional import QwenWorkerClient

        if self.vlm_client is not None and Path(self.vlm_client.vlm_exe) != Path(vlm_exe):
            self.vlm_client.close()
            self.vlm_client = None
        if self.vlm_client is None:
            self.vlm_client = QwenWorkerClient(vlm_exe)
        return self.vlm_client

    def close(self) -> None:
        if self.vlm_client is not None:
            try:
                self.vlm_client.close()
            finally:
                self.vlm_client = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def directory(self, name):
        from huggingface_hub import snapshot_download

        path = (
            Path(os.environ.get("HDA_MODELS", str(self.c.root / "cache/models"))) / name
        )
        if "HDA_MODELS" not in os.environ:
            path = path / REVISIONS.get(name, "main")
        if not all(
            (path / ("inference." + x)).is_file() for x in ("json", "pdiparams", "yml")
        ):
            cached = Path(
                snapshot_download(
                    "PaddlePaddle/" + name,
                    revision=REVISIONS.get(name),
                    allow_patterns="inference.*",
                )
            )
            for suffix in ("json", "pdiparams", "yml"):
                file = "inference." + suffix
                atomic(path / file, (cached / file).read_bytes())
        return str(path)

    def confirm(self, key, pred, expected):
        actual = pred.config["Global"]["model_name"]
        if actual != expected:
            raise RuntimeError(f"Expected {expected}, got {actual}")
        self.verified[key] = dict(
            name=actual, sha256=checksum(Path(pred.model_dir) / "inference.pdiparams")
        )

    def get(self, key):
        if key in self.disabled:
            raise ValueError(self.disabled[key])
        if key in self.loaded:
            return self.loaded[key]
        from paddleocr import LayoutDetection, PaddleOCR, TableStructureRecognition

        c = self.c
        start = time.perf_counter()
        resolved_dev = device(c)
        is_x86 = platform.machine().lower() in ("amd64", "x86_64", "x86", "i386", "i686")
        want_mkldnn = bool(c.enable_mkldnn and resolved_dev == "cpu" and is_x86)

        def _build_predictor(use_mkldnn: bool):
            threads = c.resolve_cpu_threads(use_mkldnn=use_mkldnn)
            common = dict(device=resolved_dev, enable_mkldnn=use_mkldnn, cpu_threads=threads)
            if key == "ocr":
                m = PaddleOCR(
                    text_detection_model_name=c.detection_model,
                    text_detection_model_dir=self.directory(c.detection_model),
                    text_recognition_model_name=c.recognition_model,
                    text_recognition_model_dir=self.directory(c.recognition_model),
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                    use_textline_orientation=False,
                    text_recognition_batch_size=c.batch_size,
                    text_det_limit_side_len=1920,
                    text_det_limit_type="max",
                    text_det_box_thresh=c.detection_threshold,
                    text_rec_score_thresh=0.0,
                    **common,
                )
                self.confirm(
                    "detection", m.paddlex_pipeline.text_det_model, c.detection_model
                )
                self.confirm(
                    "recognition",
                    m.paddlex_pipeline.text_rec_model,
                    c.recognition_model,
                )
                return m
            cls, name, params = (
                (
                    LayoutDetection,
                    c.layout_model,
                    dict(threshold=c.layout_threshold, layout_nms=False),
                )
                if key == "layout"
                else (TableStructureRecognition, c.table_model, {})
            )
            m = cls(model_name=name, model_dir=self.directory(name), **params, **common)
            self.confirm(key, m.paddlex_predictor, name)
            return m

        try:
            model = _build_predictor(want_mkldnn)
        except Exception as exc:
            if not want_mkldnn:
                raise
            logging.warning(
                "oneDNN/MKL-DNN initialization failed for %s (%s); falling back to enable_mkldnn=False",
                key,
                exc,
            )
            model = _build_predictor(False)
        self.loaded[key] = model
        self.cost[key] = time.perf_counter() - start
        return model

    def recognize_region(self, gray):
        """Use the already verified recognizer without a second detection pass."""
        recognizer = self.get("ocr").paddlex_pipeline.text_rec_model
        (result,) = recognizer(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        return result["rec_text"], float(result["rec_score"])

    def predict(self, key, arr, p, tag):
        model = self.get(key)
        bgr = cv2.cvtColor(
            arr, cv2.COLOR_RGB2BGR if arr.ndim == 3 else cv2.COLOR_GRAY2BGR
        )
        now = time.perf_counter()
        (result,) = model.predict(bgr)
        p.metadata.setdefault("inference_seconds", {})[tag] = time.perf_counter() - now
        raw = result.json
        if callable(raw):
            raw = raw()
        directory = {"layout": "layout", "ocr": "ocr", "table": "tables"}[key]
        path = self.c.root / "outputs" / directory / f"{p.page_id}_{tag}.json"
        save(path, raw)
        if key == "layout" and self.c.visualize:
            try:
                result.save_to_img(str(path.with_suffix(".png")))
            except Exception as exc:
                logging.exception("Official visualization")
                p.warnings.append("Official rendering unavailable: " + str(exc))
        return raw


def body(raw, field):
    if not isinstance(raw, dict):
        raise ValueError("Expected native prediction object")
    data = raw.get("res", raw)
    if not isinstance(data, dict) or field not in data:
        raise ValueError(f"Missing {field}. Refusing legacy or malformed result")
    return data


def parse_layout(raw, p, inv_m=None):
    out = []
    for i, r in enumerate(body(raw, "boxes")["boxes"]):
        try:
            coord = r["coordinate"]
            b, notes, err = sanitize_box(coord, p.width, p.height) if inv_m is None else (None, [], None)
            if inv_m is not None:
                raw_b, raw_notes, raw_err = sanitize_box(
                    coord,
                    int(round(max(p.width, float(coord[2]) + 1))) if len(coord) == 4 else p.width,
                    int(round(max(p.height, float(coord[3]) + 1))) if len(coord) == 4 else p.height,
                )
                if raw_err is not None:
                    raise ValueError(raw_err)
                _, b = project(box_corners(raw_b), inv_m, p.width, p.height)
                notes = raw_notes
                err = None
            if err is not None:
                raise ValueError(err)
            inv = "inverted coordinates normalized" in notes
            if inv:
                p.warnings.append(f"Layout box {i}: inverted coordinates normalized")
            out.append(
                Layout(
                    id=f"r{i + 1}",
                    bbox=b,
                    label=r["label"],
                    coordinate=tuple(float(v) for v in coord),
                    cls_id=r.get("cls_id"),
                    score=r.get("score"),
                    native_order=r.get("order"),
                    review=inv or r.get("score") is None or r["score"] < 0.6,
                )
            )
        except (KeyError, ValueError, TypeError) as e:
            p.warnings.append(f"Invalid layout box {i}: {e}")
    p.metadata["overlaps"] = [
        (a.id, b.id, iou(a.bbox, b.bbox))
        for i, a in enumerate(out)
        for b in out[:i]
        if intersect(a.bbox, b.bbox)
    ]
    return out


def parse_lines(raw, m, p, tag, c):
    d = body(raw, "rec_texts")
    out = []
    scores = d.get("rec_scores", [None] * len(d["rec_texts"]))
    for index, (t, s, poly) in enumerate(
        zip(d["rec_texts"], scores, d["rec_polys"], strict=True)
    ):
        try:
            points, b = project(poly, m, p.width, p.height)
            out.append(
                Line(
                    id=f"{tag}:{index}",
                    bbox=b,
                    polygon=points,
                    text=t or None,
                    score=s,
                    source=tag,
                    review=not t or s is None or s < c.review_threshold,
                )
            )
        except (ValueError, TypeError) as e:
            p.warnings.append(f"Invalid {tag} line: {e}")
    if len(d.get("dt_polys", [])) > len(out):
        p.warnings.append(f"{tag}: detected text without transcription")
    return out


def merge(lines, extra):
    """Provisional union only for stable drawing masks and regional crop proposals."""
    for l in extra:
        near = max(lines, key=lambda a: iou(a.bbox, l.bbox), default=None)
        if near and (
            iou(near.bbox, l.bbox) > 0.38
            or (
                intersect(near.bbox, l.bbox) > 0.72 * min(area(near.bbox), area(l.bbox))
                and (
                    near.text == l.text
                    or max(area(near.bbox), area(l.bbox))
                    < 2.7 * min(area(near.bbox), area(l.bbox))
                )
            )
        ):
            if near.text != l.text:
                near.alternatives.append(
                    dict(text=l.text, score=l.score, source=l.source, bbox=l.bbox)
                )
                near.review = True
        elif l.text:
            l.review = True
            lines.append(l)


def ocr(rgb, p, c, eng):
    sets = {}
    stats = {}
    transforms = {}

    def recognize(a, tag, m):
        transforms[tag] = m.tolist()
        raw = eng.predict("ocr", a, p, tag)
        parsed = parse_lines(raw, m, p, tag, c)
        p.raw_lines.extend(l.model_copy(deep=True) for l in parsed)
        return parsed

    from .pipeline import check_deadline

    for name in c.variants:
        check_deadline()
        a, m = prepare(rgb, name, p.metadata["angle"])
        if c.save_intermediate:
            write(c.root / f"outputs/preprocessed/{p.page_id}_{name}.png", a)
        lines = recognize(a, name, cv2.invertAffineTransform(m))
        sets[name] = lines
        # Ranking heuristic only. A long low-score string contributes little.
        stats[name] = dict(
            lines=len(lines),
            rank=sum(min(len(l.text or ""), 100) * (l.score or 0) ** 2 for l in lines),
            mean_score=float(np.mean([l.score for l in lines if l.score is not None]))
            if any(l.score is not None for l in lines)
            else None,
        )
        if (
            c.fast_exit_threshold is not None
            and len(lines) >= 3
            and not any(l.review for l in lines)
            and stats[name]["mean_score"] is not None
            and stats[name]["mean_score"] >= c.fast_exit_threshold
        ):
            p.metadata["fast_exit_variant"] = name
            break
    best = max(stats, key=lambda x: stats[x]["rank"])
    lines = sets.pop(best)
    for extra in sets.values():
        merge(lines, extra)
    candidates = []
    for b, _ in drawings(rgb, lines, p.layout):
        x, y, r, s = b
        if s < p.height - 2:
            cb, _, _ = sanitize_box(
                (x, s - 6, r, s + p.height * 0.035), p.width, p.height
            )
            if cb is not None:
                candidates.append(cb)
    for r in p.layout:
        b = r.bbox
        contained = [l for l in lines if inside(b, center(l.bbox))]
        if (
            not contained
            or any(l.review for l in contained)
            or r.label in ("figure", "image", "table", "figure_title")
        ) and area(b) < 0.63 * p.width * p.height:
            if not any(iou(b, a) > 0.8 for a in candidates):
                cb, _, _ = sanitize_box(b, p.width, p.height, pad=4)
                if cb is not None:
                    candidates.append(cb)
    angle = float(p.metadata.get("angle", 0.0) or 0.0)
    for j, b in enumerate(candidates[: c.region_limit]):
        check_deadline()
        raw_crop = crop(rgb, b)
        if abs(angle) >= 1.0:
            a, m_rot, _ = warp_crop(raw_crop, angle)
        else:
            a = raw_crop
            m_rot = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        base_h, base_w = a.shape[:2]
        scale = min(3, 1800 / max(base_h, base_w))
        if scale > 1:
            a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        fx = a.shape[1] / base_w
        fy = a.shape[0] / base_h
        # Compose T_crop -> M_rot -> M_scale and invert back to original page pixels.
        t_crop = np.array([[1.0, 0.0, -float(b[0])], [0.0, 1.0, -float(b[1])], [0.0, 0.0, 1.0]])
        m_rot_3 = np.vstack([m_rot, [0.0, 0.0, 1.0]])
        m_scale_3 = np.array([[fx, 0.0, 0.0], [0.0, fy, 0.0], [0.0, 0.0, 1.0]])
        fwd = (m_scale_3 @ m_rot_3 @ t_crop)[:2, :]
        inv = cv2.invertAffineTransform(fwd)
        extra = [l for l in recognize(a, f"crop{j + 1}", inv) if intersect(l.bbox, b) > 0]
        merge(lines, extra)
    for i, l in enumerate(lines):
        l.id = f"l{i + 1}"
    p.metadata.update(variants=stats, selected=best, ocr_to_original=transforms)
    if not lines:
        p.warnings.append("No OCR lines. Check page for missed text.")
    return lines
