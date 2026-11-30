"""OCR for camera-scanned PDFs and image scans. RapidOCR only.

Pipeline:
  1. PDF with a text layer (digital PDF) -> PyMuPDF text extraction.
     This is exact, no OCR error. Used only when the layer yields real text.
  2. Otherwise (camera-scanned PDF, or JPG/PNG) -> render each page to an
     image at 300 DPI (pdf2image / Poppler, or PyMuPDF as fallback) and OCR
     it with RapidOCR (PP-OCR models via ONNX, no system binaries).
  3. Confidence is the mean per-line RapidOCR recognition score, 0-100.
     The engine is reported alongside the number.
     RapidOCR returns bounding boxes so extraction can parse the
     line-item table by column position.

RapidOCR is the only OCR engine. If rapidocr-onnxruntime is not
installed, OCR raises a clear error naming it. There is no fallback.
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from pdf2image import convert_from_path
from PIL import Image, ImageOps

from .config import settings


@dataclass
class OCRPage:
    page: int
    text: str
    confidence: float | None  # mean line confidence, 0-100, or None for text-layer
    method: str  # "digital-pdf-text" | "camera-scan-ocr"
    # Word boxes for layout-aware extraction: {text, left, top, width, height, conf}.
    # Empty for text-layer pages (no OCR was run).
    words: list[dict] = field(default_factory=list)
    engine: str = ""  # "rapidocr" | "" (text layer)
    rotated_180: bool = False  # True when a retry won (any angle)
    rotation: int = 0  # degrees the winning retry rotated the page by


@dataclass
class OCRResult:
    full_text: str
    pages: list[OCRPage] = field(default_factory=list)
    method: str = "unknown"
    avg_confidence: float | None = None
    engine: str = ""  # which OCR engine actually ran

    @property
    def is_low_confidence(self) -> bool:
        return self.avg_confidence is not None and self.avg_confidence < 60


def _rapidocr_available() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


def _require_rapidocr() -> None:
    if not _rapidocr_available():
        raise RuntimeError(
            "RapidOCR is not installed. Run: pip install rapidocr-onnxruntime "
            "(see requirements.txt). There is no other OCR engine in this app."
        )


_RAPID_ENGINE = None


def _rapidocr_engine():
    """Lazily build the RapidOCR engine (model load is ~1-2 s, once)."""
    global _RAPID_ENGINE
    if _RAPID_ENGINE is None:
        _require_rapidocr()
        from rapidocr_onnxruntime import RapidOCR

        _RAPID_ENGINE = RapidOCR()
    return _RAPID_ENGINE


def _respace(text: str) -> str:
    """Restore word spaces that PP-OCR recognition drops.

    RapidOCR returns 'NorthbridgeTradersLtd' / 'PO No' as one run. Two
    camel-case rules put the boundaries back without touching serials
    ('CS00084670', 'INV-9912'). letters next to digits are left alone
    because that is exactly how document numbers look.
    """
    t = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    t = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def _rapid_to_page(result, page_no: int) -> OCRPage:
    """Convert RapidOCR output to boxes + text + confidence.

    Each detected box is one token for the table parser (PP-OCR already
    separates qty / unit price / amount into their own boxes), so the
    column-based line-item parsing applies to these word boxes.
    """
    words: list[dict] = []
    confs: list[float] = []
    for entry in result or []:
        try:
            box, text, score = entry[0], entry[1], entry[2]
        except (TypeError, IndexError):
            continue
        token = _respace(str(text).strip())
        if not token:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        try:
            conf = float(score) * 100.0
        except (TypeError, ValueError):
            conf = -1.0
        if conf >= 0:
            confs.append(conf)
        words.append({
            "text": token,
            "left": int(min(xs)),
            "top": int(min(ys)),
            "width": int(max(xs) - min(xs)),
            "height": int(max(ys) - min(ys)),
            "conf": conf,
        })

    # Rebuild text line by line from the boxes (top -> left ordering).
    words.sort(key=lambda w: (w["top"], w["left"]))
    heights = sorted(w["height"] or 0 for w in words)
    med_h = heights[len(heights) // 2] if heights else 10
    tol = max(4, 0.6 * (med_h or 10))
    lines: list[str] = []
    current: list[dict] = []
    current_top = None
    for w in words:
        if current_top is not None and abs(w["top"] - current_top) > tol:
            lines.append(" ".join(x["text"] for x in sorted(current, key=lambda x: x["left"])))
            current = []
        if not current:
            current_top = w["top"]
        current.append(w)
    if current:
        lines.append(" ".join(x["text"] for x in sorted(current, key=lambda x: x["left"])))

    avg = round(sum(confs) / len(confs), 1) if confs else None
    return OCRPage(page=page_no, text="\n".join(lines).strip(), confidence=avg,
                   method="camera-scan-ocr", words=words)


def _ocr_rapidocr(pil_img: Image.Image, page_no: int) -> OCRPage:
    engine = _rapidocr_engine()
    arr = np.array(pil_img.convert("RGB"))
    result, _elapse = engine(arr)
    page = _rapid_to_page(result, page_no)
    page.engine = "rapidocr"
    return page


def _ocr_page_once(pil_img: Image.Image, page_no: int) -> OCRPage:
    """OCR one page with RapidOCR. No fallback engine exists."""
    return _ocr_rapidocr(pil_img, page_no)


def _page_score(page: OCRPage) -> tuple[int, float]:
    """How much text a page yielded: (word count, confidence or 0)."""
    return (len(page.text.split()), page.confidence or 0.0)


def _median_aspect(words: list[dict]) -> float:
    """Median width/height of the detected boxes.

    Upright document text is much wider than it is tall (5 to 8 is
    typical). Text detected sideways is taller than wide (below 1.0).
    """
    ratios = sorted(w["width"] / w["height"] for w in words
                    if (w.get("height") or 0) > 0)
    if not ratios:
        return 0.0
    return ratios[len(ratios) // 2]


def _looks_sideways(page: OCRPage) -> bool:
    """True when the page was photographed / scanned at 90 degrees.

    Confidence cannot detect this: RapidOCR reads a sideways page with
    high confidence (measured 98.4 on a 90-degree render), it just packs
    the whole page into one or two very long lines because every text
    box is vertical. So the signal is geometric: vertical boxes plus a
    collapsed line count.
    """
    if len(page.words) < 5 or len(page.text.splitlines()) > 4:
        return False
    return _median_aspect(page.words) < 1.0


def _page_rank(page: OCRPage) -> tuple[int, int, float]:
    """Rank a candidate OCR pass: upright layout first, then words, then
    confidence. Confidence is deliberately last because a sideways page
    can score 98% while being unusable."""
    upright = 1 if _median_aspect(page.words) >= 1.0 else 0
    return (upright, len(page.words), page.confidence or 0.0)


def _ocr_page(pil_img: Image.Image, page_no: int) -> OCRPage:
    """OCR one page, trying rotated passes when the page looks wrong.

    Two retry triggers:
      - a sideways page (90 or 270 degrees): vertical text boxes, few
        long lines. Both quarter turns are tried.
      - a bad first pass (confidence under 40, fewer than 5 words, or
        under 20 characters): the 180-degree retry, as before.

    A normal page pays no extra OCR pass. The better pass wins, and the
    angle that won is recorded (OCRPage.rotation, rotated_180).
    """
    page = _ocr_page_once(pil_img, page_no)
    words, conf = _page_score(page)
    first_pass_ok = conf >= 40 and words >= 5 and len(page.text.strip()) >= 20
    if _looks_sideways(page):
        angles = (90, 270)
    elif first_pass_ok:
        return page
    else:
        angles = (180,)

    best = page
    for deg in angles:
        try:
            cand = _ocr_page_once(pil_img.rotate(deg, expand=True), page_no)
        except Exception:  # noqa: BLE001 - the current best stands
            continue
        if _page_rank(cand) > _page_rank(best):
            cand.rotated_180 = True
            cand.rotation = deg
            best = cand
    return best


def _render_pdf_pages(p) -> list[Image.Image]:
    """Render PDF pages to images: Poppler if present, else PyMuPDF.

    PyMuPDF is already a dependency, so a camera-scan PDF still works on a
    machine without Poppler. It just uses the other renderer.
    """
    if shutil.which("pdftoppm") or settings.poppler_path:
        return convert_from_path(str(p), dpi=settings.ocr_dpi,
                                 poppler_path=settings.poppler_path)
    images: list[Image.Image] = []
    doc = fitz.open(p)
    for page in doc:
        pix = page.get_pixmap(dpi=settings.ocr_dpi)
        images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    doc.close()
    return images


def _digital_pdf_text(path: Path) -> list[OCRPage] | None:
    """Return text-layer pages if the PDF has a usable text layer, else None.

    'Usable' = at least 50 non-space characters across the document.
    Camera scans have an empty / near-empty layer, so they fall through to OCR.
    """
    try:
        doc = fitz.open(path)
        pages: list[OCRPage] = []
        total = 0
        for i, page in enumerate(doc, start=1):
            text = (page.get_text() or "").strip()
            total += len(text)
            pages.append(OCRPage(page=i, text=text, confidence=None, method="digital-pdf-text"))
        doc.close()
        return pages if total >= 50 else None
    except Exception:
        return None


def _load_image(path: Path) -> Image.Image:
    """Open a photo and apply the EXIF orientation the camera stored.

    Phone cameras save the sensor image and record the display rotation
    in EXIF. Without transposing, a portrait photo reaches OCR sideways
    and the page reads as one scrambled line. This is a lossless pixel
    rotation, not image enhancement: nothing is rewritten or invented.
    """
    img = Image.open(path)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:  # noqa: BLE001 - a missing / bad EXIF block is fine
        pass
    return img


def process_file(path: str | Path) -> OCRResult:
    """Read a real file and return its text + per-page confidence.

    Accepts .pdf, .jpg/.jpeg, .png. No file content is invented: if OCR
    reads nothing, full_text is empty and confidence is None.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        text_pages = _digital_pdf_text(p)
        if text_pages is not None:
            full = "\n".join(pg.text for pg in text_pages if pg.text)
            return OCRResult(full_text=full, pages=text_pages,
                             method="digital-pdf-text", avg_confidence=None)
        # Camera-scanned PDF: render pages, then OCR each one.
        images = _render_pdf_pages(p)
        pages = [_ocr_page(img, i + 1) for i, img in enumerate(images)]
        confs = [pg.confidence for pg in pages if pg.confidence is not None]
        avg = round(sum(confs) / len(confs), 1) if confs else None
        full = "\n".join(pg.text for pg in pages if pg.text)
        method = pages[0].method if pages else "camera-scan-ocr"
        return OCRResult(full_text=full, pages=pages, method=method,
                         avg_confidence=avg,
                         engine=next((pg.engine for pg in pages if pg.engine), ""))

    if suffix in {".jpg", ".jpeg", ".png"}:
        pages = [_ocr_page(_load_image(p), 1)]
        return OCRResult(full_text=pages[0].text, pages=pages,
                         method=pages[0].method, avg_confidence=pages[0].confidence,
                         engine=pages[0].engine)

    if suffix == ".txt":
        text = p.read_text(encoding="utf-8", errors="ignore")
        return OCRResult(full_text=text.strip(),
                         pages=[OCRPage(page=1, text=text.strip(), confidence=None, method="text-file")],
                         method="text-file", avg_confidence=None)

    raise ValueError(f"Unsupported file type: {suffix}. Upload PDF, JPG or PNG.")
