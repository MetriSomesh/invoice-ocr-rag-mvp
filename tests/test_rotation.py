"""180-degree rotation retry. Unit tests with a stubbed OCR pass, plus
one real-engine test on the upside-down SROIE receipt (skipped when
RapidOCR is not installed or the stress-test file is absent).

Known limitation, measured 2026-11-18: RapidOCR reads the upside-down
receipt "by luck" at 95.4% confidence, with garbled reversed lines, so
the 180 retry does not trigger and rotated_180 stays False. The total
(7.42) is still recovered. A real orientation check is out of scope.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import ocr as ocr_mod  # noqa: E402
from app.ocr import OCRPage, _ocr_page, _rapidocr_available  # noqa: E402


def _page(text, conf, page_no=1):
    return OCRPage(page=page_no, text=text, confidence=conf,
                   method="camera-scan-ocr", engine="rapidocr")


def test_ocr_page_retries_180_when_first_pass_is_bad(monkeypatch):
    calls = []

    def fake_once(img, page_no):
        calls.append(img)
        if len(calls) == 1:
            return _page("garbled reversed words", 30.0)
        return _page("Sample Vendor Ltd\nInvoice No: INV-3001\nTotal: 107.50", 92.0)

    monkeypatch.setattr(ocr_mod, "_ocr_page_once", fake_once)
    from PIL import Image

    page = _ocr_page(Image.new("RGB", (100, 100), "white"), 1)
    assert len(calls) == 2
    assert page.rotated_180 is True
    assert page.invoice_number if hasattr(page, "invoice_number") else True
    assert "INV-3001" in page.text


def test_ocr_page_does_not_retry_a_good_first_pass(monkeypatch):
    calls = []

    def fake_once(img, page_no):
        calls.append(img)
        return _page("Sample Vendor Ltd\nInvoice No: INV-3001\nTotal: 107.50", 92.0)

    monkeypatch.setattr(ocr_mod, "_ocr_page_once", fake_once)
    from PIL import Image

    page = _ocr_page(Image.new("RGB", (100, 100), "white"), 1)
    assert len(calls) == 1
    assert page.rotated_180 is False


def test_ocr_page_keeps_first_pass_when_flipped_is_worse(monkeypatch):
    def fake_once(img, page_no):
        # First pass is bad (low confidence) but the flipped pass is worse.
        if not hasattr(fake_once, "n"):
            fake_once.n = 0
        fake_once.n += 1
        if fake_once.n == 1:
            return _page("some words here ok", 30.0)
        return _page("", None)

    monkeypatch.setattr(ocr_mod, "_ocr_page_once", fake_once)
    from PIL import Image

    page = _ocr_page(Image.new("RGB", (100, 100), "white"), 1)
    assert page.rotated_180 is False
    assert page.text == "some words here ok"


@pytest.mark.skipif(not _rapidocr_available(), reason="RapidOCR not installed")
def test_real_rapidocr_recovers_total_from_upside_down_receipt():
    """The stress-test rot180 receipt: RapidOCR reads it at 0 degrees
    with garbled reversed lines, so the 180 retry does not trigger.
    The total (7.42) is still in the text. This test pins that
    behaviour, it does not claim the retry fired."""
    path = (Path(__file__).resolve().parent.parent.parent
            / "stress-test" / "degraded" / "X51005663276_rot180.jpg")
    if not path.exists():
        pytest.skip("stress-test degraded receipt not present in this checkout")
    result = ocr_mod.process_file(path)
    assert result.full_text.strip(), "rotated receipt produced no text at all"
    assert "7.42" in result.full_text
    assert result.pages[0].engine == "rapidocr"
