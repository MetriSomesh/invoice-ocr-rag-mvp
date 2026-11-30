"""Photo-layout regressions, measured on real photographed invoices.

Two failures on phone photos were fixed here:

1. A header printed as two columns (labels left, values right) is
   flattened by OCR into one line per band, so the invoice number and
   date lost their pairing. The boxes still carry the geometry, so the
   label box is used to find the value printed to its right.
2. Dates printed with month names and no separators ("25Aug2026") were
   not dates at all to the extractor, and were sometimes captured as
   the invoice number.
3. A page photographed at 90 degrees reads at high confidence but as
   one long scrambled line. The geometry (vertical boxes) is the
   signal, not confidence.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.extract import _parse_date_token, _value_right_of_label, extract_fields  # noqa: E402
from app.ocr import OCRPage, _looks_sideways, _median_aspect  # noqa: E402

import re  # noqa: E402


def _w(text, left, top, width=60, height=17):
    return {"text": text, "left": left, "top": top,
            "width": width, "height": height, "conf": 90.0}


# --- dates printed without separators -----------------------------------

@pytest.mark.parametrize("token,expected", [
    ("25Aug2026", "25/08/2026"),
    ("27Nov2025", "27/11/2025"),
    ("27 Nov 2025", "27/11/2025"),
    ("17-Nov-2026", "17/11/2026"),
    ("17/11/2026", "17/11/2026"),
    ("2026-11-17", "17/11/2026"),
])
def test_month_name_dates_are_parsed(token, expected):
    assert _parse_date_token(token) == expected


def test_month_name_date_is_never_an_invoice_number():
    # The Bharat photo: OCR reads "Invoice No.!" then the date from the
    # next row. The date must not become the invoice number.
    f = extract_fields("BHARAT INDUSTRIES LLP\nInvoice No.! 25Aug2026\nGrand Total: 88,432.00\n")
    assert f["invoice_number"] != "25Aug2026"


def test_vendor_line_is_cut_at_the_next_field_label():
    # The Annapurna photo: "Bill To:" column and "Invoice No.:" column
    # share a band, so the vendor line carried the next label.
    text = ("TAX INVOICE\nShree Stores Involce Date: 27Nov2025\n"
            "GSTIN:07HBCPV5917G9Z1\nGrand Total Rs.1,29,497.00\n")
    f = extract_fields(text)
    assert f["vendor"] == "Shree Stores"
    assert f["invoice_date"] == "27/11/2025"


# --- label -> value pairing from boxes ----------------------------------

INVOICE_NO_LABEL = re.compile(
    r"(?:invoice|involce|inv[0o]ice|inv)\s*(?:no|num|number|#)\.?|inv\s*no",
    re.I)


def test_value_is_read_to_the_right_of_the_invoice_label():
    # Box geometry from the Bharat photo: the value column sits to the
    # right of the label column, half a row off vertically.
    page = [
        _w("GSTIN:24KEVCV6781Q12J", 28, 107, 106, 19),
        _w("202627/01712", 362, 113, 65, 17),
        _w("Invoice No.!", 277, 119, 65, 18),
        _w("25Aug2026", 362, 124, 62, 17),
        _w("Invoice Date!", 278, 130, 68, 17),
    ]
    got = _value_right_of_label(
        [page], INVOICE_NO_LABEL,
        lambda s: (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/_.]*", s) is not None
                   and _parse_date_token(s) is None))
    assert got == "202627/01712"


def test_no_pairing_means_none_not_a_guess():
    page = [_w("Invoice No.!", 277, 119), _w("nothing here", 20, 300)]
    assert _value_right_of_label([page], INVOICE_NO_LABEL, lambda s: True) is None


# --- sideways pages ------------------------------------------------------

def _page(words, text):
    return OCRPage(page=1, text=text, confidence=98.4,
                   method="camera-scan-ocr", words=words, engine="rapidocr")


def test_upright_boxes_are_not_sideways():
    words = [_w("word", 10 * i, 10 * i, 60, 17) for i in range(8)]
    page = _page(words, "\n".join(str(i) for i in range(20)))
    assert _median_aspect(words) > 1
    assert _looks_sideways(page) is False


def test_vertical_boxes_are_sideways():
    # A 90-degree page: every box is taller than wide and the text
    # collapses into a couple of very long lines.
    words = [_w("word", 10, 10 * i, 17, 60) for i in range(8)]
    page = _page(words, "one very long scrambled line")
    assert _median_aspect(words) < 1
    assert _looks_sideways(page) is True
