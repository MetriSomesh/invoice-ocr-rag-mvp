"""India (GST) profile tests. extraction, validation, compliance, API.

The sample invoice is SYNTHETIC: "Sample Traders Pvt. Ltd." is the
conventional fictional placeholder used by accounting tools for sample
data, and the GSTINs below are synthetic numbers whose check digits are
computed correctly (Luhn mod-36) but which are NOT registered GSTINs. a valid format does not mean registered. No real company, address or
GSTIN is used anywhere in this file.

Ground truth for the canonical sample (see
scripts/generate_sample_invoice.py and INDIA_PLAN.md):
  vendor Sample Traders Pvt. Ltd., Bengaluru, Karnataka 560001
  supplier GSTIN 29AAAAA0000A1ZY, buyer GSTIN 29BBBBB1111B1ZJ
  place of supply Karnataka (29), intra-state
  Invoice No INV-2026-001, Date 17/11/2026, PO No PO-2026-114
  Laptop computer, HSN 8471, qty 2 x Rs 25,000 = Rs 50,000
  Office chair, HSN 9401, qty 4 x Rs 2,500 = Rs 10,000
  taxable value Rs 60,000; CGST 9% Rs 5,400; SGST 9% Rs 5,400
  Total GST 18% Rs 10,800; IGST Rs 0; Grand Total Rs 70,800
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="invoice-ocr-rag-india-test-"))
atexit.register(lambda: shutil.rmtree(_TMP, ignore_errors=True))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.pop("GEMINI_API_KEY", None)

from app.compliance import run_checks  # noqa: E402
from app.extract import extract_fields  # noqa: E402
from app.profiles import (  # noqa: E402
    KNOWN_GST_RATES,
    LEGACY_GST_RATES,
    gstin_check_digit,
    is_gstin_shaped,
    validate_gstin,
)

SUPPLIER_GSTIN = "29AAAAA0000A1ZY"
BUYER_GSTIN = "29BBBBB1111B1ZJ"

INDIA_TEXT = """
TAX INVOICE
Sample Traders Pvt. Ltd.
Bengaluru, Karnataka 560001
Supplier GSTIN: 29AAAAA0000A1ZY
Buyer: Sample Buyers Pvt. Ltd.
Buyer GSTIN: 29BBBBB1111B1ZJ
Place of Supply: Karnataka (29)
Invoice No: INV-2026-001
Date: 17/11/2026
PO No: PO-2026-114

Description          HSN    Qty   Unit Price   Amount
Laptop computer      8471   2     25,000       50,000
Office chair         9401   4     2,500        10,000

Subtotal: 60,000
CGST (9%): 5,400
SGST (9%): 5,400
Total GST (18%): 10,800
IGST (18%): 0.00
Round Off: 0.00
Grand Total: 70,800
Bank: Sample Bank, Acct 1000000000
"""


# --- GSTIN validation -------------------------------------------------

def test_gstin_check_digit_matches_published_example():
    # Published worked example (ClearTax / GSTN guides): the check digit
    # of 27AAPFU0939F1Z is V.
    assert gstin_check_digit("27AAPFU0939F1Z") == "V"
    assert validate_gstin("27AAPFU0939F1ZV")[0] is True


def test_synthetic_gstins_are_format_valid():
    # Success still carries the reason: format-valid does NOT mean
    # registered. only the GST portal can say that.
    for gstin in (SUPPLIER_GSTIN, BUYER_GSTIN):
        ok, reason = validate_gstin(gstin)
        assert ok is True
        assert reason == "format valid (registration not verified)"
    # Lowercase is normalised, not rejected.
    assert validate_gstin("29aaaaa0000a1zy")[0] is True


def test_brief_example_gstin_has_wrong_check_digit():
    # The task brief suggested 27AAAAA0000A1Z5 as a synthetic GSTIN.
    # Its check digit is wrong (computes to 2, not 5) and must be
    # rejected. this test pins that the validator catches it.
    ok, reason = validate_gstin("27AAAAA0000A1Z5")
    assert ok is False
    assert "check digit" in reason
    assert gstin_check_digit("27AAAAA0000A1Z") == "2"


def test_gstin_validation_rejects_bad_state_pan_and_z():
    assert validate_gstin("99AAAAA0000A1ZY")[0] is False  # no state 99
    assert validate_gstin("29AAA0A0000A1ZY")[0] is False  # PAN pattern
    assert validate_gstin("29AAAAA0000A1AY")[0] is False  # 14th char must be Z
    assert validate_gstin("29AAAAA0000A1Z")[0] is False   # too short
    assert is_gstin_shaped("29AAAAA0000A1ZY") is True
    assert is_gstin_shaped("12345678-0001") is False


def test_known_and_legacy_gst_rates():
    # GST 2.0 (22 Sep 2025): slabs are 0 / 5 / 18 / 40. 12 and 28 are
    # abolished for new supplies and are legacy-only.
    assert KNOWN_GST_RATES == {0, 5, 12, 18, 28, 40}
    assert LEGACY_GST_RATES == {12, 28}


# --- Extraction -------------------------------------------------------

def test_extract_india_sample_ground_truth():
    f = extract_fields(INDIA_TEXT, profile="india")
    assert f["vendor"] == "Sample Traders Pvt. Ltd"
    assert f["invoice_number"] == "INV-2026-001"
    assert f["invoice_date"] == "17/11/2026"
    assert f["po_number"] == "PO-2026-114"
    assert f["gstin"] == SUPPLIER_GSTIN
    assert f["gstin_valid"] is True
    assert f["tin"] == SUPPLIER_GSTIN
    assert f["buyer_gstin"] == BUYER_GSTIN
    assert f["place_of_supply"] == "Karnataka"
    assert f["currency"] == "INR"
    assert f["subtotal"] == 60_000
    assert f["cgst_amount"] == 5_400
    assert f["sgst_amount"] == 5_400
    assert f["igst_amount"] == 0.0
    assert f["gst_rate"] == 18.0
    assert f["vat_amount"] == 10_800  # total GST
    assert f["total"] == 70_800
    assert f["line_items"] == [
        {"description": "Laptop computer", "hsn": "8471", "qty": 2.0,
         "unit_price": 25_000.0, "amount": 50_000.0, "amount_uncertain": False},
        {"description": "Office chair", "hsn": "9401", "qty": 4.0,
         "unit_price": 2_500.0, "amount": 10_000.0, "amount_uncertain": False},
    ]
    assert f["hsn_codes"] == ["8471", "9401"]
    assert f["missing_fields"] == []
    assert f["profile"] == "india"


def test_extract_inter_state_igst():
    text = INDIA_TEXT.replace(
        "CGST (9%): 5,400\nSGST (9%): 5,400", "IGST (18%): 10,800")
    text = text.replace("Place of Supply: Karnataka (29)",
                        "Place of Supply: Maharashtra (27)")
    f = extract_fields(text, profile="india")
    assert f["cgst_amount"] is None
    assert f["sgst_amount"] is None
    assert f["igst_amount"] == 10_800
    assert f["vat_amount"] == 10_800
    assert f["total"] == 70_800
    r = run_checks(f, profile="india")
    by_name = {c["name"]: c["status"] for c in r["checks"]}
    assert by_name["gst_maths"] == "PASS"
    assert by_name["gst_rate_consistent"] == "PASS"
    assert r["verdict"] == "APPROVED"


def test_gst_registration_number_is_not_an_amount():
    # Regression from the SROIE stress test: a GST registration number
    # was once read as a VAT amount (2017808384.0). A GSTIN must never
    # be treated as a tax amount.
    text = ("Sample Vendor Ltd\nTAX INVOICE\nInvoice No: INV-3001\n"
            "Date: 17/11/2026\nGST REG NO: 2017808384\n"
            "Subtotal: 100.00\nTotal: 100.00\n")
    f = extract_fields(text, profile="india")
    assert f["vat_amount"] is None or f["vat_amount"] < 1_000_000


def test_ocr_glued_hsn_plus_qty_splits_only_on_maths():
    # "94014" = HSN 9401 + qty 4, glued by OCR. Split only because
    # 4 x 2,500 == 10,000.
    text = INDIA_TEXT.replace("Office chair         9401   4     2,500        10,000",
                              "Office chair 94014 2,500 10,000")
    f = extract_fields(text, profile="india")
    chair = f["line_items"][1]
    assert chair["hsn"] == "9401"
    assert chair["qty"] == 4.0
    assert chair["amount"] == 10_000
    # A 5-digit code that does NOT reconcile is left alone.
    wp = [[{"text": "Widget", "box": [0, 0, 10, 10], "confidence": 0.99},
           {"text": "12345", "box": [12, 0, 10, 10], "confidence": 0.99},
           {"text": "3,000", "box": [24, 0, 10, 10], "confidence": 0.99},
           {"text": "9,000", "box": [36, 0, 10, 10], "confidence": 0.99}]]
    f2 = extract_fields("Widget 12345 3,000 9,000", word_pages=wp, profile="india")
    assert f2["line_items"][0]["hsn"] is None


# --- Compliance -------------------------------------------------------

def test_india_checks_all_pass_on_sample():
    f = extract_fields(INDIA_TEXT, profile="india")
    r = run_checks(f, profile="india")
    by_name = {c["name"]: c["status"] for c in r["checks"]}
    assert by_name["gstin_valid"] == "PASS"
    assert by_name["gst_maths"] == "PASS"
    assert by_name["gst_rate_consistent"] == "PASS"
    assert by_name["hsn_present"] == "PASS"
    assert r["verdict"] == "APPROVED"
    assert r["risk_score"] == 0


def test_india_checks_fail_without_gstin_and_with_bad_gstin():
    no_gstin = INDIA_TEXT.replace("Supplier GSTIN: 29AAAAA0000A1ZY\n", "")
    r = run_checks(extract_fields(no_gstin, profile="india"), profile="india")
    assert {c["name"]: c["status"] for c in r["checks"]}["gstin_valid"] == "FAIL"
    assert r["verdict"] == "HOLD"
    bad = INDIA_TEXT.replace(SUPPLIER_GSTIN, "29AAAAA0000A1ZZ")
    f = extract_fields(bad, profile="india")
    assert f["gstin_valid"] is False
    r = run_checks(f, profile="india")
    assert {c["name"]: c["status"] for c in r["checks"]}["gstin_valid"] == "FAIL"


def test_india_gst_maths_fail_on_wrong_split():
    wrong = INDIA_TEXT.replace("CGST (9%): 5,400", "CGST (9%): 5,000")
    r = run_checks(extract_fields(wrong, profile="india"), profile="india")
    assert {c["name"]: c["status"] for c in r["checks"]}["gst_maths"] == "FAIL"
    assert r["verdict"] == "HOLD"


def test_cgst_sgst_mismatch_is_warn_and_legacy_rate_is_info():
    mismatch = INDIA_TEXT.replace("SGST (9%): 5,400", "SGST (10%): 6,000")
    mismatch = mismatch.replace("Total GST (18%): 10,800", "Total GST (19%): 11,400")
    mismatch = mismatch.replace("Grand Total: 70,800", "Grand Total: 71,400")
    r = run_checks(extract_fields(mismatch, profile="india"), profile="india")
    assert {c["name"]: c["status"] for c in r["checks"]}["gst_rate_consistent"] == "WARN"
    legacy = INDIA_TEXT.replace("CGST (9%): 5,400", "CGST (6%): 3,600")
    legacy = legacy.replace("SGST (9%): 5,400", "SGST (6%): 3,600")
    legacy = legacy.replace("Total GST (18%): 10,800", "Total GST (12%): 7,200")
    legacy = legacy.replace("Grand Total: 70,800", "Grand Total: 67,200")
    r = run_checks(extract_fields(legacy, profile="india"), profile="india")
    by_name = {c["name"]: c["status"] for c in r["checks"]}
    assert by_name["gst_maths"] == "PASS"
    assert by_name["gst_rate_consistent"] == "INFO"  # 12% is legacy post-2.0


def test_hsn_missing_is_warn_not_fail():
    # WARN, not FAIL. but a WARN still adds half its weight (2) to the
    # risk score, so the invoice lands in REVIEW for a human to check,
    # rather than being auto-approved with a missing HSN.
    no_hsn = INDIA_TEXT.replace("8471", "").replace("9401", "")
    r = run_checks(extract_fields(no_hsn, profile="india"), profile="india")
    assert {c["name"]: c["status"] for c in r["checks"]}["hsn_present"] == "WARN"
    assert r["verdict"] == "REVIEW"
    assert r["risk_score"] == 2


def test_generic_profile_has_no_india_checks():
    f = extract_fields(INDIA_TEXT, profile="generic")
    r = run_checks(f, profile="generic")
    names = {c["name"] for c in r["checks"]}
    assert not names & {"gstin_valid", "gst_maths", "gst_rate_consistent", "hsn_present"}
    assert f["gstin"] == SUPPLIER_GSTIN  # extraction still finds it


def test_nigeria_fixture_under_nigeria_profile_still_passes():
    # The old clean fixture is a Nigeria-style invoice (VAT 7.5%, TIN).
    # It must still pass under profile=nigeria, and it must NOT pass
    # as an Indian GST invoice (no GSTIN, no CGST/SGST split).
    from tests.test_extraction import CLEAN_TEXT
    f = extract_fields(CLEAN_TEXT, profile="nigeria")
    assert f["total"] == 1_343_750
    assert f["vat_amount"] == 93_750
    r = run_checks(f, expected_po_total=1_343_750,
                   existing_invoice_numbers=[], profile="nigeria")
    assert r["verdict"] == "APPROVED"
    r_india = run_checks(extract_fields(CLEAN_TEXT, profile="india"),
                         profile="india")
    assert {c["name"]: c["status"] for c in r_india["checks"]}["gstin_valid"] == "FAIL"


# --- API (TestClient, throwaway DB) -----------------------------------

from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "samples"
DIGITAL = SAMPLE_DIR / "sample-invoice-INV-2026-001.pdf"
SCANNED = SAMPLE_DIR / "scanned-invoice-INV-2026-001.pdf"

from sqlalchemy import create_engine as _create_engine  # noqa: E402

import app.models as _models  # noqa: E402,F401

_TEST_ENGINE = _create_engine(
    f"sqlite:///{_TMP / 'india-test.db'}", connect_args={"check_same_thread": False})
Base.metadata.create_all(bind=_TEST_ENGINE)


@pytest.fixture(scope="module", autouse=True)
def _india_test_db():
    from sqlalchemy.orm import sessionmaker

    TestingSession = sessionmaker(bind=_TEST_ENGINE)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    old_upload_dir = settings.upload_dir
    settings.upload_dir = _TMP / "uploads"
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    yield
    app.dependency_overrides.clear()
    settings.upload_dir = old_upload_dir


@pytest.fixture(autouse=True)
def _clean_india_db():
    from sqlalchemy.orm import sessionmaker

    from app.models import AuditEvent, ComplianceCheck, Invoice, InvoiceChunk

    session = sessionmaker(bind=_TEST_ENGINE)()
    for model in (AuditEvent, ComplianceCheck, InvoiceChunk, Invoice):
        session.query(model).delete()
    session.commit()
    session.close()
    for f in (_TMP / "uploads").glob("*"):
        f.unlink(missing_ok=True)
    yield


@pytest.fixture()
def client():
    return TestClient(app)


def test_api_india_digital_sample_approved(client):
    r = client.post("/upload",
                    files={"file": ("sample-invoice-INV-2026-001.pdf",
                                    DIGITAL.read_bytes(), "application/pdf")},
                    data={"profile": "india"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["vendor"] == "Sample Traders Pvt. Ltd"
    assert d["invoice_number"] == "INV-2026-001"
    assert d["total"] == 70_800
    assert d["profile"] == "india"
    assert d["currency"] == "INR"
    assert d["gstin"] == SUPPLIER_GSTIN
    assert d["gstin_valid"] is True
    assert d["cgst_amount"] == 5_400
    assert d["sgst_amount"] == 5_400
    assert d["ocr_method"] == "digital-pdf-text"
    by_name = {c["name"]: c["status"] for c in d["checks"]}
    assert by_name["gstin_valid"] == "PASS"
    assert by_name["gst_maths"] == "PASS"
    assert by_name["hsn_present"] == "PASS"
    assert d["verdict"] == "APPROVED"
    assert d["risk_score"] == 0
    got = client.get(f"/invoices/{d['id']}").json()
    assert got["invoice_date"] == "17/11/2026"
    assert got["subtotal"] == 60_000
    assert got["hsn_codes"] == ["8471", "9401"]
    assert len(got["line_items"]) == 2


def test_api_india_scanned_sample_via_rapidocr(client):
    # Real OCR numbers on the rendered 200-DPI scan (measured 2026-11-18):
    # RapidOCR confidence 99.1, all header fields correct, both line
    # items with HSN after the glued-HSN fix. Thresholds below are
    # deliberately looser than the measured values so the test asserts
    # the behaviour, not one lucky run.
    r = client.post("/upload",
                    files={"file": ("scanned-invoice-INV-2026-001.pdf",
                                    SCANNED.read_bytes(), "application/pdf")},
                    data={"profile": "india"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["ocr_engine"] == "rapidocr"
    assert d["ocr_confidence"] is not None and d["ocr_confidence"] >= 90
    assert d["invoice_number"] == "INV-2026-001"
    assert d["gstin"] == SUPPLIER_GSTIN
    assert d["gstin_valid"] is True
    assert d["cgst_amount"] == 5_400
    assert d["sgst_amount"] == 5_400
    assert d["total"] == 70_800
    got = client.get(f"/invoices/{d['id']}").json()
    assert got["subtotal"] == 60_000
    assert got["hsn_codes"] == ["8471", "9401"]
    assert len(got["line_items"]) == 2
    assert {it["hsn"] for it in got["line_items"]} == {"8471", "9401"}
    assert d["verdict"] == "APPROVED"
    assert d["risk_score"] == 0


def test_api_unknown_profile_is_400(client):
    r = client.post("/upload",
                    files={"file": ("sample-invoice-INV-2026-001.pdf",
                                    DIGITAL.read_bytes(), "application/pdf")},
                    data={"profile": "mars"})
    assert r.status_code == 400


def test_api_patch_gstin_recomputes_validity(client):
    inv_id = client.post(
        "/upload",
        files={"file": ("sample-invoice-INV-2026-001.pdf",
                        DIGITAL.read_bytes(), "application/pdf")},
        data={"profile": "india"}).json()["id"]
    # Correct the GSTIN to a bad-checksum one: stored validity must follow.
    r = client.patch(f"/invoices/{inv_id}", json={"gstin": "29AAAAA0000A1ZZ"})
    assert r.status_code == 200, r.text
    got = client.get(f"/invoices/{inv_id}").json()
    assert got["gstin_valid"] is False
    assert {c["name"]: c["status"] for c in got["checks"]}["gstin_valid"] == "FAIL"
