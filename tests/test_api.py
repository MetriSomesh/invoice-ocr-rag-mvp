"""End-to-end API tests. TestClient, real upload path, no Gemini key.

Runs against a throwaway SQLite file + throwaway upload dir. The app's
get_db dependency is overridden with a session bound to that file, so the
tests work regardless of import order and never touch the project's real
database. No OCR model is needed here: the digital sample
uses the PyMuPDF text layer, and RAG indexing degrades to the BM25 fallback
because no embedding model is configured (sentence-transformers is not
installed in the test env). the upload still succeeds, with an
index_warning.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="invoice-ocr-rag-test-"))
atexit.register(lambda: shutil.rmtree(_TMP, ignore_errors=True))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.pop("GEMINI_API_KEY", None)

from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "sample-invoice-INV-2026-001.pdf"

# Throwaway engine, created once at import so the clean fixture can use it.
from sqlalchemy import create_engine as _create_engine  # noqa: E402

import app.models as _models  # noqa: E402,F401  (registers tables on Base)

_TEST_ENGINE = _create_engine(
    f"sqlite:///{_TMP / 'test.db'}", connect_args={"check_same_thread": False})
Base.metadata.create_all(bind=_TEST_ENGINE)


@pytest.fixture(scope="module", autouse=True)
def _test_db():
    """Bind the app to a throwaway DB + upload dir for the whole module."""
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
def _clean_db():
    """Empty every table before each test. uploads of the same sample
    invoice would otherwise trip the duplicate check in later tests."""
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
    # No `with` block: the context manager would run the startup event and
    # create the project's real database file. The fixture above already
    # created the throwaway tables.
    return TestClient(app)


def _upload(client, expected_po_total=None):
    files = {"file": ("sample-invoice-INV-2026-001.pdf", SAMPLE.read_bytes(), "application/pdf")}
    data = {}
    if expected_po_total is not None:
        data["expected_po_total"] = str(expected_po_total)
    return client.post("/upload", files=files, data=data)


def test_health_reports_ocr_engine(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "ocr_engine" in r.json()
    assert r.json()["gemini_configured"] is False
    assert r.json()["country_profile"] == "india"
    assert set(r.json()["profiles"]) == {"india", "nigeria", "generic"}


def test_e2e_upload_digital_sample_is_approved(client):
    r = _upload(client)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["vendor"] == "Sample Traders Pvt. Ltd"
    assert d["invoice_number"] == "INV-2026-001"
    assert d["total"] == 70_800
    assert d["profile"] == "india"
    assert d["currency"] == "INR"
    assert d["gstin"] == "29AAAAA0000A1ZY"
    assert d["gstin_valid"] is True
    assert d["cgst_amount"] == 5_400
    assert d["sgst_amount"] == 5_400
    assert d["igst_amount"] == 0.0
    assert d["gst_rate"] == 18.0
    assert d["ocr_method"] == "digital-pdf-text"
    # No PO total supplied and no due date printed: INFO, not WARN. # the clean sample is APPROVED with risk 0.
    by_name = {c["name"]: c["status"] for c in d["checks"]}
    assert by_name["po_variance"] == "INFO"
    assert by_name["due_date_valid"] == "INFO"
    assert by_name["maths_subtotal_vat_equals_total"] == "PASS"
    assert by_name["line_item_sum_matches_subtotal"] == "PASS"
    assert d["verdict"] == "APPROVED"
    assert d["risk_score"] == 0
    assert d["review_status"] == "pending"

    # The stored invoice carries the same fields + review status.
    got = client.get(f"/invoices/{d['id']}")
    assert got.status_code == 200
    assert got.json()["invoice_number"] == "INV-2026-001"
    assert got.json()["hsn_codes"] == ["8471", "9401"]
    assert got.json()["review_status"] == "pending"
    assert len(got.json()["line_items"]) == 2


def test_upload_response_prefills_every_editable_field(client):
    """The correction form is prefilled from the /upload response.

    A field the extractor found but the response omitted left the input
    blank, so saving the form "corrected" the invoice by deleting it.
    invoice_date, subtotal and vat_amount were all missing this way.
    Every field the correction form edits must come back on upload.
    """
    d = _upload(client).json()
    detail = client.get(f"/invoices/{d['id']}").json()
    for field in ("invoice_date", "due_date", "po_number", "tin",
                  "subtotal", "vat_amount", "total", "vendor",
                  "invoice_number", "gstin", "cgst_amount", "sgst_amount",
                  "igst_amount"):
        assert field in d, f"/upload response omits {field!r}"
        assert d[field] == detail[field], f"{field!r} differs between upload and detail"
    assert d["invoice_date"] == "17/11/2026"
    assert d["subtotal"] == 60_000
    assert d["vat_amount"] == 10_800

    # A second upload of the same invoice is a duplicate, not a pass.
    dup = _upload(client)
    assert dup.json()["verdict"] in ("REVIEW", "HOLD")
    assert {c["name"]: c["status"] for c in dup.json()["checks"]}["duplicate_invoice"] == "FAIL"


def test_e2e_upload_with_matching_and_mismatching_po(client):
    ok = _upload(client, expected_po_total=70_800)
    assert ok.json()["verdict"] == "APPROVED"
    assert {c["name"]: c["status"] for c in ok.json()["checks"]}["po_variance"] == "PASS"
    bad = _upload(client, expected_po_total=1_000_000)
    assert bad.json()["verdict"] == "HOLD"
    assert {c["name"]: c["status"] for c in bad.json()["checks"]}["po_variance"] == "FAIL"


def test_patch_correction_recomputes_checks_and_audits_diff(client):
    inv_id = _upload(client).json()["id"]
    # Break the total: maths must FAIL and the verdict must become HOLD.
    r = client.patch(f"/invoices/{inv_id}", json={"total": 1_000_000})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["changed"]["total"] == [70_800, 1_000_000]
    assert d["verdict"] == "HOLD"
    assert d["risk_score"] >= 25
    assert d["review_status"] == "pending"
    # The audit trail records the diff.
    audit = client.get(f"/invoices/{inv_id}/audit").json()
    corrected = [e for e in audit["events"] if e["event"] == "corrected"]
    assert len(corrected) == 1
    assert "1000000" in corrected[0]["detail"]
    # Fix it back: APPROVED again.
    r2 = client.patch(f"/invoices/{inv_id}", json={"total": 70_800})
    assert r2.json()["verdict"] == "APPROVED"
    assert r2.json()["risk_score"] == 0
    # Empty correction is rejected, unknown invoice is 404.
    assert client.patch(f"/invoices/{inv_id}", json={}).status_code == 400
    assert client.patch("/invoices/999999", json={"total": 1}).status_code == 404


def test_correction_resets_prior_approval(client):
    inv_id = _upload(client).json()["id"]
    ok = client.post(f"/invoices/{inv_id}/review",
                     json={"status": "approved", "reviewer": "tester", "note": "checked"})
    assert ok.json()["review_status"] == "approved"
    patched = client.patch(f"/invoices/{inv_id}", json={"vendor": "Sample Traders Pvt. Ltd"})
    # No actual change (same value). review is NOT reset.
    assert patched.json()["review_status"] == "approved"
    patched2 = client.patch(f"/invoices/{inv_id}", json={"vendor": "Sample Vendor Ltd"})
    assert patched2.json()["review_status"] == "pending"


def test_approve_and_reject(client):
    inv_id = _upload(client).json()["id"]
    ok = client.post(f"/invoices/{inv_id}/review",
                     json={"status": "approved", "reviewer": "ada", "note": "ok"})
    assert ok.status_code == 200
    assert ok.json()["review_status"] == "approved"
    assert ok.json()["reviewer"] == "ada"
    assert ok.json()["review_note"] == "ok"
    rej = client.post(f"/invoices/{inv_id}/review",
                      json={"status": "rejected", "reviewer": "ada", "note": "wrong vendor"})
    assert rej.json()["review_status"] == "rejected"
    # Invalid status and missing reviewer are rejected by validation.
    assert client.post(f"/invoices/{inv_id}/review",
                       json={"status": "maybe", "reviewer": "ada"}).status_code == 422
    assert client.post(f"/invoices/{inv_id}/review",
                       json={"status": "approved", "reviewer": ""}).status_code == 422


def test_csv_exports(client):
    inv_id = _upload(client).json()["id"]
    r = client.get(f"/invoices/{inv_id}/export.csv")
    assert r.status_code == 200
    assert "text/csv" in r.headers["content-type"]
    assert "invoice_id,invoice_number,vendor,description,hsn,qty,unit_price,amount" in r.text
    assert "Laptop computer" in r.text
    assert "Office chair" in r.text
    assert "8471" in r.text
    assert "50000" in r.text.replace(",", "")

    all_csv = client.get("/export/invoices.csv")
    assert all_csv.status_code == 200
    assert "id,filename,vendor,invoice_number" in all_csv.text
    assert "INV-2026-001" in all_csv.text
    assert "Sample Traders Pvt. Ltd" in all_csv.text
    assert client.get("/invoices/999999/export.csv").status_code == 404


def test_delete_invoice_and_reset(client):
    first = _upload(client).json()["id"]
    second = _upload(client).json()["id"]
    assert len(client.get("/invoices").json()) == 2
    r = client.delete(f"/invoices/{first}")
    assert r.status_code == 200
    assert r.json() == {"deleted": first}
    assert client.get(f"/invoices/{first}").status_code == 404
    assert client.delete("/invoices/999999").status_code == 404
    assert len(client.get("/invoices").json()) == 1
    reset = client.delete("/invoices")
    assert reset.json() == {"deleted": 1}
    assert client.get("/invoices").json() == []
    # The stored upload files are removed with the invoices.
    assert not list((_TMP / "uploads").glob("*"))


def test_ask_uses_extractive_fallback_without_key(client):
    inv_id = _upload(client).json()["id"]
    r = client.post(f"/invoices/{inv_id}/ask", json={"question": "What is the total amount?"})
    assert r.status_code == 200
    assert r.json()["is_fallback"] is True
    assert "70,800" in r.json()["answer"]
