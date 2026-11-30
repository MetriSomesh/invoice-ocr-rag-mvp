"""Gemini second-pass tests. mocked LLM only, no key, no network.

The live Gemini path is deliberately untested here (no key in this VM
by design). These tests prove the toggle, the guardrails and the audit
trail with an injected client / monkeypatched llm_second_pass.
"""
import atexit
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="invoice-llm-test-"))
atexit.register(lambda: shutil.rmtree(_TMP, ignore_errors=True))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.pop("GEMINI_API_KEY", None)

from app import llm_extract  # noqa: E402
from app.config import settings  # noqa: E402

# Receipt text where regex finds subtotal + total but no VAT label the
# old patterns cover: the VAT only appears in the GST-summary table
# row, which regex now also covers. so use a text where the VAT is
# printed as "GST @6% included in total" is NOT present either: the
# summary row is deliberately garbled, leaving VAT genuinely missing.
RECEIPT_NO_VAT = """Sample Vendor Ltd
TAX INVOICE
Invoice No: INV-3001
Date: 10/11/2026
Tax ID (TIN): 12345678-0001
Subtotal: 100.00
Total: 107.50
GST SUMMARY
SR 6 100.00 7.50
"""


def _fields(**over):
    base = {"vendor": "Sample Vendor Ltd", "invoice_number": "INV-3001",
            "invoice_date": "10/11/2026", "due_date": None, "po_number": None,
            "tin": "12345678-0001", "currency": "MYR", "subtotal": 100.00,
            "vat_amount": None, "total": 107.50, "line_items": [],
            "bank_details": None, "missing_fields": ["vat_amount"]}
    base.update(over)
    return base


def _client_returning(payload):
    def call(prompt):
        return json.dumps(payload)
    return call


def test_llm_fills_a_missing_vat_from_the_text():
    out = llm_extract.llm_second_pass(
        RECEIPT_NO_VAT, _fields(),
        client=_client_returning({"vat_amount": 7.50}))
    assert out["called"] is True
    assert out["filled"] == {"vat_amount": 7.50}
    assert out["fields"]["vat_amount"] == 7.50


def test_llm_value_not_printed_in_the_text_is_rejected():
    out = llm_extract.llm_second_pass(
        RECEIPT_NO_VAT, _fields(),
        client=_client_returning({"vat_amount": 999.99}))
    assert out["filled"] == {}
    assert "vat_amount" in out["rejected"]
    assert out["fields"]["vat_amount"] is None


def test_llm_value_that_breaks_the_maths_is_rejected():
    out = llm_extract.llm_second_pass(
        RECEIPT_NO_VAT, _fields(),
        client=_client_returning({"vat_amount": 50.00}))
    # 50.00 is printed nowhere, so it is rejected on that ground first;
    # a value that IS printed but breaks the maths is rejected too:
    text = RECEIPT_NO_VAT + "Discount: 50.00\n"
    out2 = llm_extract.llm_second_pass(
        text, _fields(), client=_client_returning({"vat_amount": 50.00}))
    assert out2["filled"] == {}
    assert out2["fields"]["vat_amount"] is None


def test_llm_replacement_only_when_it_fixes_the_maths():
    # Regex VAT is wrong (20.00) and breaks subtotal + VAT == total;
    # the LLM's 7.50 is printed in the text and fixes it.
    text = RECEIPT_NO_VAT + "Wrong VAT line: 20.00\n"
    fields = _fields(vat_amount=20.00, missing_fields=[])
    out = llm_extract.llm_second_pass(
        text, fields, client=_client_returning({"vat_amount": 7.50}))
    assert out["filled"] == {"vat_amount": 7.50}
    assert out["fields"]["vat_amount"] == 7.50
    # When the maths already reconciles, a different LLM value is NOT used.
    fields_ok = _fields(vat_amount=7.50, missing_fields=[])
    out2 = llm_extract.llm_second_pass(
        RECEIPT_NO_VAT, fields_ok,
        client=_client_returning({"vat_amount": 7.60}))
    assert out2["filled"] == {}
    assert out2["fields"]["vat_amount"] == 7.50


def test_llm_not_called_when_nothing_is_missing():
    calls = []

    def client(prompt):
        calls.append(prompt)
        raise AssertionError("LLM must not be called")

    out = llm_extract.llm_second_pass(RECEIPT_NO_VAT, _fields(vat_amount=7.50, missing_fields=[]),
                                      client=client)
    assert out["called"] is False
    assert calls == []


def test_llm_reply_must_be_strict_json():
    with pytest.raises(Exception):
        llm_extract.llm_second_pass(
            RECEIPT_NO_VAT, _fields(), client=lambda p: "not json at all")


def test_llm_needs_a_key_when_no_client_is_injected(monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        llm_extract.llm_second_pass(RECEIPT_NO_VAT, _fields())


# --- API toggle tests (TestClient, throwaway DB, mocked llm_second_pass) ---

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine as _create_engine  # noqa: E402

from app.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
import app.models as _models  # noqa: E402,F401

_TEST_ENGINE = _create_engine(
    f"sqlite:///{_TMP / 'llm-test.db'}", connect_args={"check_same_thread": False})
Base.metadata.create_all(bind=_TEST_ENGINE)


@pytest.fixture(scope="module", autouse=True)
def _test_db():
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
    # Stub chunk indexing for these tests: a fake GEMINI_API_KEY here
    # would otherwise force the gRPC embeddings client, which this VM's
    # egress proxy blocks (~60s stall per upload, then a caught error).
    # These tests are about the LLM toggle, not embeddings. indexing is
    # covered by test_api.py's no-key uploads, which use the local path.
    import app.rag as _rag
    _real_index_chunks = _rag.index_chunks
    _rag.index_chunks = lambda invoice_id, chunks: len(chunks)  # noqa: E731
    yield
    _rag.index_chunks = _real_index_chunks
    app.dependency_overrides.clear()
    settings.upload_dir = old_upload_dir


@pytest.fixture(autouse=True)
def _clean_db():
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


# API upload text: the VAT is printed only as "Tax: 7.50". a phrasing
# no regex pattern covers. so regex genuinely leaves vat_amount None
# and the second pass has something to fill.
API_RECEIPT_NO_VAT = """Sample Vendor Ltd
TAX INVOICE
Invoice No: INV-3001
Date: 10/11/2026
Tax ID (TIN): 12345678-0001
Subtotal: 100.00
Tax: 7.50
Total: 107.50
"""


def _upload_txt(client, use_llm=None, query=False):
    files = {"file": ("receipt.txt", API_RECEIPT_NO_VAT.encode(), "text/plain")}
    data = {}
    url = "/upload"
    if use_llm is not None:
        if query:
            url += f"?use_llm_second_pass={use_llm}"
        else:
            data["use_llm_second_pass"] = use_llm
    return client.post(url, files=files, data=data)


def _fake_llm(result):
    """A fake llm_second_pass that fills VAT 7.50 from the text."""
    def fake(ocr_text, regex_fields):
        fields, filled, rejected = llm_extract.apply_llm_second_pass(
            regex_fields, {"vat_amount": 7.50}, ocr_text)
        return {"fields": fields, "filled": filled, "rejected": rejected,
                "called": True, "llm_raw": {"vat_amount": 7.50}}
    return fake


def test_toggle_off_by_default_makes_no_llm_call(client, monkeypatch):
    monkeypatch.setattr("app.main.llm_extract.llm_second_pass",
                        _fake_llm(None))
    # No key and no toggle: regex only, VAT stays None, no warning
    # about a key is needed because nothing was requested.
    r = _upload_txt(client)
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["llm_second_pass_used"] is False
    assert d["llm_filled_fields"] == []
    assert d["llm_warning"] is None


def test_toggle_on_without_key_falls_back_with_warning(client, monkeypatch):
    calls = []

    def _must_not_be_called(*a, **k):
        calls.append(1)
        raise AssertionError("LLM must not be called without a key")

    monkeypatch.setattr("app.main.llm_extract.llm_second_pass", _must_not_be_called)
    monkeypatch.setattr(settings, "gemini_api_key", "")
    r = _upload_txt(client, use_llm="true")
    assert r.status_code == 200, r.text
    d = r.json()
    assert calls == []
    assert d["llm_second_pass_used"] is False
    assert d["llm_warning"] and "GEMINI_API_KEY" in d["llm_warning"]


def test_toggle_on_with_key_fills_vat_and_audits_it(client, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr("app.main.llm_extract.llm_second_pass", _fake_llm(None))
    r = _upload_txt(client, use_llm="true")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["llm_second_pass_used"] is True
    assert d["llm_filled_fields"] == ["vat_amount"]
    # The stored invoice carries the filled VAT, and the audit trail
    # records the llm_second_pass event with the diff.
    got = client.get(f"/invoices/{d['id']}").json()
    assert got["vat_amount"] == 7.50
    audit = client.get(f"/invoices/{d['id']}/audit").json()
    events = [e for e in audit["events"] if e["event"] == "llm_second_pass"]
    assert len(events) == 1
    assert "7.5" in events[0]["detail"]


def test_toggle_on_via_query_param(client, monkeypatch):
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr("app.main.llm_extract.llm_second_pass", _fake_llm(None))
    r = _upload_txt(client, use_llm="true", query=True)
    assert r.status_code == 200, r.text
    assert r.json()["llm_second_pass_used"] is True
    assert r.json()["llm_filled_fields"] == ["vat_amount"]


def test_toggle_off_explicitly_overrides(monkeypatch, client):
    # Even with a key configured, an explicit "false" means no LLM call.
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_second_pass_enabled", True)
    calls = []
    monkeypatch.setattr("app.main.llm_extract.llm_second_pass",
                        lambda *a, **k: calls.append(1))
    r = _upload_txt(client, use_llm="false")
    assert r.status_code == 200, r.text
    assert calls == []
    assert r.json()["llm_second_pass_used"] is False


def test_health_reports_llm_toggle(client):
    d = client.get("/health").json()
    assert "llm_second_pass_enabled" in d
    assert d["llm_second_pass_enabled"] is False
