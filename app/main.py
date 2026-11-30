"""FastAPI app. Invoice OCR+RAG MVP (generic demo, no client branding).

Run locally:
    uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
    then open http://127.0.0.1:8000

Endpoints:
  GET  /                        UI (static/index.html)
  GET  /health                  {status, gemini_configured, ocr_engine, rapidocr, poppler}
  POST /upload                  multipart PDF/JPG/PNG (+ optional expected_po_total)
  GET  /invoices                list, newest first (empty list = real empty state)
  GET  /invoices/{id}           invoice + chunks + checks + review status
  PATCH /invoices/{id}          human correction of extracted fields; recomputes checks, audit diff
  POST /invoices/{id}/review    approve / reject with reviewer + note
  DELETE /invoices/{id}         delete one invoice (rows + stored file)
  DELETE /invoices              reset: delete all invoices (rows + stored files)
  GET  /invoices/{id}/raw-text  raw OCR text (verify what was actually read)
  POST /invoices/{id}/ask       {question} -> RAG answer + citations
  GET  /invoices/{id}/audit     JSON audit trail download
  GET  /invoices/{id}/export.csv  line items as CSV
  GET  /export/invoices.csv     all invoices as CSV
"""
from __future__ import annotations

import csv
import io
import json
import shutil
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from . import chunking, compliance, extract, llm_extract, ocr, rag
from .profiles import PROFILES, get_profile
from .config import settings
from .database import get_db, init_db
from .models import AuditEvent, ComplianceCheck, Invoice, InvoiceChunk
from .schemas import AskRequest, CorrectionRequest, ReviewRequest

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Invoice OCR+RAG MVP", version="0.1.0")
settings.upload_dir.mkdir(parents=True, exist_ok=True)

ALLOWED = {".pdf": "pdf", ".jpg": "jpg", ".jpeg": "jpg", ".png": "png", ".txt": "txt"}

# Fields extract_fields() reports as missing when absent. po_number is
# deliberately in the list (it is reported) but compliance only scores
# CORE_FIELDS. see app/compliance.py.
REQUIRED_FIELDS = ["vendor", "invoice_number", "invoice_date", "po_number", "tin", "total"]


@app.on_event("startup")
def _startup() -> None:
    init_db()


def _fields_from_invoice(inv: Invoice) -> dict:
    """Rebuild the extract_fields()-shaped dict from a stored invoice row."""
    return {
        "vendor": inv.vendor, "invoice_number": inv.invoice_number,
        "invoice_date": inv.invoice_date, "due_date": inv.due_date,
        "po_number": inv.po_number, "tin": inv.tin, "currency": inv.currency,
        "subtotal": inv.subtotal, "vat_amount": inv.vat_amount, "total": inv.total,
        "line_items": inv.line_items or [],
        "bank_details": inv.bank_details,
        "cgst_amount": inv.cgst_amount, "sgst_amount": inv.sgst_amount,
        "igst_amount": inv.igst_amount, "gst_rate": inv.gst_rate,
        "gstin": inv.gstin, "gstin_valid": inv.gstin_valid,
        "buyer_gstin": inv.buyer_gstin, "place_of_supply": inv.place_of_supply,
        "hsn_codes": inv.hsn_codes or [],
        "profile": inv.profile or "generic",
        "missing_fields": [k for k in REQUIRED_FIELDS if not getattr(inv, k)],
        "ocr_confidence": inv.ocr_confidence,
        "low_confidence": bool(inv.ocr_confidence is not None and inv.ocr_confidence < 60),
    }


def _recompute_checks(db: Session, inv: Invoice) -> dict:
    """Re-run compliance for an invoice (after a correction) and replace
    its stored checks. Returns the run_checks() result."""
    existing = [r[0] for r in db.query(Invoice.invoice_number)
                .filter(Invoice.invoice_number.isnot(None), Invoice.id != inv.id).all()]
    comp = compliance.run_checks(_fields_from_invoice(inv),
                                 expected_po_total=inv.expected_po_total,
                                 existing_invoice_numbers=existing,
                                 profile=inv.profile or "generic")
    inv.risk_score = comp["risk_score"]
    inv.amount_at_risk = comp["amount_at_risk"]
    inv.verdict = comp["verdict"]
    inv.missing_fields = _fields_from_invoice(inv)["missing_fields"]
    db.query(ComplianceCheck).filter(ComplianceCheck.invoice_id == inv.id).delete()
    for c in comp["checks"]:
        db.add(ComplianceCheck(invoice_id=inv.id, name=c["name"], status=c["status"],
                               detail=c["detail"], amount=c.get("amount")))
    return comp


def _get_invoice_or_404(invoice_id: int, db: Session) -> Invoice:
    inv = db.query(Invoice).filter(Invoice.id == invoice_id).first()
    if not inv:
        raise HTTPException(404, "Invoice not found.")
    return inv


def _delete_invoice_rows(db: Session, inv: Invoice) -> None:
    """Delete an invoice and its dependent rows + stored file (best effort
    for the vector index, which may not exist without embeddings)."""
    db.query(InvoiceChunk).filter(InvoiceChunk.invoice_id == inv.id).delete()
    db.query(ComplianceCheck).filter(ComplianceCheck.invoice_id == inv.id).delete()
    db.query(AuditEvent).filter(AuditEvent.invoice_id == inv.id).delete()
    db.delete(inv)
    db.commit()
    if inv.stored_name:
        try:
            (settings.upload_dir / inv.stored_name).unlink(missing_ok=True)
        except OSError:
            pass
    try:
        rag.delete_invoice_index(inv.id)
    except Exception:  # noqa: BLE001. no embeddings configured is normal
        pass


def _csv_response(filename: str, header: list[str], rows: list[list]) -> Response:
    buf = io.StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(header)
    writer.writerows(rows)
    return Response(content=buf.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "gemini_configured": settings.has_gemini_key,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "ocr_engine": settings.ocr_engine,
        "rapidocr": ocr._rapidocr_available(),
        "poppler": bool(shutil.which("pdftoppm") or settings.poppler_path),
        "chroma_dir": settings.chroma_dir,
        "llm_second_pass_enabled": settings.llm_second_pass_enabled,
        "country_profile": settings.country_profile,
        "profiles": sorted(PROFILES),
    }


@app.post("/upload")
async def upload_invoice(
    request: Request,
    file: UploadFile = File(...),
    expected_po_total: float | None = Form(default=None),
    use_llm_second_pass: str | None = Form(default=None),
    profile: str | None = Form(default=None),
    db: Session = Depends(get_db),
):
    # Gemini second-pass toggle: form field first, then query param, then
    # the .env default (LLM_SECOND_PASS_ENABLED, off by default). A
    # per-upload "false" always turns it off for that upload.
    def _as_bool(v: str | None) -> bool | None:
        if v is None:
            return None
        return v.strip().lower() in ("1", "true", "yes", "on")

    llm_override = _as_bool(use_llm_second_pass)
    if llm_override is None:
        llm_override = _as_bool(request.query_params.get("use_llm_second_pass"))
    llm_enabled = (llm_override if llm_override is not None
                   else settings.llm_second_pass_enabled)
    # Country profile: form field first, then query param, then the
    # .env default (COUNTRY_PROFILE, india). An unknown value is a
    # 400. silently guessing a country's tax rules would be worse.
    _prof_raw = profile or request.query_params.get("profile")
    if _prof_raw is None:
        active_profile = settings.country_profile
    else:
        active_profile, _ = get_profile(_prof_raw)
        if _prof_raw.strip().lower() not in PROFILES:
            raise HTTPException(
                400, f"Unknown country profile {_prof_raw!r}. "
                     f"Use one of: {', '.join(sorted(PROFILES))}.")
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Unsupported file type {suffix!r}. Upload PDF, JPG or PNG.")
    # Save the real uploaded file. never substitute a sample.
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    stored = settings.upload_dir / stored_name
    stored.write_bytes(await file.read())

    # 1. OCR (real. digital text layer first, camera-scan OCR otherwise)
    try:
        result = ocr.process_file(stored)
    except RuntimeError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(500, f"OCR failed: {exc}")

    # 2. Extract fields from the actual OCR text (+ word boxes when OCR ran,
    #    so the line-item table is parsed by column position, not line order)
    word_pages = [p.words for p in result.pages if p.words]
    fields = extract.extract_fields(
        result.full_text,
        ocr_confidence=result.avg_confidence,
        word_pages=word_pages or None,
        profile=active_profile,
    )

    # 2b. Gemini second pass (toggle, default OFF): fills only the fields
    # regex missed, from the OCR text. Regex stays the anchor. the pass
    # can never invent a value, and any value that breaks the maths is
    # rejected (see app/llm_extract.py). Without a key it is a warning,
    # never a crash, and regex-only results are returned.
    llm_used, llm_filled, llm_warning = False, {}, None
    if llm_enabled:
        if not settings.has_gemini_key:
            llm_warning = ("LLM second pass requested but no GEMINI_API_KEY "
                           "configured. using regex extraction only.")
        else:
            try:
                llm_result = llm_extract.llm_second_pass(result.full_text, fields)
                llm_used = bool(llm_result["called"])
                llm_filled = llm_result["filled"]
                fields = llm_result["fields"]
                fields["missing_fields"] = [k for k in REQUIRED_FIELDS
                                            if not fields.get(k)]
                if llm_result["rejected"]:
                    llm_warning = ("LLM second pass rejected: " + "; ".join(
                        f"{k} ({v})" for k, v in llm_result["rejected"].items()))
            except Exception as exc:  # noqa: BLE001. regex result stands
                llm_warning = (f"LLM second pass failed ({exc}). "
                               "using regex extraction only.")

    # 3. Layout-aware chunks
    pages = [{"page": p.page, "text": p.text} for p in result.pages]
    chunks = chunking.chunk_pages(pages)

    # 4. Compliance (duplicate check against invoices already in the DB)
    existing = [r[0] for r in db.query(Invoice.invoice_number).filter(Invoice.invoice_number.isnot(None)).all()]
    comp = compliance.run_checks(fields, expected_po_total=expected_po_total,
                                 existing_invoice_numbers=existing,
                                 profile=active_profile)

    # 5. Persist invoice + chunks + checks + audit
    inv = Invoice(
        filename=file.filename or stored.name, file_type=ALLOWED[suffix],
        ocr_method=result.method, ocr_engine=result.engine or None,
        ocr_confidence=result.avg_confidence, stored_name=stored_name,
        raw_text=result.full_text,
        vendor=fields["vendor"], invoice_number=fields["invoice_number"],
        invoice_date=fields["invoice_date"], due_date=fields["due_date"],
        po_number=fields["po_number"], tin=fields["tin"], currency=fields["currency"],
        subtotal=fields["subtotal"], vat_amount=fields["vat_amount"], total=fields["total"],
        profile=active_profile,
        cgst_amount=fields.get("cgst_amount"), sgst_amount=fields.get("sgst_amount"),
        igst_amount=fields.get("igst_amount"), gst_rate=fields.get("gst_rate"),
        gstin=fields.get("gstin"), gstin_valid=fields.get("gstin_valid"),
        buyer_gstin=fields.get("buyer_gstin"),
        place_of_supply=fields.get("place_of_supply"),
        hsn_codes=fields.get("hsn_codes") or [],
        expected_po_total=expected_po_total, line_items=fields["line_items"],
        bank_details=fields["bank_details"], missing_fields=fields["missing_fields"],
        risk_score=comp["risk_score"], amount_at_risk=comp["amount_at_risk"], verdict=comp["verdict"],
    )
    db.add(inv)
    db.commit()
    db.refresh(inv)
    for c in chunks:
        db.add(InvoiceChunk(invoice_id=inv.id, chunk_id=f"inv-{inv.id}-{c['chunk_id']}",
                            section=c["section"], page=c["page"], text=c["text"]))
    for c in comp["checks"]:
        db.add(ComplianceCheck(invoice_id=inv.id, name=c["name"], status=c["status"],
                               detail=c["detail"], amount=c.get("amount")))
    db.add(AuditEvent(invoice_id=inv.id, event="uploaded",
                      detail=f"{file.filename} via {result.method}, engine={result.engine or 'text-layer'}, confidence={result.avg_confidence}"))
    db.add(AuditEvent(invoice_id=inv.id, event="ocr_done", detail=f"method={result.method}"))
    if llm_used:
        db.add(AuditEvent(invoice_id=inv.id, event="llm_second_pass",
                          detail=f"filled: {json.dumps(llm_filled, default=str)}"))
    db.add(AuditEvent(invoice_id=inv.id, event="checked",
                      detail=f"verdict={comp['verdict']} risk={comp['risk_score']}"))
    db.commit()

    # 6. Index chunks in Chroma (embeddings need a key or sentence-transformers;
    #    failure here does NOT block the upload. RAG falls back to BM25).
    indexed, index_warning = 0, None
    try:
        indexed = rag.index_chunks(inv.id, [
            {**c, "chunk_id": f"inv-{inv.id}-{c['chunk_id']}"} for c in chunks
        ])
    except Exception as exc:  # noqa: BLE001
        index_warning = f"Vector indexing skipped: {exc}. RAG will use BM25 fallback."

    return {
        "id": inv.id, "filename": inv.filename, "ocr_method": result.method,
        "ocr_engine": result.engine or None,
        "ocr_confidence": result.avg_confidence,
        "low_confidence": fields.get("low_confidence"),
        "vendor": inv.vendor, "invoice_number": inv.invoice_number,
        # The correction form is prefilled from this response, so every
        # editable field has to be here. Omitting one left the input blank
        # on a fresh upload and invited a "correction" that deleted a field
        # the extractor had actually found (invoice_date was the visible one).
        "invoice_date": inv.invoice_date, "due_date": inv.due_date,
        "po_number": inv.po_number, "tin": inv.tin,
        "subtotal": inv.subtotal, "vat_amount": inv.vat_amount,
        "total": inv.total, "currency": inv.currency,
        "missing_fields": inv.missing_fields, "risk_score": inv.risk_score,
        "amount_at_risk": inv.amount_at_risk, "verdict": inv.verdict,
        "profile": inv.profile,
        "cgst_amount": inv.cgst_amount, "sgst_amount": inv.sgst_amount,
        "igst_amount": inv.igst_amount, "gst_rate": inv.gst_rate,
        "gstin": inv.gstin, "gstin_valid": inv.gstin_valid,
        "buyer_gstin": inv.buyer_gstin, "place_of_supply": inv.place_of_supply,
        "hsn_codes": inv.hsn_codes or [],
        "review_status": inv.review_status,
        "checks": comp["checks"], "chunks_indexed": indexed,
        "index_warning": index_warning,
        "llm_second_pass_used": llm_used,
        "llm_filled_fields": sorted(llm_filled),
        "llm_warning": llm_warning,
    }


@app.get("/invoices")
def list_invoices(db: Session = Depends(get_db)):
    rows = db.query(Invoice).order_by(Invoice.id.desc()).all()
    return [{
        "id": r.id, "filename": r.filename, "vendor": r.vendor,
        "invoice_number": r.invoice_number, "total": r.total, "currency": r.currency,
        "verdict": r.verdict, "risk_score": r.risk_score,
        "profile": r.profile,
        "ocr_method": r.ocr_method, "ocr_engine": r.ocr_engine,
        "ocr_confidence": r.ocr_confidence, "review_status": r.review_status,
    } for r in rows]


@app.delete("/invoices")
def reset_all_invoices(db: Session = Depends(get_db)):
    """Reset: delete every invoice (rows + stored files)."""
    rows = db.query(Invoice).all()
    count = len(rows)
    for inv in rows:
        _delete_invoice_rows(db, inv)
    return {"deleted": count}


@app.get("/export/invoices.csv")
def export_all_invoices_csv(db: Session = Depends(get_db)):
    rows = db.query(Invoice).order_by(Invoice.id).all()
    return _csv_response(
        "invoices.csv",
        ["id", "filename", "vendor", "invoice_number", "invoice_date", "po_number",
         "tin", "currency", "subtotal", "vat_amount", "total", "verdict",
         "risk_score", "review_status", "ocr_engine", "profile",
         "cgst_amount", "sgst_amount", "igst_amount", "gst_rate", "gstin"],
        [[r.id, r.filename, r.vendor, r.invoice_number, r.invoice_date, r.po_number,
          r.tin, r.currency, r.subtotal, r.vat_amount, r.total, r.verdict,
          r.risk_score, r.review_status, r.ocr_engine, r.profile,
          r.cgst_amount, r.sgst_amount, r.igst_amount, r.gst_rate, r.gstin]
         for r in rows])


@app.get("/invoices/{invoice_id}")
def get_invoice(invoice_id: int, db: Session = Depends(get_db)):
    inv = _get_invoice_or_404(invoice_id, db)
    chunks = db.query(InvoiceChunk).filter(InvoiceChunk.invoice_id == invoice_id).all()
    checks = db.query(ComplianceCheck).filter(ComplianceCheck.invoice_id == invoice_id).all()
    return {
        "id": inv.id, "filename": inv.filename, "file_type": inv.file_type,
        "ocr_method": inv.ocr_method, "ocr_engine": inv.ocr_engine,
        "ocr_confidence": inv.ocr_confidence,
        "vendor": inv.vendor, "invoice_number": inv.invoice_number,
        "invoice_date": inv.invoice_date, "due_date": inv.due_date,
        "po_number": inv.po_number, "tin": inv.tin, "currency": inv.currency,
        "subtotal": inv.subtotal, "vat_amount": inv.vat_amount, "total": inv.total,
        "profile": inv.profile,
        "cgst_amount": inv.cgst_amount, "sgst_amount": inv.sgst_amount,
        "igst_amount": inv.igst_amount, "gst_rate": inv.gst_rate,
        "gstin": inv.gstin, "gstin_valid": inv.gstin_valid,
        "buyer_gstin": inv.buyer_gstin, "place_of_supply": inv.place_of_supply,
        "hsn_codes": inv.hsn_codes or [],
        "expected_po_total": inv.expected_po_total, "line_items": inv.line_items or [],
        "bank_details": inv.bank_details, "missing_fields": inv.missing_fields or [],
        "risk_score": inv.risk_score, "amount_at_risk": inv.amount_at_risk,
        "verdict": inv.verdict,
        "review_status": inv.review_status, "reviewer": inv.reviewer,
        "review_note": inv.review_note,
        "chunks": [{"chunk_id": c.chunk_id, "section": c.section, "page": c.page, "text": c.text} for c in chunks],
        "checks": [{"name": c.name, "status": c.status, "detail": c.detail, "amount": c.amount} for c in checks],
    }


@app.patch("/invoices/{invoice_id}")
def correct_invoice(invoice_id: int, body: CorrectionRequest, db: Session = Depends(get_db)):
    """Human correction: change extracted fields, recompute compliance from
    the corrected values, and record the diff in the audit trail. A prior
    approval is reset to pending. the corrected invoice needs re-review."""
    inv = _get_invoice_or_404(invoice_id, db)
    updates = body.model_dump(exclude_unset=True)
    if not updates:
        raise HTTPException(400, "No fields supplied to correct.")
    if "line_items" in updates and not isinstance(updates["line_items"], list):
        raise HTTPException(400, "line_items must be a list of {description, qty, unit_price, amount}.")
    diff: dict[str, list] = {}
    for key, new in updates.items():
        old = getattr(inv, key, None)
        if old != new:
            diff[key] = [old, new]
            setattr(inv, key, new)
    if not diff:
        return {"id": inv.id, "changed": {}, "verdict": inv.verdict,
                "risk_score": inv.risk_score, "review_status": inv.review_status}
    if "gstin" in diff:
        # Stored validity must follow the corrected GSTIN (format only).
        from .profiles import validate_gstin as _validate_gstin
        inv.gstin_valid = (_validate_gstin(inv.gstin)[0] if inv.gstin else None)
        if inv.gstin:
            inv.tin = inv.gstin
    comp = _recompute_checks(db, inv)
    was_reviewed = inv.review_status != "pending"
    inv.review_status = "pending"
    inv.reviewer = None
    inv.review_note = None
    db.add(AuditEvent(invoice_id=inv.id, event="corrected",
                      detail=f"fields changed: {json.dumps(diff, default=str)}; "
                             f"recomputed verdict={comp['verdict']} risk={comp['risk_score']}"
                             + ("; prior review reset to pending" if was_reviewed else "")))
    db.commit()
    db.refresh(inv)
    return {"id": inv.id, "changed": diff, "verdict": inv.verdict,
            "risk_score": inv.risk_score, "amount_at_risk": inv.amount_at_risk,
            "review_status": inv.review_status, "checks": comp["checks"]}


@app.post("/invoices/{invoice_id}/review")
def review_invoice(invoice_id: int, body: ReviewRequest, db: Session = Depends(get_db)):
    inv = _get_invoice_or_404(invoice_id, db)
    inv.review_status = body.status
    inv.reviewer = body.reviewer
    inv.review_note = body.note or None
    db.add(AuditEvent(invoice_id=inv.id, event="reviewed",
                      detail=f"{body.status} by {body.reviewer}" + (f": {body.note}" if body.note else "")))
    db.commit()
    db.refresh(inv)
    return {"id": inv.id, "review_status": inv.review_status,
            "reviewer": inv.reviewer, "review_note": inv.review_note}


@app.delete("/invoices/{invoice_id}")
def delete_invoice(invoice_id: int, db: Session = Depends(get_db)):
    inv = _get_invoice_or_404(invoice_id, db)
    _delete_invoice_rows(db, inv)
    return {"deleted": invoice_id}


@app.get("/invoices/{invoice_id}/export.csv")
def export_line_items_csv(invoice_id: int, db: Session = Depends(get_db)):
    inv = _get_invoice_or_404(invoice_id, db)
    items = inv.line_items or []
    return _csv_response(
        f"invoice-{invoice_id}-line-items.csv",
        ["invoice_id", "invoice_number", "vendor", "description", "hsn", "qty",
         "unit_price", "amount", "amount_uncertain"],
        [[inv.id, inv.invoice_number, inv.vendor, it.get("description"),
          it.get("hsn"), it.get("qty"), it.get("unit_price"), it.get("amount"),
          bool(it.get("amount_uncertain"))] for it in items])


@app.get("/invoices/{invoice_id}/raw-text")
def raw_text(invoice_id: int, db: Session = Depends(get_db)):
    inv = _get_invoice_or_404(invoice_id, db)
    return {"invoice_id": inv.id, "ocr_method": inv.ocr_method,
            "ocr_engine": inv.ocr_engine,
            "ocr_confidence": inv.ocr_confidence, "raw_text": inv.raw_text}


@app.post("/invoices/{invoice_id}/ask")
def ask(invoice_id: int, body: AskRequest, db: Session = Depends(get_db)):
    inv = _get_invoice_or_404(invoice_id, db)
    chunks = db.query(InvoiceChunk).filter(InvoiceChunk.invoice_id == invoice_id).all()
    chunk_dicts = [{"chunk_id": c.chunk_id, "section": c.section, "page": c.page, "text": c.text} for c in chunks]
    result = rag.ask_question(invoice_id, body.question, chunk_dicts)
    db.add(AuditEvent(invoice_id=invoice_id, event="asked", detail=body.question[:300]))
    db.commit()
    return result


@app.get("/invoices/{invoice_id}/audit")
def audit(invoice_id: int, db: Session = Depends(get_db)):
    inv = _get_invoice_or_404(invoice_id, db)
    events = db.query(AuditEvent).filter(AuditEvent.invoice_id == invoice_id).order_by(AuditEvent.id).all()
    payload = {
        "invoice_id": inv.id, "filename": inv.filename, "ocr_method": inv.ocr_method,
        "ocr_engine": inv.ocr_engine,
        "ocr_confidence": inv.ocr_confidence, "vendor": inv.vendor,
        "invoice_number": inv.invoice_number, "total": inv.total,
        "verdict": inv.verdict, "risk_score": inv.risk_score,
        "amount_at_risk": inv.amount_at_risk,
        "review_status": inv.review_status, "reviewer": inv.reviewer,
        "review_note": inv.review_note,
        "events": [{"event": e.event, "detail": e.detail, "at": str(e.created_at)} for e in events],
    }
    return JSONResponse(payload, headers={
        "Content-Disposition": f'attachment; filename="invoice-{invoice_id}-audit.json"'})


# UI last: serves app/static/index.html at / and static assets under /static
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        return FileResponse(str(STATIC_DIR / "index.html"))
