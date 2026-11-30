"""SQLAlchemy models. Nothing here is seeded with fake invoices. an empty database is a real empty state (the UI shows 'No invoices yet').
"""
from sqlalchemy import JSON, Boolean, Column, DateTime, Float, Integer, String, Text, func

from .database import Base


class Invoice(Base):
    __tablename__ = "invoices"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(512), nullable=False)
    file_type = Column(String(32), nullable=False)  # pdf / jpg / png
    ocr_method = Column(String(64), nullable=False, default="unknown")
    # e.g. "digital-pdf-text" or "camera-scan-ocr"
    ocr_engine = Column(String(64), nullable=True)  # "rapidocr" / None (text layer)
    ocr_confidence = Column(Float, nullable=True)  # 0-100, mean word confidence
    raw_text = Column(Text, nullable=False, default="")
    # Where the uploaded file was stored on disk (uuid name in uploads/);
    # the original filename is in `filename`. Needed so delete can remove it.
    stored_name = Column(String(512), nullable=True)
    # Human review: pending until a reviewer approves / rejects. A field
    # correction resets this to pending (the old approval no longer applies).
    review_status = Column(String(32), nullable=False, default="pending")
    reviewer = Column(String(256), nullable=True)
    review_note = Column(Text, nullable=True)

    # Country profile used for this invoice's tax rules (india /
    # nigeria / generic). Default india; see app/profiles.py.
    profile = Column(String(32), nullable=True, default="india")

    # Extracted fields (None = not found in the OCR text. never invented)
    vendor = Column(String(512), nullable=True)
    invoice_number = Column(String(128), nullable=True, index=True)
    invoice_date = Column(String(32), nullable=True)
    due_date = Column(String(32), nullable=True)
    po_number = Column(String(128), nullable=True)
    tin = Column(String(64), nullable=True)
    currency = Column(String(16), nullable=True)
    subtotal = Column(Float, nullable=True)
    vat_amount = Column(Float, nullable=True)
    total = Column(Float, nullable=True)
    # Indian GST split (None when the document has no split; vat_amount
    # is always the TOTAL tax). gstin_valid is format-only. a valid
    # format does not mean the GSTIN is registered.
    cgst_amount = Column(Float, nullable=True)
    sgst_amount = Column(Float, nullable=True)
    igst_amount = Column(Float, nullable=True)
    gst_rate = Column(Float, nullable=True)
    gstin = Column(String(32), nullable=True)
    gstin_valid = Column(Boolean, nullable=True)
    buyer_gstin = Column(String(32), nullable=True)
    place_of_supply = Column(String(128), nullable=True)
    hsn_codes = Column(JSON, nullable=True)
    expected_po_total = Column(Float, nullable=True)
    line_items = Column(JSON, nullable=True)  # list of {description, qty, unit_price, amount}
    bank_details = Column(Text, nullable=True)
    missing_fields = Column(JSON, nullable=True)

    risk_score = Column(Integer, nullable=True)  # 0-100
    amount_at_risk = Column(Float, nullable=True)
    verdict = Column(String(32), nullable=True)  # APPROVED / REVIEW / HOLD

    created_at = Column(DateTime(timezone=True), server_default=func.now())


class InvoiceChunk(Base):
    __tablename__ = "invoice_chunks"

    id = Column(Integer, primary_key=True, index=True)
    invoice_id = Column(Integer, nullable=False, index=True)
    chunk_id = Column(String(128), nullable=False, index=True)  # e.g. inv-12-totals-0
    section = Column(String(64), nullable=False)  # header / line_items / totals / tax / bank / terms
    page = Column(Integer, nullable=False, default=1)
    text = Column(Text, nullable=False)


class ComplianceCheck(Base):
    __tablename__ = "compliance_checks"

    id = Column(Integer, primary_key=True, index=True)
    invoice_id = Column(Integer, nullable=False, index=True)
    name = Column(String(128), nullable=False)
    status = Column(String(16), nullable=False)  # PASS / FAIL / WARN / INFO
    detail = Column(Text, nullable=False, default="")
    amount = Column(Float, nullable=True)


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id = Column(Integer, primary_key=True, index=True)
    invoice_id = Column(Integer, nullable=False, index=True)
    event = Column(String(128), nullable=False)  # uploaded / ocr_done / extracted / checked / asked
    detail = Column(Text, nullable=False, default="")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
