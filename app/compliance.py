"""7 compliance checks, computed only from extracted values.

No check ever invents a value: a missing field is WARN/FAIL with the
reason in `detail`. A check that could not run because there was nothing
to check (no PO supplied, no due date printed) is INFO: it is shown to the
user but does not move the risk score or the verdict. Otherwise every
receipt without a purchase order would read REVIEW, and APPROVED would
mean "you filled in the form", not "the document passed".

Risk is a weighted sum of failed checks (0-100).
Verdict: HOLD if any blocker FAILs, REVIEW if any WARN, else APPROVED.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from .profiles import KNOWN_GST_RATES, LEGACY_GST_RATES, validate_gstin

# (name, weight towards risk score, is_blocker)
CHECKS = [
    ("maths_subtotal_vat_equals_total", 25, True),
    ("line_item_sum_matches_subtotal", 15, False),
    ("tin_vat_present", 20, True),
    # India-only checks (added to the run only when profile == "india"):
    ("gstin_valid", 20, True),
    ("gst_maths", 25, True),
    ("gst_rate_consistent", 5, False),
    ("hsn_present", 5, False),
    ("po_variance", 20, True),
    ("duplicate_invoice", 10, False),
    ("completeness", 5, False),
    ("due_date_valid", 5, False),
]

# Fields whose absence actually makes an invoice incomplete. `po_number` is
# deliberately absent: many receipts, utility bills and simplified tax
# invoices carry no PO, so its absence is reported (in missing_fields) but
# is not a finding.
CORE_FIELDS = ("vendor", "invoice_number", "invoice_date", "tin", "total")


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%d/%m/%y"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            continue
    return None


def run_checks(fields: dict[str, Any], expected_po_total: float | None = None,
               existing_invoice_numbers: list[str] | None = None,
               profile: str = "generic") -> dict[str, Any]:
    """fields = extract_fields() output. Returns {checks, risk_score, amount_at_risk, verdict}.

    `profile` selects country-specific checks: "india" adds GSTIN
    validity, CGST+SGST / IGST maths, rate consistency and HSN
    presence. "nigeria" and "generic" run only the shared 7 checks,
    so existing callers (and the SROIE stress test) are unaffected
    unless they opt into the India profile.
    """
    checks: list[dict[str, Any]] = []

    def add(name: str, status: str, detail: str, amount: float | None = None):
        checks.append({"name": name, "status": status, "detail": detail, "amount": amount})

    subtotal, vat, total = fields.get("subtotal"), fields.get("vat_amount"), fields.get("total")
    items = fields.get("line_items") or []

    # 1. Maths: subtotal + VAT == total (tolerance ₦1 for OCR rounding)
    if subtotal is not None and vat is not None and total is not None:
        diff = abs((subtotal + vat) - total)
        add("maths_subtotal_vat_equals_total",
            "PASS" if diff <= 1 else "FAIL",
            f"Subtotal {subtotal:,.2f} + VAT {vat:,.2f} = {subtotal + vat:,.2f} vs total {total:,.2f} (diff {diff:,.2f})",
            diff if diff > 1 else 0.0)
    else:
        add("maths_subtotal_vat_equals_total", "WARN",
            "Cannot verify maths. subtotal, VAT or total missing from OCR text.")

    # 2. Line-item sum vs subtotal
    # Rows whose amount was read without a decimal point ("2400" for 24.00)
    # are excluded from the sum and named in the detail. the value is not
    # silently repaired, and a single lost decimal cannot turn a clean
    # receipt into a FAIL with a huge phantom difference.
    if items and subtotal is not None:
        certain = [i for i in items if not i.get("amount_uncertain")]
        uncertain = [i for i in items if i.get("amount_uncertain")]
        s = sum(i.get("amount") or 0 for i in certain)
        diff = abs(s - subtotal)
        note = ""
        if uncertain:
            listed = ", ".join(f"{i.get('amount'):,.2f}" for i in uncertain[:4])
            note = (f" {len(uncertain)} row(s) excluded (amount read without a "
                    f"decimal point: {listed}).")
        add("line_item_sum_matches_subtotal",
            "PASS" if (diff <= 1 and not uncertain) else ("WARN" if uncertain else "FAIL"),
            f"Line items sum {s:,.2f} vs subtotal {subtotal:,.2f} (diff {diff:,.2f}).{note}",
            diff if diff > 1 else 0.0)
    else:
        add("line_item_sum_matches_subtotal", "WARN",
            "No line items or no subtotal extracted. sum cannot be verified.")

    # 3. TIN / VAT present
    if fields.get("tin"):
        add("tin_vat_present", "PASS", f"TIN present: {fields['tin']}")
    else:
        add("tin_vat_present", "FAIL", "No TIN / Tax ID found in the document. compliance blocker.")

    # 3b. India-only checks (profile == "india"). The shared maths
    # check above already covers subtotal + total-GST == total; these
    # check the split itself, which that check cannot see (e.g. CGST
    # 5,400 + SGST 100 would still sum to a "VAT" of 10,800 only if
    # the total-GST line said so. the split is what is verified here).
    if profile == "india":
        gstin = fields.get("gstin") or fields.get("tin")
        if not gstin:
            add("gstin_valid", "FAIL",
                "No GSTIN found in the document. Rule 46, CGST Rules 2017 "
                "requires the supplier's GSTIN on every tax invoice.")
        else:
            valid, reason = validate_gstin(gstin)
            add("gstin_valid",
                "PASS" if valid else "FAIL",
                f"GSTIN {gstin}: {reason}" if valid
                else f"GSTIN {gstin} is not a valid GSTIN ({reason}). "
                     "format only; registration is not verified here.")
        cgst, sgst, igst = (fields.get("cgst_amount"), fields.get("sgst_amount"),
                            fields.get("igst_amount"))
        if subtotal is not None and total is not None and (
                (cgst is not None and sgst is not None) or (igst is not None and igst > 0)):
            if igst is not None and igst > 0:
                expect, parts = subtotal + igst, f"taxable {subtotal:,.2f} + IGST {igst:,.2f}"
            else:
                expect = subtotal + (cgst or 0) + (sgst or 0)
                parts = (f"taxable {subtotal:,.2f} + CGST {cgst:,.2f} "
                         f"+ SGST {sgst:,.2f}")
            diff = abs(expect - total)
            add("gst_maths", "PASS" if diff <= 1 else "FAIL",
                f"{parts} = {expect:,.2f} vs total {total:,.2f} (diff {diff:,.2f})",
                diff if diff > 1 else 0.0)
        else:
            add("gst_maths", "WARN",
                "Cannot verify GST split maths. CGST/SGST or IGST "
                "amounts missing from OCR text.")
        cgst_rate, sgst_rate = fields.get("cgst_rate"), fields.get("sgst_rate")
        gst_rate = fields.get("gst_rate")
        if cgst_rate is not None and sgst_rate is not None and cgst_rate != sgst_rate:
            add("gst_rate_consistent", "WARN",
                f"CGST rate {cgst_rate}% != SGST rate {sgst_rate}%. "
                "intra-state CGST and SGST must be equal halves of the GST rate.")
        elif gst_rate is not None and gst_rate not in KNOWN_GST_RATES:
            add("gst_rate_consistent", "WARN",
                f"GST rate {gst_rate}% is not a known slab "
                "(0/5/18/40 current; 12/28 legacy).")
        elif gst_rate is not None and gst_rate in LEGACY_GST_RATES:
            add("gst_rate_consistent", "INFO",
                f"GST rate {gst_rate}% is a legacy slab (12/28 abolished "
                "for new supplies from 22 Sep 2025). valid only on "
                "documents dated before then.")
        else:
            add("gst_rate_consistent", "PASS",
                f"GST rate {gst_rate}%" if gst_rate is not None
                else "No GST rate printed. nothing to check.")
        if items:
            missing_hsn = [i for i in items if not i.get("hsn")]
            if missing_hsn:
                add("hsn_present", "WARN",
                    f"{len(missing_hsn)} of {len(items)} line item(s) "
                    "have no HSN/SAC code (Rule 46 requires one per item).")
            else:
                add("hsn_present", "PASS",
                    f"All {len(items)} line item(s) carry an HSN/SAC code.")
        else:
            add("hsn_present", "WARN",
                "No line items extracted. HSN presence cannot be checked.")

    # 4. PO variance. only when the user supplied an expected PO total
    if expected_po_total is not None and total is not None:
        diff = abs(total - expected_po_total)
        add("po_variance",
            "PASS" if diff <= 1 else "FAIL",
            f"Invoice total {total:,.2f} vs expected PO total {expected_po_total:,.2f} (variance {diff:,.2f})",
            diff if diff > 1 else 0.0)
    elif expected_po_total is None:
        # Not a finding: the check was never requested. INFO, not WARN.
        add("po_variance", "INFO", "No expected PO total supplied. PO match not checked.")
    else:
        add("po_variance", "WARN", "No invoice total extracted. PO match cannot be checked.")

    # 5. Duplicate vs invoices already in the DB
    inv_no = fields.get("invoice_number")
    existing = existing_invoice_numbers or []
    if inv_no and inv_no in existing:
        add("duplicate_invoice", "FAIL", f"Invoice number {inv_no} already exists in the database.")
    elif inv_no:
        add("duplicate_invoice", "PASS", f"Invoice number {inv_no} is new.")
    else:
        add("duplicate_invoice", "WARN", "No invoice number extracted. duplicate check skipped.")

    # 6. Completeness. only CORE_FIELDS are required; a missing PO number
    # is reported in missing_fields but is not a finding (see CORE_FIELDS).
    missing = fields.get("missing_fields") or []
    core_missing = [m for m in missing if m in CORE_FIELDS]
    optional_missing = [m for m in missing if m not in CORE_FIELDS]
    if core_missing:
        add("completeness", "WARN",
            "Missing required fields: " + ", ".join(core_missing))
    else:
        detail = "All required fields present."
        if optional_missing:
            detail += " Not printed (optional): " + ", ".join(optional_missing) + "."
        add("completeness", "PASS", detail)

    # 7. Due date valid. A missing due date is INFO, not a warning: a cash
    # receipt legitimately has none. An unparseable one is a real finding.
    due = _parse_date(fields.get("due_date"))
    if fields.get("due_date") and due is None:
        add("due_date_valid", "WARN",
            f"Due date {fields.get('due_date')!r} could not be parsed.")
    elif due is None:
        add("due_date_valid", "INFO", "No due date printed. nothing to check.")
    elif due < date.today():
        add("due_date_valid", "FAIL", f"Due date {due.isoformat()} is in the past.")
    else:
        add("due_date_valid", "PASS", f"Due date {due.isoformat()} is valid.")

    # Risk: weighted sum of FAILs (full weight) + WARNs (half weight, capped).
    weights = dict((n, (w, b)) for n, w, b in CHECKS)
    risk = 0
    for c in checks:
        w, _ = weights[c["name"]]
        if c["status"] == "FAIL":
            risk += w
        elif c["status"] == "WARN":
            risk += w // 2
        # INFO contributes 0. shown, not scored.
    risk = min(100, risk)
    if fields.get("low_confidence"):
        risk = min(100, risk + 10)

    amount_at_risk = sum((c.get("amount") or 0) for c in checks if c["status"] == "FAIL")
    blockers = [c for c in checks if c["status"] == "FAIL" and weights[c["name"]][1]]
    if blockers:
        verdict = "HOLD"
    elif any(c["status"] in ("FAIL", "WARN") for c in checks):
        verdict = "REVIEW"
    else:
        verdict = "APPROVED"
    return {"checks": checks, "risk_score": risk,
            "amount_at_risk": round(amount_at_risk, 2), "verdict": verdict}
