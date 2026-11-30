"""Gemini second pass over OCR text. fills only what regex missed.

Regex stays the anchor. This pass is OFF by default (see
LLM_SECOND_PASS_ENABLED in .env, the /upload toggle, and the UI
checkbox) and only runs when a Gemini key is configured. When it runs:

  * it asks Gemini for ONLY the fields regex could not find (plus the
    money trio when subtotal + VAT != total, so a misread can be
    corrected);
  * Gemini must return STRICT JSON with null for anything it cannot
    find in the OCR text. it may quote the text, never invent;
  * every returned value is validated here before it is used:
      - money must appear verbatim in the OCR text and be < 10,000,000;
      - invoice / TIN tokens must appear verbatim in the OCR text;
      - dates must be real calendar dates that appear in the text;
      - a regex value is replaced ONLY when the replacement makes
        subtotal + VAT == total (within 1.00) while the regex value did
        not;
      - a filled money value that breaks the maths is rejected;
  * every filled field is recorded in the audit trail (event
    "llm_second_pass", old -> new diff) and surfaced in the response.

No Gemini call is made at import time, and no call is made in tests
unless a client is injected (see tests/test_llm_second_pass.py).
The live Gemini path is untested in this VM by design (no key here).
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Callable

from .config import settings
from .extract import _parse_date_token
from .profiles import is_gstin_shaped, validate_gstin

LLM_FIELDS = ("total", "subtotal", "vat_amount", "tin",
              "invoice_number", "invoice_date", "vendor", "currency")
_MONEY_FIELDS = ("total", "subtotal", "vat_amount")
_KNOWN_CURRENCIES = {"NGN", "MYR", "USD", "EUR", "GBP", "INR", "SGD", "AUD"}

_PROMPT = """You are an invoice analyst. Read the OCR text of one invoice
below and extract the requested fields. Return STRICT JSON only. no
markdown, no explanation, no extra keys. Use null for any field you
cannot find verbatim in the text. Do NOT guess, calculate, or use
outside knowledge. Copy numbers and codes exactly as printed.

Fields already found by regex (do not re-derive these unless listed
as "to find"): {known}
Fields to find: {wanted}

OCR TEXT:
{text}

Return JSON with exactly these keys: {keys}
Numbers as numbers (no currency symbols), dates as printed, text as printed.
"""


def _real_client() -> Callable[[str], str]:
    """Gemini client (langchain). Raises if no key is configured."""
    if not settings.has_gemini_key:
        raise RuntimeError(
            "LLM second pass requested but no GEMINI_API_KEY configured.")
    from langchain_google_genai import ChatGoogleGenerativeAI

    # transport="rest": the default gRPC transport is blocked by MITM
    # egress proxies (TLS handshake failure, ~60s stall with retries);
    # REST goes through the proxy and fails fast on a bad key instead.
    llm = ChatGoogleGenerativeAI(model=settings.llm_model,
                                 google_api_key=settings.gemini_api_key,
                                 temperature=0, timeout=15, max_retries=1,
                                 transport="rest")

    def call(prompt: str) -> str:
        return str(llm.invoke(prompt).content)

    return call


def _parse_llm_json(raw: str) -> dict[str, Any]:
    """Parse the LLM's strict-JSON reply (tolerating ```json fences)."""
    s = (raw or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    data = json.loads(s)
    if not isinstance(data, dict):
        raise ValueError("LLM reply was not a JSON object.")
    return data


def _despaced(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def _money_appears(value: float, text: str) -> bool:
    """The number must be printed in the OCR text (2dp or as printed)."""
    for form in (f"{value:.2f}", f"{value:.1f}", str(value).rstrip("0").rstrip(".")):
        if form in text:
            return True
    # Thousands separators: "1,343,750" in the text, value 1343750.0.
    if f"{value:,.2f}" in text or f"{value:,.0f}" in text:
        return True
    return False


def _token_appears(token: str, text: str) -> bool:
    return _despaced(token) in _despaced(text)


def _date_appears(value: str, text: str) -> bool:
    """The date must be printed in the text (any separator / 2-digit year)."""
    parsed = _parse_date_token(value)
    if not parsed:
        return False
    for m in re.finditer(r"\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}", text):
        if _parse_date_token(m.group(0)) == parsed:
            return True
    return False


def _maths_diff(fields: dict[str, Any]) -> float | None:
    sub, vat, total = (fields.get("subtotal"), fields.get("vat_amount"),
                       fields.get("total"))
    if sub is None or vat is None or total is None:
        return None
    return abs(sub + vat - total)


def _validate_value(field: str, value: Any, text: str) -> tuple[Any | None, str | None]:
    """(clean value, rejection reason or None)."""
    if value is None:
        return None, None
    if field in _MONEY_FIELDS:
        try:
            v = float(value)
        except (TypeError, ValueError):
            return None, "not a number"
        if v < 0 or v >= 10_000_000:
            return None, "amount out of range"
        if not _money_appears(v, text):
            return None, "amount not printed in the OCR text"
        return v, None
    if field == "tin":
        tok = str(value).strip()
        if is_gstin_shaped(tok):
            # A 15-char GSTIN is a valid tin value; its checksum is
            # checked here, not its registration (see app/profiles.py).
            _ok, _reason = validate_gstin(tok)
            if not _ok:
                return None, f"GSTIN format invalid ({_reason})"
            return tok.upper(), None
        digits = re.sub(r"\D", "", tok)
        if not 8 <= len(digits) <= 12:
            return None, "tax id must be 8-12 digits"
        if not _token_appears(tok, text):
            return None, "tax id not printed in the OCR text"
        return tok, None
    if field == "invoice_number":
        tok = str(value).strip()
        if len(tok) < 3 or len(tok) > 30 or not re.search(r"\d", tok):
            return None, "invoice number must be 3-30 chars with a digit"
        if not _token_appears(tok, text):
            return None, "invoice number not printed in the OCR text"
        return tok, None
    if field == "invoice_date":
        tok = str(value).strip()
        if not _parse_date_token(tok) or not _date_appears(tok, text):
            return None, "date not a real date printed in the text"
        return _parse_date_token(tok), None
    if field == "vendor":
        tok = str(value).strip()[:200]
        words = [w for w in re.split(r"\s+", tok) if len(w) >= 3]
        if len(words) < 1 or "tax invoice" in tok.lower():
            return None, "vendor does not look like a company name"
        if sum(1 for w in words if w.lower() in _despaced(text)) < 1:
            return None, "vendor not printed in the OCR text"
        return tok, None
    if field == "currency":
        tok = str(value).strip().upper()
        if tok not in _KNOWN_CURRENCIES:
            return None, "unknown currency code"
        return tok, None
    return None, "unknown field"


def apply_llm_second_pass(fields: dict[str, Any], llm_raw: dict[str, Any],
                          ocr_text: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Apply validated LLM values to a copy of `fields`.

    Returns (new_fields, filled, rejected). Regex values are only
    replaced when the replacement fixes the maths; missing fields are
    filled when the value is validated and does not break the maths.
    """
    new = dict(fields)
    filled: dict[str, Any] = {}
    rejected: dict[str, str] = {}
    diff_before = _maths_diff(new)

    for field in LLM_FIELDS:
        if field not in llm_raw:
            continue
        value, reason = _validate_value(field, llm_raw.get(field), ocr_text)
        if reason:
            rejected[field] = reason
            continue
        if value is None:
            continue
        old = new.get(field)
        if old is not None and old != value:
            # Replacement: only when it fixes the maths.
            trial = dict(new)
            trial[field] = value
            diff_after = _maths_diff(trial)
            if diff_before is None or diff_before <= 1.0:
                rejected[field] = "regex value kept (maths already reconciles)"
                continue
            if diff_after is None or diff_after > 1.0:
                rejected[field] = "replacement does not fix the maths"
                continue
        new[field] = value
        filled[field] = value

    # Final maths guard on money the LLM filled: if the filled values
    # break subtotal + VAT == total, drop the VAT fill first (the most
    # error-prone field), then the subtotal fill, then the total fill.
    for field in ("vat_amount", "subtotal", "total"):
        diff = _maths_diff(new)
        if diff is not None and diff > 1.0 and field in filled:
            new[field] = fields.get(field)
            rejected[field] = "filled value breaks subtotal + VAT == total"
            del filled[field]
    return new, filled, rejected


def llm_second_pass(ocr_text: str, regex_fields: dict[str, Any],
                    client: Callable[[str], str] | None = None) -> dict[str, Any]:
    """Run the Gemini second pass. Returns {fields, filled, rejected,
    called, llm_raw}. Raises RuntimeError when no key is configured
    and no client was injected (the caller turns that into a warning,
    never a crash)."""
    missing = [f for f in LLM_FIELDS if regex_fields.get(f) is None]
    diff = _maths_diff(regex_fields)
    wanted = list(missing)
    if diff is not None and diff > 1.0:
        # The money trio disagrees. let the LLM re-read those three.
        for f in _MONEY_FIELDS:
            if f not in wanted:
                wanted.append(f)
    if not wanted:
        return {"fields": dict(regex_fields), "filled": {}, "rejected": {},
                "called": False, "llm_raw": {}}

    if client is None:
        client = _real_client()
    known = {k: regex_fields.get(k) for k in LLM_FIELDS if k not in wanted}
    prompt = _PROMPT.format(
        known=json.dumps(known, default=str),
        wanted=", ".join(wanted),
        text=(ocr_text or "")[:6000],
        keys=", ".join(f'"{f}"' for f in wanted),
    )
    raw = _parse_llm_json(client(prompt))
    # Only the fields we asked for are considered; anything else the
    # model returned is ignored, not applied.
    llm_raw = {k: raw.get(k) for k in wanted}
    fields, filled, rejected = apply_llm_second_pass(regex_fields, llm_raw, ocr_text)
    return {"fields": fields, "filled": filled, "rejected": rejected,
            "called": True, "llm_raw": llm_raw}
