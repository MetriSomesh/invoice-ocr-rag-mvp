"""Country profiles. tax, currency and tax-ID rules per market.

The pipeline core (OCR -> extraction -> compliance -> RAG) is generic.
What changes per country is the tax system: India charges GST split
CGST+SGST (intra-state) or IGST (inter-state) on a 15-char GSTIN;
Nigeria charges a single VAT (7.5%) on a TIN; the generic profile
keeps the earlier Malaysian-receipt behaviour (GST No, RM).

Default profile is "india". The Nigeria profile is kept working. it is the paid adaptation for a Nigerian client, not deleted. and
"generic" is kept for the SROIE stress-test receipts.

A GSTIN is validated for FORMAT only (pattern + state code + PAN
pattern + mod-36 checksum). A format-valid GSTIN is not proof it is
registered or belongs to the business in front of you. only the GST
portal (Search Taxpayer, gst.gov.in) can say that. The app never
claims otherwise.
"""
from __future__ import annotations

import re

# GST state codes (Census 2011 list): 01-38 are states/UTs, 97 is
# "Other Territory". 99 is not a state code and is rejected.
_GSTIN_STATE_CODES = {f"{i:02d}" for i in range(1, 39)} | {"97"}

_GSTIN_RX = re.compile(
    r"([0-9]{2})([A-Z]{5}[0-9]{4}[A-Z])([0-9A-Z])(Z)([0-9A-Z])")

_PAN_RX = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")

# GST rate slabs as of GST 2.0 (22 Sep 2025): 0 / 5 / 18 / 40.
# 12 and 28 are legacy. valid only on documents dated before
# 22 Sep 2025, so they are accepted as "known, legacy", never as
# an error on their own.
KNOWN_GST_RATES = {0.0, 5.0, 12.0, 18.0, 28.0, 40.0}
LEGACY_GST_RATES = {12.0, 28.0}


def gstin_check_digit(first14: str) -> str:
    """Luhn mod-36 check character for the first 14 GSTIN chars.

    Values: 0-9 as themselves, A=10 .. Z=35. From the right, alternate
    multipliers 2, 1; each product contributes (product // 36) +
    (product % 36); check = (36 - total % 36) % 36 as a character.
    Verified against the published example 27AAPFU0939F1ZV.
    """
    total = 0
    for i, ch in enumerate(reversed(first14)):
        v = int(ch) if ch.isdigit() else ord(ch) - 55
        product = v * (2 if i % 2 == 0 else 1)
        total += product // 36 + product % 36
    c = (36 - total % 36) % 36
    return str(c) if c < 10 else chr(c + 55)


def validate_gstin(gstin: str | None) -> tuple[bool, str]:
    """(is_format_valid, reason). Format only. not registration."""
    if not gstin:
        return False, "no GSTIN found"
    g = re.sub(r"[\s\-]", "", str(gstin)).upper()
    if len(g) != 15:
        return False, f"GSTIN must be 15 characters, got {len(g)}"
    m = _GSTIN_RX.fullmatch(g)
    if not m:
        return False, ("GSTIN must be 2-digit state code + 10-char PAN "
                       "+ entity code + Z + check digit")
    state, pan, _entity, _z, check = m.groups()
    if state not in _GSTIN_STATE_CODES:
        return False, f"unknown GST state code {state}"
    if not _PAN_RX.fullmatch(pan):
        return False, "PAN segment is not 5 letters + 4 digits + 1 letter"
    if gstin_check_digit(g[:14]) != check:
        return False, (f"check digit mismatch: expected "
                       f"{gstin_check_digit(g[:14])}, got {check}")
    return True, "format valid (registration not verified)"


def is_gstin_shaped(token: str) -> bool:
    """True if a token looks like a GSTIN (15 alphanumerics, right shape),
    regardless of whether the checksum passes. used to tell a
    mistyped GSTIN apart from a completely different tax number."""
    t = re.sub(r"[\s\-]", "", str(token or "")).upper()
    return bool(_GSTIN_RX.fullmatch(t))


PROFILES: dict[str, dict] = {
    "india": {
        "label": "India. GST",
        "currency": "INR",
        "currency_symbol": "₹",
        "tax_id_label": "GSTIN",
        "tax_labels": ("CGST", "SGST", "IGST", "GST"),
        "maths": "gst_split",
        "tax_rates": KNOWN_GST_RATES,
        "place_of_supply_label": "Place of Supply",
    },
    "nigeria": {
        "label": "Nigeria. VAT",
        "currency": "NGN",
        "currency_symbol": "₦",
        "tax_id_label": "TIN",
        "tax_labels": ("VAT",),
        "maths": "vat",
        "tax_rates": {7.5},
        "place_of_supply_label": "Place of Supply",
    },
    "generic": {
        "label": "Generic",
        "currency": None,
        "currency_symbol": "",
        "tax_id_label": "TIN / GST No",
        "tax_labels": ("VAT", "GST"),
        "maths": "generic",
        "tax_rates": set(),
        "place_of_supply_label": "Place of Supply",
    },
}


def get_profile(name: str | None) -> tuple[str, dict]:
    """(canonical name, profile dict). Unknown names fall back to
    generic. the least-assuming profile. never to a guess."""
    key = (name or "").strip().lower()
    if key in PROFILES:
        return key, PROFILES[key]
    return "generic", PROFILES["generic"]
