"""Field extraction from real OCR text. regex only, no invention.

Every field is Optional: if a pattern does not match, the field is None
and is listed in `missing_fields`. The caller (compliance) treats missing
fields as WARN/FAIL, never fills them with a guess or a sample value.
Tolerant of common OCR confusions in amounts: 'O'/'o' for 0, 'l' for 1,
extra spaces inside numbers, and ',' vs '.' thousand separators.
"""
from __future__ import annotations

import re
from typing import Any

from .profiles import get_profile, validate_gstin


def _clean_amount(raw: str) -> float | None:
    """'1,250,000.00' / '₦ 1 250 000' / '₹ 70,800' / '1.250.000,00' -> float. None on failure."""
    if not raw:
        return None
    s = raw.strip().replace("₦", "").replace("₹", "").replace("NGN", "").replace("INR", "").replace("RM", "").replace("MYR", "").replace("$", "").strip()
    s = re.sub(r"^Rs\.?\s*", "", s)
    s = s.replace("O", "0").replace("o", "0").replace("l", "1")
    # A trailing letter where a final '0' should be is a common OCR misread
    # in money columns: "170.0C" -> 170.00, "35.CC" -> 35.00.
    s = re.sub(r"(?<=[\d.])[CQDG]{1,3}$",
               lambda m: "0" * len(m.group(0)), s)
    s = re.sub(r"(?<=\d)[CQDG]$", "0", s)
    # The amount pattern allows spaces inside numbers ("1 250 000"), so it
    # also swallows trailing OCR noise ("18.84 .\n. " -> "18.84.."), which
    # float() then rejects. Remove ALL whitespace and strip trailing
    # dots/commas left by that noise.
    s = re.sub(r"\s+", "", s).rstrip(".,")
    # European style 1.250.000,00 -> 1250000.00
    if re.search(r"\.\d{3},\d{2}$", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


_AMOUNT = r"[\d][\d,. \tOolCQDG]{1,20}"
_MONEY_RE = re.compile(r"(?:₦|NGN|N|USD|\$)?\s*(" + _AMOUNT + r")")

# Shape-strict money for the unlabeled fallback: thousands groups or a
# 1-2 digit decimal part. A bare 13-digit barcode never matches.
_STRICT_MONEY_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d+\.\d{2}")

# Label-aware amount search: 'Total: ₦ 1,343,750' beats a bare number.
# Labels may carry a parenthetical currency/code between label and amount,
# e.g. "TOTAL (RM) : 332.30", "(Excluded GST) Sub Total (RM) : 313.50",
# "Total GST (RM) : 18.81". OCR often mangles the bracket. "(RM}" with a
# brace instead of a paren, "{RM)" with a brace instead of an opener. so
# both bracket shapes are accepted on either side.
_CURR = r"(?:₦|₹|\$|RM|MYR|NGN|INR|Rs\.?)?"
_PAREN = r"(?:\s*[\(\{][A-Za-z]{1,6}[\)\}]|\s*[\(\{]\d[\d\.]*%?[\)\}]?)?"

_LABEL_AMOUNTS = [
    # (?<!sub\s)(?<!sub) before "total" matters: without it "Subtotal" /
    # "Sub Total" matches the total pattern first and returns the subtotal
    # as the total. "Total GST" is not a total either. after "Total" the
    # next token must not be GST (the amount group then fails to match).
    ("total", re.compile(r"(?<!sub\s)(?<!sub)(?:grand\s+)?\btotal" + _PAREN + r"\s*(?:due|amount|payable)?\s*[:\-]?\s*" + _CURR + r"\s*(" + _AMOUNT + r")", re.I)),
    ("subtotal", re.compile(r"sub[-\s]?total" + _PAREN + r"\s*[:\-]?\s*" + _CURR + r"\s*(" + _AMOUNT + r")", re.I)),
    # GST is a VAT-equivalent tax id/amount: "Total GST (RM) : 18.81".
    # Bare "GST" must not match "GST NO : 000123456789" (a tax number, not
    # an amount). the (?!\s*NO\b) guard blocks that.
    ("vat", re.compile(r"(?:VAT|Value Added Tax|Total\s+GST|GST(?!\s*NO\b))" + _PAREN + r"\s*[:\-]?\s*" + _CURR + r"\s*(" + _AMOUNT + r")", re.I)),
]


def _label_amount(text: str, key: str) -> float | None:
    # Old whole-text regex, kept as a last-resort fallback. It is only
    # consulted when the per-line extractors below find nothing, because
    # its first match can be a subtotal ("SUB-TOTAL" slips past the
    # (?<!sub) guard. the char before "TOTAL" is "-") or a tax number
    # ("GST 002017808384" reads as a VAT of ~2 billion).
    for name, rx in _LABEL_AMOUNTS:
        if name == key:
            for m in rx.finditer(text):
                if key == "total" and "sub" in text[max(0, m.start() - 5):m.start()].lower():
                    continue
                # The old regex cannot tell "GST @6% included in total
                # RM 2.43" (a VAT amount) from a total. skip matches on
                # a line that says the amount is included in the total.
                if key == "total":
                    line_start = text.rfind("\n", 0, m.start()) + 1
                    line_end = text.find("\n", m.start())
                    line = text[line_start:line_end if line_end != -1 else len(text)].lower()
                    if "included in total" in line or "incl. in total" in line:
                        continue
                v = _clean_amount(m.group(1))
                if v is not None:
                    return v
    return None


# --- Per-line amount extraction (stress-test findings) --------------------
# Receipts print totals/VAT on one line each ("Total Incl. GST@6% RM
# 42.90", "Total Sales (Inclusive of GST) : 7.42"), so the label and the
# amount are read off the same line. Whole-text regexes miss those
# spellings and then fall back to guessing the largest number, which is
# how "TOTAL INCL. GST" receipts got the GST amount (2.43) as their total.

def _amount_tokens(line: str, start: int = 0) -> list[tuple[float, str]]:
    """Money tokens on one line, as (value, raw token).

    Tokens are split on whitespace (amounts never span a space on a real
    receipt. "313.50 18.81" is two amounts, not one). A bare integer
    token is only money when it has >= 3 digits; "1" is a quantity, and
    a 12-digit bare integer is a tax/registration number, not an amount
    (the caller rejects those for VAT).
    """
    seg = line[start:]
    seg = re.sub(r"@\d+(?:\.\d+)?%", "", seg)  # "@6%"
    seg = re.sub(r"\([^)]*\)", " ", seg)  # "(RM)", "(7.5%)", "(Excluding GST)"
    out: list[tuple[float, str]] = []
    for raw in seg.split():
        tok = raw.strip(",:;")
        # Currency glued to the amount by OCR: "RM53.20" is 53.20.
        tok = re.sub(r"^(?:RM|MYR|NGN|₦|\$)", "", tok)
        if not re.match(r"^[₦$]?\d[\d,.\-]*[0-9CQDG]$", tok):
            continue
        digits = re.sub(r"\D", "", tok)
        if "." not in tok and "," not in tok and len(digits) < 3:
            continue
        v = _clean_amount(tok)
        if v is not None and 0 <= v < 10_000_000:
            out.append((v, tok))
    return out


def _amounts_after(line: str, start: int = 0) -> list[float]:
    return [v for v, _ in _amount_tokens(line, start)]


def _total_from_lines(lines: list[str]) -> float | None:
    """First line that is an invoice total (not a subtotal, not a GST
    amount, not a quantity). Returns the first amount after the label."""
    for ln in lines:
        low = ln.lower().replace("totai", "total").replace("lotal", "total")
        idx = low.find("total")
        if idx < 0:
            continue
        if "sub" in low[max(0, idx - 6):idx]:
            continue  # "SUB-TOTAL" / "Sub Total". that is a subtotal
        if "included in total" in low or "incl. in total" in low:
            continue  # "GST @6% included in total RM 2.43" is a VAT amount
        if low.strip().startswith(("gst", "vat")):
            continue  # the line's subject is the tax, not the total
        after = low[idx + 5:]
        if re.search(r"\b(quantity|qty|item|count)\b", after):
            continue  # "TOTAL QUANTITY 1", "Total Qty 1". not money
        if "tax total" in low:
            continue  # "TAX TOTAL 6.23" is the tax amount, not the total
        if "excl" in after or "exol" in after or "excluding" in after:
            continue  # "Total (Excluding GST)" is a subtotal. see below
        if re.search(r"\bgst\b", after.split(":")[0]) and "incl" not in after and "sales" not in after:
            continue  # "Total GST ..." is the VAT amount
        amts = _amounts_after(ln, idx + 5)
        if amts:
            return amts[0]
    return None


def _subtotal_candidates(lines: list[str]) -> list[tuple[float, bool]]:
    """(value, is_excl) for every subtotal-shaped line, in order.

    A subtotal is a "Sub Total" line, or a "Total ... Excluding GST"
    line (that is the ex-GST amount by definition). A "Sub Total Incl
    GST" line is a total, not a subtotal, and is skipped.
    """
    out: list[tuple[float, bool]] = []
    for ln in lines:
        low = ln.lower().replace("totai", "total").replace("lotal", "total")
        is_sub = "sub" in low and "total" in low
        is_excl = "total" in low and ("excl" in low or "exol" in low or "excluding" in low)
        if not (is_sub or is_excl):
            continue
        if "incl" in low:
            continue
        idx = low.find("total")
        amts = _amounts_after(ln, idx + 5)
        if amts:
            out.append((amts[0], bool(is_excl)))
    return out


def _vat_candidates(lines: list[str]) -> list[float]:
    """VAT amounts from labelled lines, in order.

    A line naming a tax ID ("GST NO : 000123456789", "GSTID No: ...",
    "GST 002017808384") is never a VAT amount: its number is a bare
    integer of >= 8 digits, and it is rejected here, not parsed.
    """
    out: list[float] = []
    for ln in lines:
        low = ln.lower()
        if "summary" in low or "sunnary" in low:
            continue  # GST-summary rows are parsed separately, below
        if "value added tax" not in low and "vat" not in low and "gst" not in low:
            continue
        if re.search(r"\b(?:gst|cst)\s*(?:id|no|reg|i[0o])\b", low):
            continue  # tax-id line, not a tax amount
        if "excl" in low or "exol" in low or "excluding" in low:
            continue  # "Total Exol.or GST 98.11" is a subtotal line
        # A total line that mentions GST is a total, not VAT:
        # "Total Incl. GST@6% RM 42.90", "Total Sales Inclusive GST 8.70",
        # "Item4 Sub Total Incl GST 30.00", "Total Exol.or GST 98.11".
        # The exceptions are "Total GST ..." (the tax itself) and
        # "GST ... included in total ..." (the tax, named first).
        if "total gst" not in low and "total" in low:
            if "included in total" not in low or low.find("gst") > low.find("total"):
                continue
        idx = max(low.find("value added tax"), low.find("vat"), low.find("gst"))
        for v, raw in _amount_tokens(ln, idx + 3):
            digits = re.sub(r"\D", "", raw)
            if "." not in raw and "," not in raw and len(digits) >= 8:
                continue  # bare long integer: a tax number, not money
            if v not in out:
                out.append(v)
    return out


def _vat_from_gst_summary(lines: list[str]) -> tuple[float | None, float | None]:
    """(vat, ex-GST amount) from a GST-summary table, or (None, None).

    Rows look like "SR 6 313.50 18.81", "SR 103.77 6 6.23",
    "SR @ 6% 1.65 0.10" or "SR86.00% 4.43 0.26": the last two decimal
    amounts on the row are the ex-GST amount and the tax, in that order.
    A row whose numbers do not reconcile is left to the caller to reject
    (it never returns a bare integer as an amount).
    """
    start = None
    for i, ln in enumerate(lines):
        if re.search(r"gst\s*summa|gst\s*sunna|gstsummary", ln, re.I):
            start = i
            break
    if start is None:
        return None, None
    for ln in lines[start + 1:start + 7]:
        stripped = ln.strip().lower()
        if not re.match(r"^(?:sr|s|zr|total|tot)", stripped):
            continue
        dec = [(v, raw) for v, raw in _amount_tokens(ln, 0)
               if "." in raw or "," in raw]
        if len(dec) >= 2:
            amount, tax = dec[-2][0], dec[-1][0]
            if 0 <= tax < amount:
                return tax, amount
    return None, None


def _maths_ok(sub: float | None, vat: float | None, total: float | None) -> bool:
    return (sub is not None and vat is not None and total is not None
            and abs(sub + vat - total) <= 1.0)


def _pick_vat(vat_cands: list[float], sub_cands: list[tuple[float, bool]],
              total: float | None) -> float | None:
    """Prefer a VAT candidate that makes subtotal + VAT == total; else first."""
    if not vat_cands:
        return None
    if total is not None:
        for c in vat_cands:
            for s, _ in sub_cands:
                if _maths_ok(s, c, total):
                    return c
    return vat_cands[0]


def _pick_subtotal(sub_cands: list[tuple[float, bool]], vat: float | None,
                   total: float | None) -> float | None:
    """Prefer a subtotal that makes the maths work, then an ex-GST
    ("Total Excluding GST") candidate, then one that does not exceed the
    total, then the first candidate."""
    if not sub_cands:
        return None
    if vat is not None and total is not None:
        for s, _ in sub_cands:
            if _maths_ok(s, vat, total):
                return s
    for s, is_excl in sub_cands:
        if is_excl:
            return s
    if total is not None:
        for s, _ in sub_cands:
            if s <= total + 0.01:
                return s
    return sub_cands[0][0]


_DATE_TOKEN_RX = re.compile(
    r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})"
    r"|(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})"
    r"|(\d{1,2})\s*[\-/.]?\s*([A-Za-z]{3,9})\.?,?\s*[\-/.]?\s*(\d{2,4})")

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _parse_date_token(tok: str) -> str | None:
    """A date-like token -> normalised DD/MM/YYYY, or None if it is not
    a real calendar date (a year alone or an amount is never a date).

    Accepts both separator dates (25/08/2026, 25-8-26) and the month-name
    form that Indian invoices print with no separators at all
    ("25Aug2026", "27 Nov 2025"), which OCR returns as one token from a
    photo.
    """
    from datetime import datetime

    tok = re.sub(r"\s+", " ", tok.strip())
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d",
                "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y",
                "%d%b%Y", "%d %b %Y", "%d%b%y", "%d %b %y",
                "%d%B%Y", "%d %B %Y", "%dB%y", "%d %B %y"):
        try:
            d = datetime.strptime(tok, fmt).date()
        except ValueError:
            continue
        if 2010 <= d.year <= 2030:
            return d.strftime("%d/%m/%Y")
    # Month-name form with punctuation OCR glued on ("25Aug2026.", "27-Nov-25").
    m = re.fullmatch(r"(\d{1,2})[\s\-/.]*([A-Za-z]{3,9})\.?[\s\-/.,]*(\d{2,4})", tok)
    if m:
        day, mon, year = m.groups()
        month = _MONTHS.get(mon[:4].lower()) or _MONTHS.get(mon[:3].lower())
        if month:
            try:
                d = datetime(int(year) + (2000 if len(year) == 2 else 0),
                             month, int(day)).date()
            except ValueError:
                return None
            if 2010 <= d.year <= 2030:
                return d.strftime("%d/%m/%Y")
    return None


def _first(rx: re.Pattern, text: str, group: int = 1) -> str | None:
    m = rx.search(text)
    return m.group(group).strip() if m and m.group(group) else None


# --- Table parsing from word boxes ---------------------------------------
# Line-item rows on a real receipt are a *layout*: code | qty | unit | amount,
# with the description printed on the line below. Flattened OCR text loses
# that structure, so a line-regex can only parse rows whose description
# happens to sit on the same line (4-5 of 12 on the anonymised receipt). Using
# RapidOCR word boxes, every row is parsed by column position instead.
_BOX_MONEY = re.compile(r"^\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?$|^\d{1,4}$")
_TABLE_STOP = re.compile(
    r"gst\s*summary|tax\s*summary|totqty|\b(?:sub[\s-]*total|total|cash|"
    r"change|rounding|discount|tot\s*qty|amount\s*due|balance)\b", re.I)


def _norm_box_token(token: str) -> str:
    """Clean a single word from a money column ('170.0C' -> '170.00')."""
    t = token.strip().strip(".,;:!*'\"()[]{}")
    t = t.replace("O", "0").replace("o", "0")
    t = re.sub(r"(?<=[\d.])[CQDG]{1,3}$",
               lambda m: "0" * len(m.group(0)), t)
    t = re.sub(r"(?<=\d)[CQDG]$", "0", t)
    t = re.sub(r"(?<=\d)[lI|]$", "1", t)
    return t


def _group_word_lines(words: list[dict]) -> list[list[dict]]:
    """Group word boxes into visual lines by vertical position."""
    ws = [w for w in words if str(w.get("text", "")).strip()]
    if not ws:
        return []
    heights = sorted((w.get("height") or 0) for w in ws)
    med_h = heights[len(heights) // 2] or 10
    tol = max(4, 0.6 * med_h)
    ws.sort(key=lambda w: (w.get("top", 0), w.get("left", 0)))
    lines: list[list[dict]] = []
    current: list[dict] = []
    current_top = None
    for w in ws:
        top = w.get("top", 0)
        if current_top is not None and abs(top - current_top) > tol:
            lines.append(sorted(current, key=lambda x: x.get("left", 0)))
            current = []
        if not current:
            current_top = top
        current.append(w)
    if current:
        lines.append(sorted(current, key=lambda x: x.get("left", 0)))
    return lines


def _value_right_of_label(
    word_pages: list[list[dict]] | None,
    label_rx: re.Pattern,
    accept,
) -> str | None:
    """Return the value printed to the right of a label, from word boxes.

    On a photographed invoice the header is often two columns (labels
    left, values right). Flattened text joins a whole band into one
    line, so the regexes lose the pairing and either find nothing or
    attach a neighbouring field's value. The boxes still hold the
    geometry: for each label box, look right of it, inside a band of
    about one and a half text rows, and keep the nearest box that
    passes `accept`.

    This never guesses: a candidate that fails the field's own
    validation is skipped, and no labels/values means None.
    """
    for words in word_pages or []:
        ws = [w for w in words if str(w.get("text", "")).strip()]
        if len(ws) < 2:
            continue
        heights = sorted((w.get("height") or 0) for w in ws)
        med_h = heights[len(heights) // 2] or 12
        for lab in ws:
            if not label_rx.search(str(lab["text"])):
                continue
            lab_right = lab.get("left", 0) + lab.get("width", 0)
            lab_cy = lab.get("top", 0) + (lab.get("height") or 0) / 2
            best: tuple[float, str] | None = None
            for w in ws:
                if w is lab:
                    continue
                if w.get("left", 0) < lab_right - 0.2 * (lab.get("width") or 0):
                    continue
                cy = w.get("top", 0) + (w.get("height") or 0) / 2
                dy = abs(cy - lab_cy)
                if dy > 1.6 * med_h:
                    continue
                tok = str(w.get("text", "")).strip()
                if not tok or not accept(tok):
                    continue
                if best is None or dy < best[0]:
                    best = (dy, tok)
            if best is not None:
                return best[1]
    return None


def _looks_precise(raw: str) -> bool:
    """True for money written with cents or thousands separators.

    '1,000,000' and '24.00' are precise; a bare '2400' is not. but a bare
    integer is only suspicious when the rest of the document is written
    with separators/cents (see _items_from_word_pages).
    """
    return bool(re.search(r"[.,]\d{1,2}$|[.,]\d{3}", raw))


def _items_from_word_pages(word_pages: list[list[dict]] | None) -> list[dict[str, Any]]:
    """Parse line items as a table: qty | unit price | amount columns.

    Only rows that are arithmetically plausible or carry a decimal amount
    are accepted, so header/footer noise ("TEL: 00-000 0000 FAX: ...") and
    item-code columns (13-digit barcodes) are never mistaken for amounts.
    """
    items: list[dict[str, Any]] = []
    amount_styles: list[tuple[dict[str, Any], str]] = []
    for words in word_pages or []:
        for line in _group_word_lines(words):
            tokens = [str(w["text"]).strip() for w in line]
            joined = " ".join(tokens)
            if not joined:
                continue
            if _TABLE_STOP.search(joined):
                break
            # HSN/SAC code: a 4-6 digit token right after the word "HSN"
            # is a classification code, not a quantity or an amount
            # ("Laptop computer HSN 8471 2 25,000 50,000". 8471 is not
            # the quantity). It is recorded on the item, not counted
            # as a money column.
            line_hsn: str | None = None
            usable_tokens: list[str] = []
            _skip_next = False
            for _i, _tok in enumerate(tokens):
                if _skip_next:
                    _skip_next = False
                    continue
                if _tok.strip(":").upper() == "HSN" and _i + 1 < len(tokens) \
                        and re.fullmatch(r"\d{4,6}", tokens[_i + 1].strip(".,;:")):
                    line_hsn = tokens[_i + 1].strip(".,;:")
                    _skip_next = True
                    continue
                usable_tokens.append(_tok)
            nums: list[str] = []
            for tok in usable_tokens:
                norm = _norm_box_token(tok)
                if _BOX_MONEY.match(norm):
                    nums.append(norm)
            if len(nums) < 2:
                # Description line (or a code-only line): attach it to the
                # previous item so the row keeps its description.
                text = " ".join(t for t in tokens if not _BOX_MONEY.match(_norm_box_token(t)))
                text = re.sub(r"\s+", " ", text).strip()
                if items and text:
                    prev = items[-1]
                    prev["description"] = (prev["description"] + " " + text).strip()[:200]
                continue

            amount_raw = nums[-1]
            unit_raw = nums[-2] if len(nums) >= 2 else None
            qty_raw = nums[-3] if len(nums) >= 3 else None
            amount = _clean_amount(amount_raw)
            unit = _clean_amount(unit_raw) if unit_raw else None
            qty = _clean_amount(qty_raw) if qty_raw else None
            if amount is None or amount <= 0 or amount > 1_000_000:
                continue
            qty = qty if qty and 0 < qty <= 999 else None
            # Accept a row when it looks like money (decimal part) or when
            # qty x unit reconciles with the amount. Bare integers that do
            # neither are noise, not line items.
            has_decimal = _looks_precise(amount_raw)
            consistent = (qty is not None and unit is not None
                          and abs(qty * unit - amount) <= max(1.0, 0.02 * amount))
            if not (has_decimal or consistent):
                continue
            if line_hsn is None and len(nums) >= 4 and qty is not None \
                    and unit is not None and amount is not None \
                    and re.fullmatch(r"\d{4,6}", nums[-4]) \
                    and abs(qty * unit - amount) <= max(1.0, 0.02 * amount):
                # "Laptop computer 8471 2 25,000 50,000": 8471 is the
                # HSN code, 2 x 25,000 = 50,000 is the row. A bare code
                # that does not reconcile is left alone (it may be an
                # item code, not an HSN).
                line_hsn = nums[-4]
            desc_bits = [t for t in usable_tokens
                         if not _BOX_MONEY.match(_norm_box_token(t))
                         and t.strip(":").upper() != "HSN"]
            if line_hsn is None and qty is None and unit is not None \
                    and amount is not None and desc_bits \
                    and re.fullmatch(r"\d{5,7}", desc_bits[-1]):
                # OCR glue: "Office chair 94014 2,500 10,000". the HSN
                # 9401 and the qty 4 merged into one token "94014".
                # Split it only when the remainder reconciles
                # (qty x unit == amount), so a genuine 5-digit code is
                # never split on a guess.
                _glued = desc_bits[-1]
                for _hsn_len in (4, 6):
                    _q = _glued[_hsn_len:]
                    if _q and abs(float(_q) * unit - amount) <= max(1.0, 0.02 * amount):
                        line_hsn = _glued[:_hsn_len]
                        qty = float(_q)
                        desc_bits = desc_bits[:-1]
                        break
            item = {
                "description": re.sub(r"\s+", " ", " ".join(desc_bits)).strip()[:200],
                "hsn": line_hsn,
                "qty": qty,
                "unit_price": unit,
                "amount": amount,
                # Provisional; finalised below against the whole document.
                # "2400" where every other amount has cents is most likely a
                # dropped decimal point: the value is kept as read but
                # flagged so the sum check can exclude it rather than report
                # a confidently wrong total.
                "amount_uncertain": False,
            }
            items.append(item)
            amount_styles.append((item, amount_raw))

    # A bare-integer amount is only uncertain when the document itself uses
    # cents / thousands separators elsewhere. A whole-number invoice must
    # not be flagged just for having no decimal part.
    doc_uses_precision = any(_looks_precise(raw) for _, raw in amount_styles)
    if doc_uses_precision:
        for item, raw in amount_styles:
            item["amount_uncertain"] = not _looks_precise(raw)
    return items



def _gstin_tokens(text_: str) -> list[str]:
    """GSTINs printed in the text, in order (supplier first on a real
    invoice). A labelled GSTIN ("GSTIN: 29AAAAA...") or a bare
    15-char GSTIN-shaped token both count. OCR spacing inside the
    number ("29AA AAA0000A1ZY") is tolerated by de-spacing."""
    found: list[str] = []
    for m in re.finditer(r"GSTIN\s*[:\-]?\s*([0-9A-Z][0-9A-Z\s\-]{13,20})", text_, re.I):
        tok = re.sub(r"[\s\-]", "", m.group(1)).upper()[:15]
        if len(tok) == 15 and tok not in found:
            found.append(tok)
    for m in re.finditer(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][0-9A-Z]Z[0-9A-Z])\b", text_):
        if m.group(1) not in found:
            found.append(m.group(1))
    return found


def _tax_component(lines: list[str], label: str) -> tuple[float | None, float | None]:
    """(amount, rate%) for a labelled tax line, e.g. "CGST (9%): 5,400".
    The rate is read from the "(9%)" on the same line, if present."""
    for ln in lines:
        low = ln.lower()
        idx = low.find(label)
        if idx < 0:
            continue
        rate: float | None = None
        rm = re.search(r"\(?\s*(\d+(?:\.\d+)?)\s*%", ln[idx:idx + 14])
        if rm:
            try:
                rate = float(rm.group(1))
            except ValueError:
                rate = None
        amts = _amounts_after(ln, idx + len(label))
        if amts:
            return amts[0], rate
    return None, None


def extract_fields(text: str, ocr_confidence: float | None = None,
                   word_pages: list[list[dict]] | None = None,
                   profile: str = "generic") -> dict[str, Any]:
    """Extract invoice fields from OCR text. Returns dict with None for missing.

    `word_pages` are RapidOCR word boxes (per page) when available; they let
    the line-item table be parsed by column position. Digital PDFs have no
    OCR boxes, so they keep the flattened-line path.
    `profile` ("india" / "nigeria" / "generic") only changes which
    tax-ID/tax-split rules are applied; the generic regexes run for
    every profile, so a profile never hides a field another profile
    would have found.
    """
    profile, _prof = get_profile(profile)
    t = text or ""
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]

    # --- vendor: first line that looks like a company name (not a label) ---
    # Strict pass first: a real company line has >=2 words made of letters
    # only (length >= 3) and no digits. That skips handwritten scribbles
    # and OCR noise at the top of a scan ("Aio3e q H" from a handwritten
    # "A03041") which the loose rule used to accept as the vendor.
    # Fallback to the loose rule if no line qualifies (single-word vendor).
    def _vendor_candidate(ln: str) -> bool:
        # A vendor line is never a registration / tax-id / heading line:
        # "Company Reg No. :75495-W" and "GSTID No:... TAX INVOICE" were
        # both picked as the vendor on real receipts.
        if re.search(r"reg\s*\.?\s*n[0o]|gst|cst|tax\s*invoice|taxinv|company\s+reg", ln, re.I):
            return False
        # A "SYNTHETIC SAMPLE" disclaimer line is not a vendor, even
        # though it is made of letters-only words.
        if re.search(r"synthetic|sample invoice|not a real", ln, re.I):
            return False
        if re.match(r"^(invoice|inv[o0]ice|receipt|document|doc|bill|date|dale|data|po|phone|email|address|salesperson|cashier)", ln, re.I):
            return False
        words = [w for w in re.split(r"\s+", ln) if w]
        # Trailing OCR punctuation ("VENDOR!") must not disqualify a word:
        # strip it before the letters-only test (the vendor value itself
        # is cleaned the same way below).
        clean = [re.sub(r"[^A-Za-z]+$", "", w) for w in words]
        return sum(1 for w in clean if re.fullmatch(r"[A-Za-z]{3,}", w)) >= 2

    vendor = None
    for ln in lines[:8]:
        if _vendor_candidate(ln):
            vendor = re.sub(r"\s+", " ", ln)[:200]
            break
    if vendor is None:
        for ln in lines[:6]:
            if re.search(r"reg\s*\.?\s*n[0o]|gst|cst|tax\s*invoice|taxinv|company\s+reg", ln, re.I):
                continue
            if re.match(r"^(invoice|inv[o0]ice|receipt|document|doc|bill|date|dale|data|po|phone|email|address|salesperson|cashier)", ln, re.I):
                continue
            if len(ln) >= 3 and re.search(r"[A-Za-z]{3,}", ln):
                vendor = re.sub(r"\s+", " ", ln)[:200]
                break
    if vendor:
        # Strip trailing OCR noise, e.g. "ANONYMISED VENDOR} ." -> the
        # name, not the stray punctuation. Only trailing chars that can
        # never end a company name are removed.
        vendor = re.sub(r"[\s\}\{\)\]\.,;:\"'\-!]+$", "", vendor).strip()
        # On a two-column header the OCR line can carry the start of the
        # next field ("Shree Stores Involce Date: 27Nov2025"). The vendor
        # is the part before that label, not the label or its value.
        vendor = re.split(
            r"\s+(?=(?:invoice|involce|inv[0o]ice|inv\s*no|date|dale|data|"
            r"bill\s*to|gstin|gst\s*no|po\s*no|place\s+of\s+supply)\b)",
            vendor, maxsplit=1, flags=re.I)[0].strip()
        vendor = re.sub(r"[\s\}\{\)\]\.,;:\"'\-!]+$", "", vendor).strip()

    # Invoice number. accept the labels real receipts actually use:
    # "DOC NO.", "BILL#:", "Inv No.:", "INVNO:", "Tax Inv0ice No:"
    # (OCR reads 'o' as '0' and 'i' as '1' in "Bill"), and a number with
    # one internal space ("CG 10217"). The captured token is stripped of
    # spaces afterwards; a date-like token is never an invoice number.
    def _invoice_number(text_: str) -> str | None:
        # Same-line only: \s in the separators used to let the pattern
        # span newlines, so a bare heading ("TAX INVOICE-") captured the
        # next line's item text as the invoice number. Separators here
        # are spaces/tabs only; the value must be on the label's line.
        # The label keyword must be a whole word (or glued to its
        # "No" suffix, "INVNO:"). without that, the OCR-tolerant
        # "Bill" spelling B[i1][l1][l1] matches the tail of a GSTIN
        # ("29BBBBB1111B1ZJ" -> "B111" read as "Bill", invoice number
        # "1B1ZJ"). The lookahead after the keyword requires a word
        # boundary or the No/number/# suffix that follows a real label.
        rx = re.compile(
            r"\b(?:invoice|inv[o0]ice|involce|receipt|document|doc|b[i1][l1][l1]|inv)"
            r"(?=\b|no\.?|number|#|ref)"
            r"[ \t]*(?:no\.?|number|#|ref)?[ \t]*[^A-Za-z0-9\n]{0,5}[ \t]*"
            r"([A-Za-z0-9]{1,4}(?:[ \t]?[A-Za-z0-9\-/])*\d[A-Za-z0-9\-/]*)", re.I)
        for m in rx.finditer(text_):
            tok = re.sub(r"\s+", "", m.group(1)).strip(".,;:")
            # A printed date is never the invoice number. Photos print it
            # without separators ("25Aug2026"), and OCR puts it next to
            # the label when the right-hand meta block is misaligned, so
            # it has to be rejected by value, not by shape alone.
            if not tok or _DATE_TOKEN_RX.fullmatch(tok) or _parse_date_token(tok):
                continue
            if len(tok) < 3:
                continue
            return tok
        return None

    invoice_number = _invoice_number(t)
    # Photographed headers: recover the pairing from the boxes when the
    # flattened text lost it (or produced a date instead of the number).
    if word_pages and (invoice_number is None or _parse_date_token(invoice_number)):
        _paired = _value_right_of_label(
            word_pages,
            re.compile(r"(?:invoice|involce|inv[0o]ice|inv)\s*"
                       r"(?:no|num|number|#)\.?|inv\s*no", re.I),
            lambda s: (3 <= len(s) <= 24
                       and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9\-/_.]*", s) is not None
                       and any(c.isdigit() for c in s)
                       and _parse_date_token(s) is None
                       and _DATE_TOKEN_RX.fullmatch(s) is None))
        if _paired:
            invoice_number = re.sub(r"\s+", "", _paired)
    po_number = _first(
        re.compile(r"(?:P\.?\s?O\.?|purchase\s+order)\s+(?:no\.?|number|#)\s*[:\-#]?\s*([A-Za-z0-9][A-Za-z0-9\-/]*\d[A-Za-z0-9\-/]*)", re.I), t)
    # Tax id: TIN / Tax ID, but also GST No / VAT ID / GSTIN, e.g.
    # "GST NO : 000123456789" on a Malaysian simplified tax invoice.
    # Forms seen on real receipts: "GST REG NO.", "GST ID NO:", "GSTID",
    # "CST Reg No.", "GST I0 :" (ID misread as I0), "GST N0:" (O as 0).
    # The number must be 8-12 digits: a 13-digit barcode is never a TIN.
    def _tin(text_: str) -> str | None:
        rx = re.compile(
            r"(?:GST|CST)\s*(?:REG\s*\.?\s*N[O0]\.?|I[0O]|ID\s*(?:N[O0]\.?)?|N[O0]\.?|IN)?"
            r"\s*[:\-]?\s*([0-9][0-9\-]{7,12})"
            r"|(?:GSTIN|TIN|Tax\s*(?:ID|Identification|No\.?)(?:\s*No\.?)?)"
            r"\s*[:\-]?\s*([0-9][0-9\-]{7,12})", re.I)
        for m in rx.finditer(text_):
            tok = next((g for g in m.groups() if g), None)
            if not tok:
                continue
            digits = re.sub(r"\D", "", tok)
            if 8 <= len(digits) <= 12:
                return tok.strip()
        # TIN written as "Tax ID (TIN): 12345678-0001".
        tin2 = _first(re.compile(r"\(TIN\)\s*[:\-]?\s*([0-9][0-9\-]{7,12})", re.I), text_)
        if tin2:
            return tin2
        # Last resort: a lone 12-digit number that is not the invoice
        # number and not part of a longer number is a GST number on these
        # receipts ("GST Re9 40. :001948532736". the label itself is
        # garbled beyond pattern-matching, the number is not).
        for m in re.finditer(r"(?<![0-9])([0-9]{12})(?![0-9])", text_):
            if invoice_number and m.group(1) in re.sub(r"\D", "", invoice_number):
                continue
            return m.group(1)
        return None

    tin = _tin(t)

    # --- Indian GSTIN (supplier first, buyer second) -------------------
    # A GSTIN is the tax ID on an Indian invoice. If one is printed it
    # IS the tin: a 12-digit Malaysian GST number is never a GSTIN, and
    # a GSTIN that fails its checksum is reported as such (gstin_valid
    # False) rather than silently dropped. dropping it would hide a
    # mistyped tax ID from compliance. OCR confusion inside the PAN
    # segment is NOT auto-corrected: a corrected GSTIN would be an
    # invented tax ID.
    _gstins = _gstin_tokens(t)
    # The buyer's GSTIN is identified by its line label first ("Buyer
    # GSTIN", "Billed To", "Consignee"), because the supplier GSTIN is
    # the mandatory one: if only the buyer GSTIN is printed, the
    # supplier GSTIN is MISSING. the buyer number must not be promoted
    # to supplier and pass the GSTIN check.
    buyer_gstin: str | None = None
    for _line in lines:
        if re.search(r"buyer|billed\s*to|bill\s*to|consignee|customer", _line, re.I):
            for _tok in _gstin_tokens(_line):
                if _tok not in _gstins:
                    continue
                buyer_gstin = _tok
                break
        if buyer_gstin:
            break
    _supplier_gstins = [g for g in _gstins if g != buyer_gstin]
    gstin: str | None = _supplier_gstins[0] if _supplier_gstins else None
    gstin_valid: bool | None = None
    if gstin is not None:
        gstin_valid, _ = validate_gstin(gstin)
        tin = gstin

    def _date(label: str) -> str | None:
        rx = re.compile(
            label + r"\s*[:\-]?\s*(" + _DATE_TOKEN_RX.pattern + r")", re.I)
        for m in rx.finditer(t):
            raw = re.sub(r"\s+", " ", m.group(1)).strip()
            parsed = _parse_date_token(raw)
            if parsed:
                return parsed
            # A printed but impossible date ("99/99/2026") is kept as
            # text: compliance reports it as an invalid date rather
            # than as a missing one.
            if _DATE_TOKEN_RX.fullmatch(raw):
                return raw
        return None

    # "data" and "dale" are common OCR misreads of "date".
    invoice_date = _date(r"(?:invoice\s+)?(?:date|data|dale)")
    due_date = _date(r"(?:due\s+date|payment\s+due|pay\s+by)")

    # Photographed header: if the label/text pass found no date, read the
    # label box and take the date box printed to its right.
    if invoice_date is None and word_pages:
        _paired = _value_right_of_label(
            word_pages,
            re.compile(r"(?:invoice\s*)?(?:date|data|dale)\b", re.I),
            lambda s: _parse_date_token(s) is not None)
        if _paired:
            invoice_date = _parse_date_token(_paired)

    # Bare-date fallback: many receipts print the date with no label at
    # all, as part of a timestamp ("28-04-1815:40", "09/05/20181:12:43PM").
    # Take the first date-like token in the text that is a real calendar
    # date. A year alone or an amount is never a date.
    if invoice_date is None:
        norm = re.sub(r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{4})(\d{1,2}:)", r"\1 \2", t)
        norm = re.sub(r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2})(\d{2}:)", r"\1 \2", norm)
        for ln in norm.splitlines():
            if re.search(r"print|closed|server", ln, re.I):
                continue
            for m in _DATE_TOKEN_RX.finditer(ln):
                parsed = _parse_date_token(m.group(0))
                if parsed:
                    invoice_date = parsed
                    break
            if invoice_date:
                break

    # Currency from the document, not assumed. ₹/INR/Rs is Indian
    # Rupee; RM/MYR is Malaysian Ringgit; ₦/NGN is Naira, $ is USD.
    # The active profile is only a fallback: a document that prints
    # its own currency always wins over the profile default.
    _upper = t.upper()
    if "₹" in t or re.search(r"\bINR\b", _upper) or re.search(r"\bRs\.?\s*\d", t):
        currency = "INR"
    elif "₦" in t or "NGN" in _upper:
        currency = "NGN"
    elif re.search(r"\bRM\b", _upper) or "MYR" in _upper:
        currency = "MYR"
    elif "$" in t:
        currency = "USD"
    else:
        currency = _prof["currency"] if profile in ("india", "nigeria") else None

    # Place of supply (India): "Place of Supply: Karnataka (29)".
    # Decides CGST+SGST (same state as supplier) vs IGST (other state).
    place_of_supply: str | None = None
    for _ln in lines:
        if "place of supply" in _ln.lower():
            _after = re.split(r"[:\-]", _ln, maxsplit=1)[-1].strip()
            _after = re.sub(r"\(.*?\)", "", _after).strip(" .,;:")
            if _after:
                place_of_supply = _after
            break

    # Amounts: per-line first (the label and the amount share a line on
    # real receipts), with a maths-consistent choice when several
    # candidates exist, then the GST-summary table, then the old
    # whole-text regex as a last resort. The fallback below is guarded:
    # a candidate must look like money, and a bare long integer (barcode,
    # tax number, phone number, year) is never a total.
    total = _total_from_lines(lines)
    vat_cands = _vat_candidates(lines)
    summary_vat, summary_amt = _vat_from_gst_summary(lines)
    if summary_vat is not None and summary_vat not in vat_cands:
        vat_cands.append(summary_vat)
    sub_cands = _subtotal_candidates(lines)
    vat_amount = _pick_vat(vat_cands, sub_cands, total)
    subtotal = _pick_subtotal(sub_cands, vat_amount, total)
    if subtotal is None and summary_amt is not None:
        # No labelled subtotal: the GST-summary amount is the ex-GST
        # amount ("SR 6 28.30 1.70" -> subtotal 28.30, VAT 1.70).
        subtotal = summary_amt
    if subtotal is None:
        subtotal = _label_amount(t, "subtotal")
    if vat_amount is None:
        vat_amount = _label_amount(t, "vat")
        if vat_amount is not None and vat_amount >= 1_000_000:
            vat_amount = None  # a tax number read as an amount
        elif (vat_amount is not None and subtotal is not None and total is not None
              and abs(subtotal + vat_amount - total) > 1.0):
            # Last-resort VAT that breaks the maths is a misread label
            # ("Total Exol.or GST 98.11" read as VAT 98.11). keep None
            # rather than a confidently wrong tax amount.
            vat_amount = None
    if total is None:
        total = _label_amount(t, "total")
    # Fallback (guarded): only if no "Total" label matched. The old
    # fallback. largest money-like number. picked up barcodes / GST
    # numbers (13-digit integers like 9555752615725) and returned
    # ~₦9.9 trillion as the total. The fallback is now much stricter:
    # a candidate must be *shaped* like money (thousands separators or a
    # 1-2 digit decimal part), sit under 10,000,000, and must not be a
    # bare long integer. If nothing qualifies the total stays None and
    # compliance reports a WARN instead of a guessed number.
    if total is None:
        candidates = []
        for m in _STRICT_MONEY_RE.finditer(t):
            a = _clean_amount(m.group(0))
            if a is not None and 0 < a < 10_000_000:
                candidates.append(a)
        total = max(candidates) if candidates else None

    # --- Indian GST split ------------------------------------------------
    # CGST / SGST / IGST are labelled amounts, not a single "VAT".
    # Intra-state: CGST + SGST = total GST, each half the rate.
    # Inter-state: IGST alone at the full rate. A "Total GST" line is
    # the sum, never a component. If the split is absent (Nigeria /
    # generic receipts) these stay None and vat_amount is the tax.
    cgst_amount, cgst_rate = _tax_component(lines, "cgst")
    sgst_amount, sgst_rate = _tax_component(lines, "sgst")
    igst_amount, igst_rate = _tax_component(lines, "igst")
    if cgst_amount is not None or sgst_amount is not None or igst_amount is not None:
        _split_total = sum(v or 0 for v in (cgst_amount, sgst_amount, igst_amount))
        if vat_amount is None and _split_total > 0:
            vat_amount = _split_total
        elif vat_amount is not None and _split_total > 0 \
                and abs(_split_total - vat_amount) > 1.0 and igst_amount in (None, 0):
            # The labelled split disagrees with the "Total GST" line by
            # more than round-off: trust the split (it names the heads)
            # only when it reconciles with subtotal + split == total.
            if subtotal is not None and total is not None \
                    and abs(subtotal + _split_total - total) <= 1.0:
                vat_amount = _split_total
    gst_rate: float | None = None
    if igst_amount is not None and igst_amount > 0 and igst_rate is not None:
        gst_rate = igst_rate
    elif cgst_rate is not None:
        gst_rate = round(cgst_rate * 2, 2)
    elif igst_rate is not None:
        gst_rate = igst_rate


    # --- line items: rows like "Steel pipes  10  25,000  250,000" ---
    # Preferred path: the OCR word boxes, parsed as qty | unit | amount
    # columns (handles the very common "description on the next line"
    # receipt layout). Falls back to the line regex for digital PDFs and
    # any page where no table row was recognised.
    line_items: list[dict[str, Any]] = _items_from_word_pages(word_pages)
    # Tolerant of OCR noise: a "=" where a space should be ("1 = 35.00"),
    # and trailing stray punctuation ("170.0 .").
    item_rx = re.compile(
        r"^(.{3,60}?)\s+(\d+(?:\.\d+)?)\s+(?:x\s+|=+\s+)?([\d,\.Ool]+)\s+([\d,\.Ool]+)[\s\.\,]*$"
    )
    for ln in lines if not line_items else []:
        # A GST/tax summary block at the end of the document is not line
        # items. its rows ("SR 6 313.50 18.81") would otherwise be parsed
        # as items and corrupt the line-item sum check.
        if re.search(r"gst\s+summary|tax\s+summary", ln, re.I):
            break
        # HSN/SAC code in the row ("Laptop computer HSN 8471 2 ..."):
        # strip it before the row regex (8471 is not the quantity) and
        # record it on the item.
        _ln_hsn: str | None = None
        _m_hsn = re.search(r"\bHSN\s*[:\-]?\s*(\d{4,6})\b", ln, re.I)
        _ln2 = ln
        if _m_hsn:
            _ln_hsn = _m_hsn.group(1)
            _ln2 = re.sub(r"\bHSN\s*[:\-]?\s*\d{4,6}\b", "", ln, flags=re.I)
        m = item_rx.match(_ln2)
        if m and not re.search(r"total|subtotal|vat|tax|balance|amount due", ln, re.I):
            amount = _clean_amount(m.group(4))
            if amount is not None:
                _desc = m.group(1).strip()
                _qty_raw = m.group(2)
                _qty = float(_qty_raw)
                _unit = _clean_amount(m.group(3))
                if _ln_hsn is None and _unit is not None and abs(
                        _qty * _unit - amount) > max(1.0, 0.02 * amount) \
                        and re.fullmatch(r"\d{5,7}", _qty_raw):
                    # OCR glue in the flattened text: "94014" is HSN
                    # 9401 + qty 4. Split only on a maths match.
                    for _hsn_len in (4, 6):
                        _q = _qty_raw[_hsn_len:]
                        if _q and abs(float(_q) * _unit - amount) <= max(1.0, 0.02 * amount):
                            _ln_hsn = _qty_raw[:_hsn_len]
                            _qty = float(_q)
                            break
                if _ln_hsn is None:
                    # "Laptop computer 8471 2 25,000 50,000": the HSN
                    # rides at the end of the description. Only claim
                    # it when qty x unit == amount, so a trailing item
                    # code on a non-reconciling row is not mislabelled.
                    _m_tail = re.search(r"(\d{4,6})\s*$", _desc)
                    if _m_tail and _unit is not None and abs(
                            _qty * _unit - amount) <= max(1.0, 0.02 * amount):
                        _ln_hsn = _m_tail.group(1)
                        _desc = re.sub(r"\s*\d{4,6}\s*$", "", _desc)
                line_items.append({
                    "description": _desc,
                    "hsn": _ln_hsn,
                    "qty": _qty,
                    "unit_price": _clean_amount(m.group(3)),
                    "amount": amount,
                    "amount_uncertain": False,
                })

    bank_details = None
    bank_m = re.search(r"(bank.{0,200})", t, re.I | re.S)
    if bank_m:
        bank_details = re.sub(r"\s+", " ", bank_m.group(1)).strip()[:500]

    fields: dict[str, Any] = {
        "vendor": vendor,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "due_date": due_date,
        "po_number": po_number,
        "tin": tin,
        "currency": currency,
        "subtotal": subtotal,
        "vat_amount": vat_amount,
        "total": total,
        "line_items": line_items,
        "bank_details": bank_details,
        # Indian GST split (None when the document has no split):
        # vat_amount is always the TOTAL tax, so existing maths works.
        "cgst_amount": cgst_amount,
        "sgst_amount": sgst_amount,
        "igst_amount": igst_amount,
        "cgst_rate": cgst_rate,
        "sgst_rate": sgst_rate,
        "igst_rate": igst_rate,
        "gst_rate": gst_rate,
        "gstin": gstin,
        "gstin_valid": gstin_valid,
        "buyer_gstin": buyer_gstin,
        "place_of_supply": place_of_supply,
        "hsn_codes": sorted({i.get("hsn") for i in line_items if i.get("hsn")}),
        "profile": profile,
    }
    required = ["vendor", "invoice_number", "invoice_date", "po_number", "tin", "total"]
    fields["missing_fields"] = [k for k in required if not fields.get(k)]
    fields["ocr_confidence"] = ocr_confidence
    fields["low_confidence"] = bool(ocr_confidence is not None and ocr_confidence < 60)
    return fields
