# Invoice OCR + RAG — extraction you can audit

Upload a scanned invoice, get structured fields, a compliance verdict, and a
grounded answer with citations. Runs locally. **Every number below is measured,
not claimed — and the app reports its own uncertainty instead of inventing a value.**

This is the thing most invoice-extraction demos get wrong. They fill every field,
because an empty field looks broken. Here an unreadable field stays `null`, the
per-line OCR confidence is shown, and a document that fails its own arithmetic is
held for review rather than passed. For a finance workflow, a wrong number is worse
than a missing one.

**Stack:** Python 3.11+ · FastAPI · LangChain · Chroma · Gemini 2.5 Flash (optional) · RapidOCR (ONNX, bundled) · SQLite

![Uploading a scanned GST invoice and reading the compliance verdict](docs/demo.gif)

*Recorded from the running app, no key configured. A 200-DPI scan of the included
sample invoice: RapidOCR at 99.1 confidence, every field read, all 11 checks pass,
`APPROVED` risk 0.*

---

## Measured results

### Field extraction — 12 real scanned receipts (SROIE dataset)

RapidOCR, regex-only extraction, Gemini second pass **off**, generic profile.
Re-run the suite with `pytest -q`.

| Field | Correct | Rate |
|---|---|---|
| Total | 12 / 12 | **100%** |
| Date | 12 / 12 | **100%** |
| TIN / tax ID | 11 / 11 | **100%** |
| Subtotal | 9 / 9 | **100%** |
| VAT | 10 / 11 | 91% |
| Invoice number | 8 / 9 | 89% |
| Vendor | 7 / 12 | 58% |
| Line items | 18 / 35 | 51% |

Only 2 of 12 reach `APPROVED`; the rest sit at `REVIEW`. That is the design
working: single-item receipts have no parseable line-item table, so the line-item
sum cannot be verified, so the document is not auto-approved. The two field misses
are OCR misreads in the source text itself (a VAT of `5.89` read as `5.69`, an
invoice number's `S` read as `G`) — not extraction bugs.

**Denominators are real.** A field is only counted when the receipt actually
printed it, so `11/11` means eleven receipts printed a TIN and all eleven were read.

### Clean digital sample — Indian GST invoice

| Metric | Result |
|---|---|
| RapidOCR confidence | 99.1 |
| Fields extracted | all correct |
| Verdict | `APPROVED` |

### What it looks like

The result card, from the capture above — verdict, risk meter, GST split, and the
per-check table with the actual arithmetic in the detail column:

![Result card: APPROVED, risk 0, GST split and the 11-check table](docs/result.png)

Ask the invoice a question. With no API key the answer is extractive — quoted
lines with their chunk ids, never a fabricated LLM answer:

![Ask panel: extractive answer citing the chunks used](docs/ask.png)

Human corrections are a first-class flow. The form prefills with what was
extracted; saving it recomputes every check and writes an audit diff:

![Correction form prefilled with extracted values](docs/correction.png)

### Test suite

**117 passed, 1 skipped** — extraction, GSTIN/GST arithmetic, HSN, rotation
handling, RAG fallbacks, and a full end-to-end upload. Offline and deterministic,
except the one skip that needs a live Gemini key.

---

## Correctness by design

These are the decisions that make the output trustworthy. They are the difference
between a demo and something you would put in front of an accountant.

**Missing stays missing.** The extractor returns `None`, never a plausible guess.
The optional Gemini second pass fills *only* fields regex missed and returns strict
JSON with `null` for anything it cannot find. Any value that breaks
`subtotal + tax = total` is rejected outright.

**Confidence is shown per upload.** Not a marketing accuracy figure — the actual
per-line engine confidence, averaged, alongside which engine ran.

**It does its own arithmetic.** 11 compliance checks (7 generic, 4 India-specific:
GSTIN validation, CGST+SGST vs IGST, GST rate, HSN). Risk score 0–100. Verdict:
`APPROVED` / `REVIEW` / `HOLD`.

**Rotation is detected geometrically, not by confidence.** RapidOCR reads a
90°-rotated page at 98% confidence while scrambling its reading order. Confidence
cannot catch this. Word geometry can, so a sideways page is retried.

**Two-column headers stay paired.** Label-left / value-right is standard on Indian
invoices, and flattening merges the whole band into one line — which used to attach
the date to the invoice number. The extractor reads the label box and takes the
value box printed to its right.

**Degrades honestly with no API key.** No `GEMINI_API_KEY`? Retrieval falls back to
BM25 and answers become *extractive* — the best-matching OCR lines, verbatim, with
their chunk ids, labelled `extractive-fallback`. Never a fabricated LLM answer.

**Nothing is hard-coded.** No secrets in the source; `.env` is gitignored and only
`.env.example` ships. No real company names, vendors, or client branding appear in
this repo — all sample data is synthetic or anonymised.

---

## Country profiles

The tax rules are not universal, so they are not hardcoded. The active profile is
shown in the UI and stamped on every upload.

| Profile | Rules |
|---|---|
| `india` (default) | GSTIN validation, CGST+SGST vs IGST, GST rate, HSN codes, INR |
| `nigeria` | VAT 7.5%, Naira, TIN |
| `generic` | No country-specific checks |

Malaysian GST labels (`TOTAL INCL. GST`, `GST REG NO`) still parse under `generic`.
They are not Indian labels and are correctly not applied under `india`.

---

## Run it

```bash
git clone https://github.com/MetriSomesh/invoice-ocr-rag-mvp
cd invoice-ocr-rag-mvp
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # optional: add GEMINI_API_KEY for LLM answers
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. Generate a synthetic sample invoice:

```bash
python scripts/generate_sample_invoice.py
```

The app runs fully without an API key. RapidOCR ships its own models; no system
binaries required. Poppler is optional (PyMuPDF renders PDFs without it).

---

# Reference



## Tech stack (all actually wired)

| Layer | Tech |
|---|---|
| API | Python 3.11+, FastAPI + Uvicorn (`app/main.py`) |
| RAG | LangChain (`langchain`, `langchain-community`, `langchain-chroma`, `langchain-google-genai`): layout-aware chunking, Chroma vector store (`./chroma_db`), Gemini LLM answers with citations |
| Embeddings | Google Generative AI `models/text-embedding-004` (primary); `sentence-transformers` local fallback if no key |
| LLM | Google Gemini `gemini-2.5-flash` (configurable via `LLM_MODEL` in `.env`) |
| Database | SQLite + SQLAlchemy (`invoice-ocr-rag.db`): invoices, extracted fields, chunks, compliance checks, audit trail |
| OCR, camera scans | **RapidOCR** (PP-OCRv4 det+rec via ONNX, bundled models). It is the only OCR engine in this app. No fallback engine exists. |
| OCR, digital PDFs | PyMuPDF text layer first; OCR only if the text layer is empty/short |
| Extraction | Regex + layout-aware chunking (`app/extract.py`, `app/chunking.py`) |
| Compliance | 11 checks in `app/compliance.py` (7 generic + 4 India-only: GSTIN, GST maths, GST rate, HSN), risk 0 to 100, verdict APPROVED / REVIEW / HOLD |
| UI | FastAPI-served static page (`app/static/`). upload, results, RAG ask, raw OCR text, audit download |

## 1. Install system dependencies (Poppler, optional)

RapidOCR ships its models in the pip package and needs no system binaries.
PDF pages are rendered by PyMuPDF. Poppler is only used as an alternate
PDF renderer when it is installed; the app works without it.

**macOS (Homebrew), optional:**
```bash
brew install poppler
```

**Windows, optional:**
Poppler: https://github.com/oschwartz10612/poppler-windows/releases. Unzip, add its `bin\` folder to PATH (or set `POPPLER_PATH=...` in `.env`).
## 3. Upload a camera-scanned PDF (the real test)

1. Photograph / scan a paper invoice with your phone camera, straight-on,
 good light, whole page in frame. Save/export as **PDF** (or JPG/PNG).
2. In the UI, drop the file (or Browse), optionally enter the **expected PO
 total** in ₹ (India default; the invoice's own currency otherwise, this
 enables the PO-variance check), then **Process invoice**. The country
 profile selector above the upload defaults to India; switch it to
 Nigeria or Generic before uploading a non-Indian invoice.
3. Camera scans take 10 to 30 s: each page is rendered at 300 DPI and OCR'd.
4. Check the result:
 - **OCR method** shows `camera-scan-ocr` (not `digital-pdf-text`), the
 engine that ran (RapidOCR) and a confidence %, the engine's mean
 per-line confidence.
 - **Show raw OCR text**. Verify exactly what was read. If a field is
 wrong in the raw text, the extracted field will be wrong too; that is
 honest, not a bug to hide.
 - **Missing fields** are listed, never invented. Low confidence (<60%)
 adds +10 to the risk score.
 - **Ask the invoice**: type a question, e.g. *"What is the VAT amount
 and is the PO total matched?"* The answer cites the chunks used.

A test file is included: generate it with
`python scripts/generate_sample_invoice.py` →
`samples/sample-invoice-INV-2026-001.pdf` (digital PDF with a text layer)
and `samples/scanned-invoice-INV-2026-001.pdf` (the same invoice rendered
as an image-only PDF, good for the camera-scan path; print and photograph
the digital one to test a real phone photo). Both are SYNTHETIC samples
(see §3a for the exact ground truth).

## 3a. India GST profile (default)

**Rules, with sources.** A GST Tax Invoice (CGST Act 2017 s.31, Rule 46 of
the CGST Rules 2017) must carry: supplier name/address/GSTIN; a consecutive
invoice number (≤16 chars, unique per financial year); invoice date;
recipient name/address/GSTIN (B2B); HSN/SAC; description, quantity, unit;
taxable value; GST rate and amount split CGST+SGST (intra-state) or IGST
(inter-state); total; place of supply; reverse-charge flag. Sources:
https://www.csv2invoice.com/country/india/,
https://www.businesssoftware.co.in/blog/what-must-a-gst-invoice-contain.

**GSTIN format (15 chars):** 2-digit state code (01 to 38, 97) + 10-char PAN
(5 letters, 4 digits, 1 letter) + 1 entity number + fixed `Z` + 1 check
digit (Luhn mod-36). The validator (`app/profiles.py`) checks the state
code, the PAN pattern, the `Z` and the check digit. It does NOT check
registration: a format-valid GSTIN is not a registered GSTIN; only the
GST portal's Search Taxpayer can say that. Sources:
https://www.godrejcapital.com/media-blog/knowledge-centre/what-is-gst-number,
https://www.primoerp.com/tools/gstin-validator.

**Maths:** intra-state, taxable + CGST + SGST = total; inter-state, taxable + IGST = total. CGST rate == SGST rate intra-state, each half the
GST rate. Tolerance 1.00 (round-off). Sources:
https://www.readybooks.ai/gst-calculator,
https://www.criply.co/blog/india-gst-calculator-guide.

**GST 2.0 (from 22 Sep 2025):** slabs are 0% / 5% / 18% / 40%. 12% and
28% are abolished for new supplies and are accepted only as legacy rates
(documents dated before 22 Sep 2025). a 12%/28% rate on a new invoice is
flagged INFO, an unknown rate (e.g. 33%) is flagged WARN.

**Checks (india profile only):** `gstin_valid` (blocker, 20), GSTIN
present and format-valid; `gst_maths` (blocker, 25), the CGST+SGST or
IGST split reconciles with the total; `gst_rate_consistent` (5), CGST
== SGST, rate known, legacy flagged; `hsn_present` (5), HSN on line
items (WARN if missing, not FAIL). A Nigerian-style invoice (VAT 7.5%,
TIN, no GSTIN) correctly FAILS under the india profile. switch the
profile to `nigeria` for it. The generic profile runs none of these.

**Sample ground truth (synthetic, labelled on the PDF):** vendor Sample
Traders Pvt. Ltd., Bengaluru, Karnataka 560001; supplier GSTIN
`29AAAAA0000A1ZY` (29 Karnataka, PAN AAAAA0000A, check digit Y, computed,
not registered); buyer Sample Buyers Pvt. Ltd., buyer GSTIN
`29BBBBB1111B1ZJ`; place of supply Karnataka (29), intra-state; Invoice
No `INV-2026-001`, Date 17/11/2026, PO No PO-2026-114; Laptop computer,
HSN 8471, 2 × ₹25,000 = ₹50,000; Office chair, HSN 9401, 4 × ₹2,500 =
₹10,000; taxable value ₹60,000; CGST 9% ₹5,400; SGST 9% ₹5,400; Total
GST 18% ₹10,800; IGST ₹0; Grand Total ₹70,800. "Sample Traders" is the
conventional fictional placeholder used by accounting tools for sample
data. No real company, address or GSTIN is used anywhere.

**Measured (2026-11-18, this VM, RapidOCR, regex only, Gemini toggle
OFF):** digital sample, all fields correct, all 11 checks PASS,
APPROVED risk 0. Scanned (rendered 200-DPI image-only PDF) sample, RapidOCR confidence 99.1, all header fields correct (GSTIN valid,
CGST/SGST/total correct), both line items with HSN, APPROVED risk 0.
One genuine OCR behaviour was fixed while measuring it: on the scan,
"Office chair 9401 4" glued into "94014"; the parser now splits a
5 to 7-digit token into HSN + qty only when qty × unit == amount, so a
real 5-digit code that does not reconcile is never split.

**Switching profile:** `COUNTRY_PROFILE=india|nigeria|generic` in `.env`
(default `india`), the profile selector in the UI, or the `profile` form
field / query param on `POST /upload` (unknown value → 400). `/health`
reports the active profile and the available ones. Nigeria keeps VAT
7.5%, Naira ₦, TIN patterns and its VAT maths; the old Naira sample
(INV-9912, total 1,343,750) is kept as a test fixture
(`tests/test_extraction.py::CLEAN_TEXT`) and still passes APPROVED under
`profile=nigeria`.

## 4. How OCR accuracy is reported

There is **no single claimed accuracy %** for this MVP. accuracy depends
on the scan. What you get per upload:

- **Digital PDF:** text layer, effectively exact (no OCR error).
- **Camera scan:** per-line confidence (RapidOCR), averaged and shown on
 the result with the engine that ran. Clean, straight, well-lit print
 typically reads well; blur, tilt, shadows, handwriting and crumpled
 paper drop confidence and lose fields. The app shows that instead of
 guessing.
- **Which engine?** **RapidOCR** is the only OCR engine. If it is not
 installed the upload fails with a clear error naming
 `rapidocr-onnxruntime`. On the rendered 200-DPI scan of the Indian
 sample, RapidOCR read every field correctly (99.1 confidence) and
 returned APPROVED. RapidOCR reads the rendered page directly; there is
 no preprocessing step that rewrites the image before OCR.
- **Phone photos:** the EXIF orientation the camera stored is applied
  before OCR (`ImageOps.exif_transpose`), and a page photographed or
  scanned sideways is detected from its word geometry (vertical boxes,
  one very long line) and retried at 90 / 270 degrees. Confidence
  cannot detect this: RapidOCR reads a 90-degree page at 98% while
  scrambling its reading order. An upright page pays no extra pass.
- **Two-column headers:** labels left, values right is common on Indian
  invoices. Flattened OCR text merges a whole band into one line, which
  used to attach the date to the invoice number. The extractor now
  reads the label box and takes the value box printed to its right, so
  `Invoice No.: 202627/01712` stays paired on a photo. Dates printed
  without separators (`25Aug2026`, `27 Nov 2025`) are parsed too.
- **Line items:** parsed from OCR word boxes by column position
 (qty / unit price / amount), so a receipt that prints the description on
 the line *below* the numbers still parses. An amount read without a
 decimal point (`2400` where the rest of the document uses `24.00`) is kept
 as read, but excluded from the line-item sum and named in the check detail
 rather than turning a clean receipt into a FAIL.
- **Gemini second pass (optional, OFF by default):** regex is the anchor;
 when enabled, Gemini reads the OCR text and fills *only* the fields regex
 missed (or marked uncertain), returning strict JSON with `null` for
 anything it cannot find. It never invents a value, and any value that
 breaks subtotal + VAT = total is rejected. Toggle in three places, all
 wired together: `LLM_SECOND_PASS_ENABLED=false` in `.env`, the
 `use_llm_second_pass` form field / query param on `POST /upload`
 (per-upload override), and the "Gemini second pass" checkbox in the UI.
 It only runs when a `GEMINI_API_KEY` is configured. Otherwise the upload
 returns a warning and regex-only results. Every filled field is recorded
 in the audit trail (`llm_second_pass` event) and shown in the response
 (`llm_second_pass_used`, `llm_filled_fields`). The Gemini clients use
 REST transport, so they work behind proxies that block gRPC. One Gemini
 request per upload.
- **Measured, not claimed. 12 real scanned till receipts (SROIE dataset,
 RapidOCR, regex only, toggle OFF, generic profile):** total 12/12, VAT
 10/11, subtotal 9/9, TIN 11/11, invoice number 8/9, date 12/12, vendor
 7/12, line items 18/35. Only 2 of the 12 reach APPROVED. The rest sit
 at REVIEW because line items don't parse (single-item receipts) or don't
 sum, not because the header fields are wrong. The two remaining field
 misses are OCR misreads in the text itself (a VAT of 5.89 read as 5.69,
 an invoice number's S read as G), not extraction bugs. Re-run after the
 India refocus (2026-11-18): every field, verdict and risk identical. No
 regression. Malaysian GST labels
 (TOTAL INCL. GST, GST REG NO) still work under the generic profile; they
 are not Indian labels and are not applied under the india profile.
- **How to measure it yourself:** upload a scan whose true text you know,
 open *Show raw OCR text*, and compare character-by-character. The
 extraction unit tests (`tests/test_extraction.py`) verify the downstream
 logic on clean text: subtotal 1,250,000 + VAT 93,750 = total 1,343,750,
 PO variance, TIN, duplicate detection. run them with
 `python -m pytest tests/ -v`.

To improve a bad scan: re-photograph it straighter / brighter, or raise
`OCR_DPI=300` to `400` in `.env`. Handwriting is out of scope in this MVP.

## 5. API (for the call / for curl)

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Gemini / OCR engine / Poppler status + active country profile |
| POST | `/upload` | multipart `file` + optional `expected_po_total`, `profile` (india/nigeria/generic), `use_llm_second_pass` |
| GET | `/invoices` | list, newest first (empty = real empty state) |
| GET | `/invoices/{id}` | invoice + chunks + checks + review status |
| PATCH | `/invoices/{id}` | human correction of extracted fields; recomputes checks, audit diff |
| POST | `/invoices/{id}/review` | approve / reject with `{"status", "reviewer", "note"}` |
| DELETE | `/invoices/{id}` | delete one invoice (rows + stored file) |
| DELETE | `/invoices` | reset, delete all invoices |
| GET | `/invoices/{id}/raw-text` | raw OCR text |
| POST | `/invoices/{id}/ask` | `{"question": "..."}` → answer + citations |
| GET | `/invoices/{id}/audit` | JSON audit-trail download |
| GET | `/invoices/{id}/export.csv` | line items as CSV |
| GET | `/export/invoices.csv` | all invoices as CSV |

Checks that had nothing to check (no PO supplied, no due date printed)
return status `INFO`: shown in the UI, but they do not move the risk score
or the verdict. A receipt with no PO and no due date therefore reaches
`APPROVED, risk 0` when every substantive check passes; a real PO mismatch
still returns `HOLD`. A correction resets a prior approval to `pending`.

## 6. What needs your key / installs, and what works without them

- **Without `GEMINI_API_KEY`:** the app still runs. Embeddings fall back
 to `sentence-transformers` if installed, otherwise retrieval uses BM25;
 LLM answers fall back to an *extractive* answer (the best-matching OCR
 lines, verbatim, with their chunk ids, or an explicit "no line matches"
 when nothing does), labelled `extractive-fallback`. Never a fake LLM answer.
- **Without Poppler:** camera scans still work through RapidOCR
 (PyMuPDF renders the PDF); digital PDFs use the text layer.
- **No key is ever hard-coded.** `.env` is gitignored; only `.env.example`
 is in the repo.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `Poppler (pdftoppm) not found` | Set `POPPLER_PATH`, or ignore it. PyMuPDF renders the PDF when Poppler is absent |
| `RapidOCR not installed` | Install it: `pip install rapidocr-onnxruntime`. There is no other OCR engine. |
| OCR returns empty text | Scan is too dark/blurry. Re-photograph; check *raw OCR text* |
| `Gemini call failed` on Ask | Check `GEMINI_API_KEY` in `.env` and that the key is enabled for Gemini API; the UI falls back to extractive answers |
| `pip install` fails on `chromadb` / `sentence-transformers` | Use Python 3.11 or 3.12; on Apple Silicon make sure pip is up to date (`pip install -U pip`). `sentence-transformers` is heavy. You can comment it out of `requirements.txt` if you always use a Gemini key |
| Port 8000 busy | `uvicorn app.main:app --port 8001` |

## Project layout

```
app/main.py FastAPI app + all endpoints + UI serving
app/config.py .env settings (no secrets in code)
app/database.py SQLite engine / session
app/models.py Invoice / InvoiceChunk / ComplianceCheck / AuditEvent
app/ocr.py digital text layer + RapidOCR camera-scan OCR (only engine)
app/extract.py regex field extraction (None, never invented)
app/chunking.py layout-aware chunking (header/line_items/totals/tax/bank/terms)
app/profiles.py country profiles (india/nigeria/generic), GSTIN validation
app/compliance.py 11 checks (7 generic + 4 India-only), risk score, verdict
app/rag.py LangChain Chroma + Gemini, BM25 + extractive fallbacks
app/schemas.py Pydantic request/response models
app/static/ index.html / app.js / styles.css (UI)
docs/ demo.gif + screenshots, recorded from the running app
scripts/generate_sample_invoice.py sample PDF generator (reportlab)
tests/test_extraction.py pure-logic unit tests (offline)
tests/test_india.py GSTIN / CGST+SGST / IGST / HSN + India API tests
samples/ uploads/ chroma_db/ invoice-ocr-rag.db created at runtime
```

## License

[MIT](LICENSE)
