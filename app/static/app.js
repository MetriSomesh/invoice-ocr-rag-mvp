// Invoice Ledger front end. Calls the FastAPI backend; no fake data.
let currentId = null;
let pickedFile = null;

const $ = (id) => document.getElementById(id);
const drop = $("drop"), fileInput = $("fileInput");

$("browseBtn").onclick = () => fileInput.click();
fileInput.onchange = () => { pickedFile = fileInput.files[0]; $("dropLabel").textContent = pickedFile ? `Selected: ${pickedFile.name}` : "Drop a PDF, JPG or PNG here"; };
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); pickedFile = e.dataTransfer.files[0]; if (pickedFile) $("dropLabel").textContent = `Selected: ${pickedFile.name}`; };

// Verdict is word plus shape plus colour, never colour alone.
const VERDICT_SHAPE = { APPROVED: "■", REVIEW: "◆", HOLD: "▲" };
function badge(v) { const shape = VERDICT_SHAPE[v] || ""; return `<span class="badge ${v}">${shape ? shape + " " : ""}${v}</span>`; }
const REVIEW_SHAPE = { approved: "■", rejected: "▲", pending: "○" };
function reviewBadge(v) { const shape = REVIEW_SHAPE[v] || ""; return `<span class="badge ${v}">${shape ? shape + " " : ""}${v}</span>`; }
// INFO is shown, not scored: it gets the muted style, not the amber warning.
function cls(s) { return s === "PASS" ? "pass" : s === "FAIL" ? "fail" : s === "INFO" ? "info" : "warn"; }
// Currency comes from the document itself (extract.py). Never assume a symbol:
// a receipt in RM is RM, a US invoice is $, unknown is no symbol.
const CUR_SYMBOLS = { INR: "₹", NGN: "₦", MYR: "RM", USD: "$", EUR: "€", GBP: "£" };
function fmtMoney(v, cur) {
  if (v == null) return "Not found";
  const sym = CUR_SYMBOLS[cur] || (cur ? cur + " " : "");
  return `${sym}${Number(v).toLocaleString()}`;
}
function ocrLabel(d) {
  const engine = d.ocr_engine ? ` (${d.ocr_engine})` : "";
  return d.ocr_method + engine + (d.ocr_confidence != null ? `, ${d.ocr_confidence}% confidence` : "");
}
function setRisk(score) {
  const bar = $("riskBar");
  const fill = bar.querySelector(".risk-fill");
  const n = Number(score) || 0;
  fill.style.width = Math.min(100, Math.max(0, n)) + "%";
  bar.classList.toggle("warn", n >= 20 && n < 50);
  bar.classList.toggle("bad", n >= 50);
}
function showResult(d) {
  currentId = d.id;
  const card = $("resultCard");
  card.hidden = false; $("askCard").hidden = false;
  $("correctCard").hidden = false; $("reviewCard").hidden = false;
  card.classList.remove("reveal");
  void card.offsetWidth;
  card.classList.add("reveal");
  $("rVendor").textContent = d.vendor || "Not found in OCR text";
  $("rInv").textContent = d.invoice_number || "Not found";
  $("rTotal").textContent = fmtMoney(d.total, d.currency);
  $("rVerdict").innerHTML = badge(d.verdict);
  $("rRisk").textContent = `${d.risk_score} / 100`;
  setRisk(d.risk_score);
  $("rProfile").textContent = d.profile || "Not found";
  $("rGstin").textContent = d.gstin ? `${d.gstin}${d.gstin_valid === true ? " (valid format)" : d.gstin_valid === false ? " (INVALID format)" : ""}` : "Not found";
  $("rCgst").textContent = fmtMoney(d.cgst_amount, d.currency);
  $("rSgst").textContent = fmtMoney(d.sgst_amount, d.currency);
  $("rIgst").textContent = fmtMoney(d.igst_amount, d.currency);
  $("rOcr").textContent = ocrLabel(d);
  $("rLlm").textContent = d.llm_second_pass_used
    ? `used. Filled: ${(d.llm_filled_fields || []).join(", ") || "none"}`
    : (d.llm_warning ? `off. ${d.llm_warning}` : "off");
  $("rReview").innerHTML = d.review_status ? reviewBadge(d.review_status) : "Not found";
  $("checksBody").innerHTML = d.checks.map(c =>
    `<tr><td>${c.name}</td><td class="${cls(c.status)}">${c.status}</td><td>${c.detail}</td></tr>`).join("");
  // Prefill the correction form with the current extracted values.
  $("cVendor").value = d.vendor || ""; $("cInv").value = d.invoice_number || "";
  $("cDate").value = d.invoice_date || ""; $("cDue").value = d.due_date || "";
  $("cPo").value = d.po_number || ""; $("cTin").value = d.tin || "";
  $("cSubtotal").value = d.subtotal ?? ""; $("cVat").value = d.vat_amount ?? "";
  $("cTotal").value = d.total ?? ""; $("cGstin").value = d.gstin || "";
  $("cCgst").value = d.cgst_amount ?? ""; $("cSgst").value = d.sgst_amount ?? ""; $("cIgst").value = d.igst_amount ?? "";
  $("reviewStatus").textContent = d.reviewer ? `Reviewed by ${d.reviewer}${d.review_note ? ": " + d.review_note : ""}` : "";
}

$("uploadBtn").onclick = async () => {
  if (!pickedFile) { $("status").textContent = "Choose a PDF, JPG or PNG first."; return; }
  $("status").textContent = "Processing. OCR, extraction, chunking, compliance, indexing. Camera scans take 10 to 30 seconds.";
  $("uploadBtn").disabled = true;
  const fd = new FormData();
  fd.append("file", pickedFile);
  fd.append("use_llm_second_pass", $("llmToggle").checked ? "true" : "false");
  fd.append("profile", $("profileSel").value);
  const po = $("poTotal").value;
  if (po) fd.append("expected_po_total", po);
  try {
    const r = await fetch("/upload", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "Upload failed");
    showResult(d);
    $("status").textContent = d.index_warning || `Done. ${d.chunks_indexed} chunks indexed. Amount at risk: ${fmtMoney(d.amount_at_risk || 0, d.currency)}.` +
      (d.missing_fields?.length ? ` Missing fields: ${d.missing_fields.join(", ")}.` : "");
    loadList();
  } catch (e) { $("status").textContent = "Error: " + e.message; }
  $("uploadBtn").disabled = false;
};

$("rawBtn").onclick = async () => {
  if (!currentId) return;
  const d = await (await fetch(`/invoices/${currentId}/raw-text`)).json();
  $("rawPre").hidden = false;
  $("rawPre").textContent = `Method: ${d.ocr_method} | Engine: ${d.ocr_engine || "text layer"} | Confidence: ${d.ocr_confidence ?? "n/a (text layer)"}\n\n${d.raw_text || "(no text was read. Check the scan quality)"}`;
};
$("auditBtn").onclick = () => { if (currentId) window.open(`/invoices/${currentId}/audit`, "_blank"); };
$("csvBtn").onclick = () => { if (currentId) window.open(`/invoices/${currentId}/export.csv`, "_blank"); };
$("deleteBtn").onclick = async () => {
  if (!currentId || !confirm("Delete this invoice and its audit trail?")) return;
  const r = await fetch(`/invoices/${currentId}`, { method: "DELETE" });
  if (r.ok) {
    currentId = null;
    $("resultCard").hidden = true; $("askCard").hidden = true;
    $("correctCard").hidden = true; $("reviewCard").hidden = true;
    $("status").textContent = "Invoice deleted.";
    loadList();
  } else { $("status").textContent = "Delete failed: " + (await r.json()).detail; }
};
$("exportAllBtn").onclick = () => window.open("/export/invoices.csv", "_blank");
$("resetBtn").onclick = async () => {
  if (!confirm("Delete ALL invoices, chunks, checks and audit events?")) return;
  const r = await fetch("/invoices", { method: "DELETE" });
  const d = await r.json();
  $("status").textContent = `Reset done. ${d.deleted} invoice(s) deleted.`;
  currentId = null;
  $("resultCard").hidden = true; $("askCard").hidden = true;
  $("correctCard").hidden = true; $("reviewCard").hidden = true;
  loadList();
};

$("saveCorrectionBtn").onclick = async () => {
  if (!currentId) return;
  const num = (id) => { const v = $(id).value; return v === "" ? null : Number(v); };
  const body = {
    vendor: $("cVendor").value || null, invoice_number: $("cInv").value || null,
    invoice_date: $("cDate").value || null, due_date: $("cDue").value || null,
    po_number: $("cPo").value || null, tin: $("cTin").value || null,
    subtotal: num("cSubtotal"), vat_amount: num("cVat"), total: num("cTotal"),
    gstin: $("cGstin").value || null,
    cgst_amount: num("cCgst"), sgst_amount: num("cSgst"), igst_amount: num("cIgst"),
  };
  const r = await fetch(`/invoices/${currentId}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) { $("correctStatus").textContent = "Error: " + (d.detail || "Correction failed"); return; }
  const changed = Object.keys(d.changed || {}).join(", ");
  $("correctStatus").textContent = changed ? `Saved. Changed: ${changed}. New verdict: ${d.verdict} (risk ${d.risk_score}). Review reset to pending.` : "No changes. Values already match.";
  const fresh = await (await fetch(`/invoices/${currentId}`)).json();
  showResult(fresh);
  loadList();
};

async function review(status) {
  if (!currentId) return;
  const reviewer = $("reviewer").value.trim();
  if (!reviewer) { $("reviewStatus").textContent = "Enter your name as reviewer first."; return; }
  const r = await fetch(`/invoices/${currentId}/review`, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status, reviewer, note: $("reviewNote").value.trim() }) });
  const d = await r.json();
  if (!r.ok) { $("reviewStatus").textContent = "Error: " + (d.detail || "Review failed"); return; }
  $("reviewStatus").textContent = `Marked ${d.review_status} by ${d.reviewer}.`;
  const fresh = await (await fetch(`/invoices/${currentId}`)).json();
  showResult(fresh);
  loadList();
}
$("approveBtn").onclick = () => review("approved");
$("rejectBtn").onclick = () => review("rejected");

$("askBtn").onclick = async () => {
  const q = $("q").value.trim();
  if (!q || !currentId) return;
  $("answer").innerHTML = "<p class='muted'>Retrieving chunks and asking the model.</p>";
  const r = await fetch(`/invoices/${currentId}/ask`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q }) });
  const d = await r.json();
  $("askModel").textContent = `Model: ${d.model}${d.is_fallback ? " (fallback. No LLM)" : ""}`;
  $("answer").innerHTML = `<p>${d.answer.replace(/\n/g, "<br>")}</p>` +
    (d.warning ? `<p class="muted">Note: ${d.warning}</p>` : "") +
    d.citations.map(c => `<div class="cite"><b>${c.chunk_id}</b> &middot; ${c.section} &middot; page ${c.page} &middot; score ${c.score ?? "Not found"}<br>${c.snippet}</div>`).join("");
};

async function loadList() {
  const rows = await (await fetch("/invoices")).json();
  if (!rows.length) { $("list").textContent = "No invoices yet. Upload one above."; return; }
  $("list").innerHTML = `<table><thead><tr><th>ID</th><th>Vendor</th><th>Invoice</th><th>Total</th><th>Verdict</th><th>Risk</th><th>Review</th><th></th></tr></thead><tbody>` +
    rows.map(r => `<tr><td>${r.id}</td><td>${r.vendor || "Not found"}</td><td>${r.invoice_number || "Not found"}</td><td>${r.total != null ? fmtMoney(r.total, r.currency) : "Not found"}</td><td>${badge(r.verdict)}</td><td>${r.risk_score}</td><td>${r.review_status || "pending"}</td><td><button class="btn-outline" onclick="openInv(${r.id})">Open</button></td></tr>`).join("") + "</tbody></table>";
}
async function openInv(id) {
  const d = await (await fetch(`/invoices/${id}`)).json();
  showResult(d);
  window.scrollTo({ top: 0, behavior: "smooth" });
}
loadList();
fetch("/health").then(r => r.json()).then(h => {
  if (!h.gemini_configured) $("status").textContent = "Note: GEMINI_API_KEY is not set. RAG answers will use the labelled extractive fallback until you add a key to .env.";
  if (!h.rapidocr) $("status").textContent += " No OCR engine detected. Install RapidOCR (pip install rapidocr-onnxruntime).";
});
