"""Settings. loaded from .env, never hard-code secrets here.

GEMINI_API_KEY is read only from the environment / .env file.
If it is missing the app still starts; RAG answers use a clearly
labelled extractive fallback (see app/rag.py) and never fake an LLM answer.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    llm_model: str = os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "models/text-embedding-004"
    ).strip()
    database_url: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'invoice-ocr-rag.db'}"
    )
    chroma_dir: str = os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db"))
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads")))
    poppler_path: str | None = os.getenv("POPPLER_PATH") or None
    ocr_dpi: int = int(os.getenv("OCR_DPI", "300"))
    # OCR engine for camera scans: RapidOCR only. "auto" and "rapidocr"
    # both mean RapidOCR. Any other value is rejected at OCR time.
    ocr_engine: str = os.getenv("OCR_ENGINE", "auto").strip().lower()
    # Country profile for tax/currency rules: "india" (default. GST,
    # CGST+SGST/IGST, GSTIN, INR), "nigeria" (VAT 7.5%, Naira, TIN) or
    # "generic" (no country-specific checks). Per-upload override via
    # the `profile` form field / query param and the UI selector.
    country_profile: str = os.getenv("COUNTRY_PROFILE", "india").strip().lower()
    # Gemini second pass over OCR text (fills fields regex missed).
    # OFF by default: it costs a Gemini API request per upload, needs
    # GEMINI_API_KEY, and regex stays the anchor either way. Can be
    # overridden per upload (form field / query param use_llm_second_pass)
    # and in the UI checkbox.
    llm_second_pass_enabled: bool = os.getenv(
        "LLM_SECOND_PASS_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key)


settings = Settings()
