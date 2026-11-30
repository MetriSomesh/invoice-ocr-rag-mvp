"""SQLite + SQLAlchemy. invoices, chunks, checks, audit trail."""
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

from .config import settings

# sqlite needs check_same_thread=False for FastAPI's threaded server.
connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Columns added after the first release. create_all() only creates tables
# that do not exist yet, so a database made by an older version would
# silently lack these columns and crash on insert. init_db() adds any that
# are missing. no manual migration, no data loss.
_EXPECTED_COLUMNS = {
    "invoices": {
        "ocr_engine": "VARCHAR(64)",
        "stored_name": "VARCHAR(512)",
        "review_status": "VARCHAR(32)",
        "reviewer": "VARCHAR(256)",
        "review_note": "TEXT",
        "profile": "VARCHAR(32)",
        "cgst_amount": "FLOAT",
        "sgst_amount": "FLOAT",
        "igst_amount": "FLOAT",
        "gst_rate": "FLOAT",
        "gstin": "VARCHAR(32)",
        "gstin_valid": "BOOLEAN",
        "buyer_gstin": "VARCHAR(32)",
        "place_of_supply": "VARCHAR(128)",
        "hsn_codes": "JSON",
    },
}


def _migrate_missing_columns() -> None:
    """ALTER TABLE … ADD COLUMN for any expected column that is absent."""
    if not settings.database_url.startswith("sqlite"):
        return
    inspector = inspect(engine)
    with engine.begin() as conn:
        for table, columns in _EXPECTED_COLUMNS.items():
            if table not in inspector.get_table_names():
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for name, coltype in columns.items():
                if name not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {coltype}"))
                    if name == "review_status":
                        conn.execute(text(
                            f"UPDATE {table} SET review_status = 'pending' "
                            f"WHERE review_status IS NULL"))


def init_db() -> None:
    """Create tables. Import models first so Base knows about them."""
    from . import models  # noqa: F401  (side-effect: registers tables)

    Base.metadata.create_all(bind=engine)
    _migrate_missing_columns()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
