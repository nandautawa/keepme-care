"""Orchestrate the full data pipeline: ingest → clean → store."""
import os

from dotenv import load_dotenv
load_dotenv()

from src.pipeline.ingest import load_all
from src.pipeline.clean import clean_all
from src.pipeline.store import load_to_sqlite, build_vectorstore


def run_pipeline(
    raw_path: str = None,
    db_path: str = None,
    pdf_dir: str = None,
    vectorstore_dir: str = None,
) -> None:
    raw_path = raw_path or os.environ.get("RAW_DATA_PATH", "data/raw")
    db_path = db_path or os.environ.get("DATABASE_PATH", "data/keepme.db")
    pdf_dir = pdf_dir or os.environ.get("DOCS_PATH", "data/docs/pdfs")
    vectorstore_dir = vectorstore_dir or os.environ.get("VECTORSTORE_PATH", "data/vectorstore")

    print("[pipeline] Loading raw data...")
    tables = load_all(raw_path)

    print("[pipeline] Cleaning data...")
    tables = clean_all(tables)

    print("[pipeline] Storing to SQLite...")
    load_to_sqlite(tables, db_path)

    print("[pipeline] Building vector store...")
    build_vectorstore(pdf_dir, vectorstore_dir)

    print("[pipeline] Complete.")


if __name__ == "__main__":
    run_pipeline()
