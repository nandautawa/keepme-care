"""Persist cleaned data to SQLite and build the ChromaDB vector store."""
import os
import sqlite3
from pathlib import Path

import pandas as pd


DDL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY, gender TEXT, senior_citizen INTEGER,
    partner TEXT, dependents TEXT, tenure INTEGER, phone_service TEXT,
    multiple_lines TEXT, internet_service TEXT, online_security TEXT,
    online_backup TEXT, device_protection TEXT, tech_support TEXT,
    streaming_tv TEXT, streaming_movies TEXT, contract TEXT,
    paperless_billing TEXT, payment_method TEXT,
    monthly_charges REAL, total_charges REAL, churn TEXT, region TEXT
);
CREATE TABLE IF NOT EXISTS contracts (
    contract_id TEXT PRIMARY KEY, customer_id TEXT, contract_type TEXT,
    start_date TEXT, end_date TEXT, monthly_rate REAL, signed_scan_filename TEXT
);
CREATE TABLE IF NOT EXISTS billing_monthly (
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT,
    billing_month TEXT, amount_billed REAL, amount_paid REAL,
    balance REAL, is_duplicate_billing INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS payments (
    payment_id TEXT PRIMARY KEY, customer_id TEXT, payment_date TEXT,
    amount REAL, payment_method TEXT, status TEXT
);
CREATE TABLE IF NOT EXISTS plan_catalog (
    plan_id TEXT PRIMARY KEY, plan_name TEXT, plan_type TEXT,
    monthly_rate REAL, features TEXT, region TEXT
);
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id TEXT PRIMARY KEY, customer_id TEXT, created_at TEXT,
    issue_type TEXT, priority TEXT, status TEXT, resolved_at TEXT
);
CREATE TABLE IF NOT EXISTS usage_summary (
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, month TEXT,
    data_gb REAL, calls_min INTEGER, sms_count INTEGER, overage_charges REAL
);
CREATE TABLE IF NOT EXISTS discounts_promos (
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, promo_code TEXT,
    discount_pct REAL, start_date TEXT, end_date TEXT, applied INTEGER
);
CREATE TABLE IF NOT EXISTS churn_labels (
    customer_id TEXT PRIMARY KEY, churn_flag INTEGER,
    churn_date TEXT, churn_reason TEXT
);
CREATE TABLE IF NOT EXISTS regional_revenue (
    id INTEGER PRIMARY KEY AUTOINCREMENT, region TEXT, month TEXT,
    total_revenue REAL, total_customers INTEGER, arpu REAL
);
CREATE TABLE IF NOT EXISTS retention_offers (
    offer_id TEXT PRIMARY KEY, customer_id TEXT, offer_type TEXT,
    discount_pct REAL, offered_at TEXT, accepted INTEGER, accepted_at TEXT
);
CREATE TABLE IF NOT EXISTS services (
    id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT,
    service_type TEXT, service_name TEXT, start_date TEXT,
    end_date TEXT, is_active INTEGER
);
"""


def create_schema(conn: sqlite3.Connection) -> None:
    for statement in DDL.strip().split(";"):
        s = statement.strip()
        if s:
            conn.execute(s)
    conn.commit()


def load_to_sqlite(tables: dict, db_path: str = None) -> None:
    """Write all cleaned DataFrames to SQLite."""
    path = db_path or os.environ.get("DATABASE_PATH", "data/keepme.db")
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(path) as conn:
        create_schema(conn)
        for name, df in tables.items():
            df_clean = df.copy()
            # Drop auto-increment id columns that SQLite manages
            if "id" in df_clean.columns:
                df_clean = df_clean.drop(columns=["id"])
            df_clean.to_sql(name, conn, if_exists="replace", index=False)
            print(f"[store] {name}: {len(df_clean):,} rows")

    print(f"[store] SQLite database ready: {path}")


def build_vectorstore(pdf_dir: str = None, persist_dir: str = None) -> None:
    """Chunk PDFs and store in ChromaDB with sentence-transformers embeddings."""
    from langchain_chroma import Chroma
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    pdf_path = Path(pdf_dir or os.environ.get("DOCS_PATH", "data/docs/pdfs"))
    store_path = persist_dir or os.environ.get("VECTORSTORE_PATH", "data/vectorstore")

    pdf_files = list(pdf_path.glob("*.pdf"))
    if not pdf_files:
        print(f"[store] No PDFs found in {pdf_path} — skipping vector store build.")
        return

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    all_docs = []

    for pdf_file in pdf_files:
        loader = PyPDFLoader(str(pdf_file))
        pages = loader.load()
        chunks = splitter.split_documents(pages)
        for chunk in chunks:
            chunk.metadata["source_file"] = pdf_file.name
        all_docs.extend(chunks)
        print(f"[store] Chunked {pdf_file.name}: {len(chunks)} chunks")

    Chroma.from_documents(
        all_docs,
        embeddings,
        collection_name="plan_terms",
        persist_directory=store_path,
    )
    print(f"[store] Vector store ready: {store_path} ({len(all_docs)} chunks)")
