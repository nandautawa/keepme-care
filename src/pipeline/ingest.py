"""Load raw CSV/XLSX data files into pandas DataFrames."""
import os
from pathlib import Path

import pandas as pd


def load_all(raw_path: str = None) -> dict[str, pd.DataFrame]:
    """Return a dict of table_name -> DataFrame for every raw data file."""
    raw = Path(raw_path or os.environ.get("RAW_DATA_PATH", "data/raw"))
    if not raw.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw}. "
            "Run: python scripts/generate_mock_data.py"
        )

    csv_tables = {
        "customers": "customers.csv",
        "services": "services.csv",
        "contracts": "contracts.csv",
        "billing_monthly": "billing_monthly.csv",
        "payments": "payments.csv",
        "plan_catalog": "plan_catalog.csv",
        "support_tickets": "support_tickets.csv",
        "usage_summary": "usage_summary.csv",
        "discounts_promos": "discounts_promos.csv",
        "churn_labels": "churn_labels.csv",
        "retention_offers": "retention_offers.csv",
    }

    tables: dict[str, pd.DataFrame] = {}
    for name, fname in csv_tables.items():
        path = raw / fname
        if not path.exists():
            raise FileNotFoundError(f"Expected data file not found: {path}")
        tables[name] = pd.read_csv(path, low_memory=False)

    xlsx_path = raw / "regional_revenue.xlsx"
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Expected data file not found: {xlsx_path}")
    tables["regional_revenue"] = pd.read_excel(xlsx_path)

    rows = {name: len(df) for name, df in tables.items()}
    print(f"[ingest] Loaded {len(tables)} tables: {rows}")
    return tables
