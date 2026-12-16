"""Data cleaning, validation, and deduplication."""
import pandas as pd


def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Clean customers table: fill missing fields, normalise types."""
    df = df.copy()
    # Strip whitespace from all string columns
    str_cols = df.select_dtypes(include="object").columns
    df[str_cols] = df[str_cols].apply(lambda s: s.str.strip())

    # Fill missing payment_method (Inconsistency D)
    df["payment_method"] = df["payment_method"].fillna("Unknown").replace("", "Unknown")

    # Ensure numeric types
    df["monthly_charges"] = pd.to_numeric(df["monthly_charges"], errors="coerce").fillna(0)
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce").fillna(0)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    df["senior_citizen"] = pd.to_numeric(df["senior_citizen"], errors="coerce").fillna(0).astype(int)

    # Clip negative charges
    df["monthly_charges"] = df["monthly_charges"].clip(lower=0)
    df["total_charges"] = df["total_charges"].clip(lower=0)

    issues = {
        "missing_payment_method_original": int((df["payment_method"] == "Unknown").sum()),
        "zero_charge_active": int(
            ((df["monthly_charges"] == 0) & (df["churn"] == "No")).sum()
        ),
    }
    print(f"[clean] customers issues: {issues}")
    return df


def clean_billing(df: pd.DataFrame) -> pd.DataFrame:
    """Clean billing table: remove exact duplicates, flag partial duplicates."""
    df = df.copy()
    df["amount_billed"] = pd.to_numeric(df["amount_billed"], errors="coerce").fillna(0)
    df["amount_paid"] = pd.to_numeric(df["amount_paid"], errors="coerce").fillna(0)
    df["balance"] = pd.to_numeric(df["balance"], errors="coerce").fillna(0)

    before = len(df)
    df = df.drop_duplicates()
    exact_dupes = before - len(df)

    # Flag partial duplicates: same customer_id + billing_month but different amount
    dup_mask = df.duplicated(subset=["customer_id", "billing_month"], keep=False)
    df["is_duplicate_billing"] = dup_mask.astype(int)

    partial_dupes = int(df["is_duplicate_billing"].sum())
    print(f"[clean] billing: removed {exact_dupes} exact dupes, "
          f"flagged {partial_dupes} partial duplicate rows")
    return df


def clean_contracts(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["monthly_rate"] = pd.to_numeric(df["monthly_rate"], errors="coerce").fillna(0).clip(lower=0)
    df["signed_scan_filename"] = df["signed_scan_filename"].fillna("").astype(str)
    return df


def clean_all(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Apply per-table cleaning. Returns cleaned copy of tables dict."""
    cleaned = {}
    for name, df in tables.items():
        if name == "customers":
            cleaned[name] = clean_customers(df)
        elif name == "billing_monthly":
            cleaned[name] = clean_billing(df)
        elif name == "contracts":
            cleaned[name] = clean_contracts(df)
        else:
            cleaned[name] = df.copy()
    print(f"[clean] Finished cleaning {len(cleaned)} tables.")
    return cleaned
