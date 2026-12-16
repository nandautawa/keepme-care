"""Generate tabular mock data files (CSV/XLSX) for the KeepMe project."""
import os
import uuid
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

fake = Faker()
rng = np.random.default_rng(42)
random.seed(42)

RAW_PATH = Path(os.environ.get("RAW_DATA_PATH", "data/raw"))
N = 7000
IDS = [f"CUST_{i:04d}" for i in range(1, N + 1)]


def _random_date(start: date, end: date) -> str:
    delta = (end - start).days
    return str(start + timedelta(days=random.randint(0, delta)))


def generate_customers() -> pd.DataFrame:
    churn_flags = rng.choice(["Yes", "No"], size=N, p=[0.26, 0.74])
    contracts = rng.choice(
        ["Month-to-month", "One year", "Two year"], size=N, p=[0.55, 0.25, 0.20]
    )
    monthly_charges = np.clip(rng.normal(65, 30, N), 18, 118).round(2)
    tenure = rng.integers(1, 73, N)
    total_charges = (monthly_charges * tenure + rng.normal(0, 20, N)).clip(0).round(2)

    internet = rng.choice(["Fiber optic", "DSL", "No"], size=N, p=[0.44, 0.34, 0.22])
    phone = rng.choice(["Yes", "No"], size=N, p=[0.90, 0.10])

    def internet_addon(internet_svc):
        return np.where(internet_svc == "No", "No internet service",
                        rng.choice(["Yes", "No"], size=N))

    rows = {
        "customer_id": IDS,
        "gender": rng.choice(["Male", "Female"], size=N),
        "senior_citizen": rng.choice([0, 1], size=N, p=[0.84, 0.16]),
        "partner": rng.choice(["Yes", "No"], size=N, p=[0.48, 0.52]),
        "dependents": rng.choice(["Yes", "No"], size=N, p=[0.30, 0.70]),
        "tenure": tenure,
        "phone_service": phone,
        "multiple_lines": np.where(
            phone == "Yes",
            rng.choice(["Yes", "No"], size=N),
            "No phone service"
        ),
        "internet_service": internet,
        "online_security": internet_addon(internet),
        "online_backup": internet_addon(internet),
        "device_protection": internet_addon(internet),
        "tech_support": internet_addon(internet),
        "streaming_tv": internet_addon(internet),
        "streaming_movies": internet_addon(internet),
        "contract": contracts,
        "paperless_billing": rng.choice(["Yes", "No"], size=N, p=[0.59, 0.41]),
        "payment_method": rng.choice(
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"],
            size=N
        ),
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "churn": churn_flags,
        "region": rng.choice(["North", "South", "East", "West", "Central"], size=N),
    }
    df = pd.DataFrame(rows)

    # Inconsistency B: CUST_0011-0360 have Month-to-month in customers
    df.loc[10:359, "contract"] = "Month-to-month"

    # Inconsistency D: missing payment_method for CUST_0100-0149
    df.loc[99:148, "payment_method"] = ""

    # Inconsistency E: zero-charge active customers CUST_0200-0214
    df.loc[199:213, "monthly_charges"] = 0.00
    df.loc[199:213, "churn"] = "No"

    return df


def generate_contracts(customers_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, cid in enumerate(IDS):
        row = customers_df[customers_df.customer_id == cid].iloc[0]
        contract_type = row["contract"]

        # Inconsistency B override: CUST_0011-0360 get Two year in contracts
        if 10 <= i <= 359:
            contract_type = "Two year"

        monthly_rate = float(row["monthly_charges"])

        # Inconsistency A: CUST_0001-0010 get monthly_rate = monthly_charges - 15
        if 0 <= i <= 9:
            monthly_rate = max(10.0, float(row["monthly_charges"]) - 15.0)

        start = date(random.randint(2020, 2022), random.randint(1, 12), 1)
        months = {"Two year": 24, "One year": 12, "Month-to-month": 1}.get(contract_type, 1)
        end = date(start.year + (start.month + months - 1) // 12,
                   (start.month + months - 1) % 12 + 1, 1)

        scan_name = f"contract_{cid}.png" if i < 8 else ""
        rows.append({
            "contract_id": f"CONT_{i + 1:04d}",
            "customer_id": cid,
            "contract_type": contract_type,
            "start_date": str(start),
            "end_date": str(end),
            "monthly_rate": round(monthly_rate, 2),
            "signed_scan_filename": scan_name,
        })
    return pd.DataFrame(rows)


def generate_billing(customers_df: pd.DataFrame) -> pd.DataFrame:
    months = [f"2023-{m:02d}" for m in range(1, 13)]
    rows = []
    for _, row in customers_df.iterrows():
        cid = row["customer_id"]
        base = float(row["monthly_charges"])
        for m in months:
            billed = round(max(0, base + rng.normal(0, 1.5)), 2)
            paid = billed if rng.random() > 0.05 else round(billed * 0.5, 2)
            rows.append({
                "customer_id": cid,
                "billing_month": m,
                "amount_billed": billed,
                "amount_paid": paid,
                "balance": round(billed - paid, 2),
            })

    df = pd.DataFrame(rows)

    # Inconsistency C: add duplicates for CUST_0001/2023-06 and CUST_0002/2023-07
    for cid, month in [("CUST_0001", "2023-06"), ("CUST_0002", "2023-07")]:
        base_row = df[(df.customer_id == cid) & (df.billing_month == month)].iloc[0].copy()
        base_row["amount_billed"] = round(base_row["amount_billed"] + 8.0, 2)
        df = pd.concat([df, pd.DataFrame([base_row])], ignore_index=True)

    return df


def generate_payments(customers_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    months = [f"2023-{m:02d}" for m in range(1, 13)]
    statuses = rng.choice(["paid", "pending", "failed"], size=N * 12, p=[0.93, 0.05, 0.02])
    idx = 0
    for _, row in customers_df.iterrows():
        for m in months:
            day = random.randint(1, 28)
            rows.append({
                "payment_id": f"PAY_{uuid.uuid4().hex[:8].upper()}",
                "customer_id": row["customer_id"],
                "payment_date": f"{m}-{day:02d}",
                "amount": round(float(row["monthly_charges"]) + rng.normal(0, 1), 2),
                "payment_method": row["payment_method"] or "Electronic check",
                "status": statuses[idx],
            })
            idx += 1
    return pd.DataFrame(rows)


def generate_plan_catalog() -> pd.DataFrame:
    plans = [
        ("PLAN_DSL_B", "DSL Basic", "DSL", 29.99, "Internet 25Mbps, No TV"),
        ("PLAN_DSL_P", "DSL Plus", "DSL", 44.99, "Internet 50Mbps, No TV"),
        ("PLAN_FIB_B", "Fiber Basic", "Fiber", 59.99, "Internet 300Mbps, No TV"),
        ("PLAN_FIB_P", "Fiber Pro", "Fiber", 79.99, "Internet 500Mbps, Streaming TV"),
        ("PLAN_FIB_U", "Fiber Ultimate", "Fiber", 99.99, "Internet 1Gbps, Streaming TV, Security"),
        ("PLAN_PHN", "Phone Only", "Phone", 19.99, "Unlimited calls, 500 SMS"),
        ("PLAN_BDL_S", "Bundle Starter", "Bundle", 69.99, "DSL Plus + Phone + TV"),
        ("PLAN_BDL_P", "Bundle Pro", "Bundle", 89.99, "Fiber Basic + Phone + TV + Security"),
    ]
    rows = []
    for region in ["North", "South", "East", "West", "Central"]:
        for pid, name, ptype, rate, features in plans:
            rows.append({
                "plan_id": f"{pid}_{region[:1]}",
                "plan_name": f"{name} ({region})",
                "plan_type": ptype,
                "monthly_rate": rate,
                "features": features,
                "region": region,
            })
    return pd.DataFrame(rows[:20])  # keep exactly 20


def generate_support_tickets() -> pd.DataFrame:
    issue_types = ["billing", "technical", "cancellation", "upgrade", "complaint"]
    priorities = rng.choice(["low", "medium", "high"], size=N * 3, p=[0.4, 0.4, 0.2])
    statuses = rng.choice(["resolved", "open", "escalated"], size=N * 3, p=[0.70, 0.20, 0.10])
    rows = []
    idx = 0
    for cid in IDS:
        for _ in range(3):
            created = _random_date(date(2022, 1, 1), date(2023, 12, 31))
            resolved = None
            if statuses[idx] == "resolved":
                c = date.fromisoformat(created)
                resolved = str(c + timedelta(days=random.randint(1, 14)))
            rows.append({
                "ticket_id": f"TKT_{uuid.uuid4().hex[:8].upper()}",
                "customer_id": cid,
                "created_at": created,
                "issue_type": random.choice(issue_types),
                "priority": priorities[idx],
                "status": statuses[idx],
                "resolved_at": resolved,
            })
            idx += 1
    return pd.DataFrame(rows)


def generate_usage_summary(customers_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    months = [f"2023-{m:02d}" for m in range(1, 13)]
    for _, row in customers_df.iterrows():
        has_internet = row["internet_service"] != "No"
        for m in months:
            rows.append({
                "customer_id": row["customer_id"],
                "month": m,
                "data_gb": round(rng.uniform(2, 50), 2) if has_internet else 0.0,
                "calls_min": int(rng.integers(100, 1000)),
                "sms_count": int(rng.integers(0, 500)),
                "overage_charges": round(rng.choice(
                    [0.0, rng.uniform(5, 25)], p=[0.85, 0.15]), 2),
            })
    return pd.DataFrame(rows)


def generate_discounts(customers_df: pd.DataFrame) -> pd.DataFrame:
    promo_map = {"LOYAL10": 10, "NEWCUST15": 15, "FIBER20": 20, "BUNDLE25": 25}
    rows = []
    eligible = customers_df.sample(frac=0.5, random_state=42)
    for _, row in eligible.iterrows():
        code = random.choice(list(promo_map.keys()))
        start = date(2023, random.randint(1, 6), 1)
        rows.append({
            "customer_id": row["customer_id"],
            "promo_code": code,
            "discount_pct": promo_map[code],
            "start_date": str(start),
            "end_date": str(date(start.year, start.month + 6 if start.month <= 6 else 12, 1)),
            "applied": rng.choice([0, 1], p=[0.15, 0.85]),
        })
    return pd.DataFrame(rows)


def generate_churn_labels(customers_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    reasons = ["price", "competitor", "service_quality", "moved", "unknown"]
    for _, row in customers_df.iterrows():
        churned = row["churn"] == "Yes"
        rows.append({
            "customer_id": row["customer_id"],
            "churn_flag": 1 if churned else 0,
            "churn_date": _random_date(date(2023, 1, 1), date(2023, 12, 31)) if churned else None,
            "churn_reason": random.choice(reasons) if churned else None,
        })
    return pd.DataFrame(rows)


def generate_regional_revenue(customers_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    months = [f"2023-{m:02d}" for m in range(1, 13)]
    for region in ["North", "South", "East", "West", "Central"]:
        rc = customers_df[customers_df.region == region]
        total_customers = len(rc)
        avg_charge = float(rc["monthly_charges"].mean())
        for m in months:
            noise = rng.normal(1.0, 0.03)
            rev = round(avg_charge * total_customers * noise, 2)
            rows.append({
                "region": region,
                "month": m,
                "total_revenue": rev,
                "total_customers": total_customers,
                "arpu": round(rev / total_customers, 2),
            })
    return pd.DataFrame(rows)


def generate_retention_offers(customers_df: pd.DataFrame) -> pd.DataFrame:
    offer_types = ["discount_10pct", "free_month", "plan_upgrade", "loyalty_bonus"]
    churned = customers_df[customers_df.churn == "Yes"].sample(
        min(700, len(customers_df[customers_df.churn == "Yes"])), random_state=42
    )
    rows = []
    for _, row in churned.iterrows():
        n_offers = random.randint(1, 2)
        for _ in range(n_offers):
            offered = _random_date(date(2023, 1, 1), date(2023, 10, 31))
            accepted = rng.choice([0, 1], p=[0.65, 0.35])
            rows.append({
                "offer_id": f"OFF_{uuid.uuid4().hex[:8].upper()}",
                "customer_id": row["customer_id"],
                "offer_type": random.choice(offer_types),
                "discount_pct": random.choice([10, 15, 20, 25]),
                "offered_at": offered,
                "accepted": int(accepted),
                "accepted_at": _random_date(
                    date.fromisoformat(offered),
                    date.fromisoformat(offered) + timedelta(days=30)
                ) if accepted else None,
            })
    return pd.DataFrame(rows)


def generate_services(customers_df: pd.DataFrame) -> pd.DataFrame:
    svc_types = ["internet", "phone", "tv", "security"]
    rows = []
    for _, row in customers_df.iterrows():
        for stype in random.sample(svc_types, 2):
            start = _random_date(date(2020, 1, 1), date(2022, 12, 31))
            is_active = random.random() > 0.1
            rows.append({
                "customer_id": row["customer_id"],
                "service_type": stype,
                "service_name": f"{stype.title()} Standard",
                "start_date": start,
                "end_date": None if is_active else _random_date(
                    date.fromisoformat(start), date(2023, 12, 31)),
                "is_active": 1 if is_active else 0,
            })
    return pd.DataFrame(rows)


def save_all(output_dir: Path = RAW_PATH):
    output_dir.mkdir(parents=True, exist_ok=True)
    print("Generating customers...")
    customers = generate_customers()
    customers.to_csv(output_dir / "customers.csv", index=False)

    print("Generating contracts...")
    contracts = generate_contracts(customers)
    contracts.to_csv(output_dir / "contracts.csv", index=False)

    print("Generating billing data...")
    billing = generate_billing(customers)
    billing.to_csv(output_dir / "billing_monthly.csv", index=False)

    print("Generating payments...")
    payments = generate_payments(customers)
    payments.to_csv(output_dir / "payments.csv", index=False)

    print("Generating plan catalog...")
    plan_catalog = generate_plan_catalog()
    plan_catalog.to_csv(output_dir / "plan_catalog.csv", index=False)

    print("Generating support tickets...")
    tickets = generate_support_tickets()
    tickets.to_csv(output_dir / "support_tickets.csv", index=False)

    print("Generating usage summary...")
    usage = generate_usage_summary(customers)
    usage.to_csv(output_dir / "usage_summary.csv", index=False)

    print("Generating discounts/promos...")
    discounts = generate_discounts(customers)
    discounts.to_csv(output_dir / "discounts_promos.csv", index=False)

    print("Generating churn labels...")
    churn_labels = generate_churn_labels(customers)
    churn_labels.to_csv(output_dir / "churn_labels.csv", index=False)

    print("Generating regional revenue...")
    regional = generate_regional_revenue(customers)
    regional.to_excel(output_dir / "regional_revenue.xlsx", index=False)

    print("Generating retention offers...")
    offers = generate_retention_offers(customers)
    offers.to_csv(output_dir / "retention_offers.csv", index=False)

    print("Generating services...")
    services = generate_services(customers)
    services.to_csv(output_dir / "services.csv", index=False)

    print(f"All tabular data saved to {output_dir}")
    return customers, contracts


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    save_all()
