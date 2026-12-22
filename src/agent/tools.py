"""KeepMe agent tools: 5 LangChain tools for churn prediction, data query, RAG, OCR, and crosscheck."""
import base64
import json
import os
import pickle
import re
import sqlite3
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()

from src.security.defense import InjectionAttemptError, sanitize_external_text
from src.agent.rag import retrieve

CATEGORICAL_COLS = [
    "gender", "partner", "dependents", "phone_service", "multiple_lines",
    "internet_service", "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies", "contract",
    "paperless_billing", "payment_method",
]
NUMERIC_COLS = ["senior_citizen", "tenure", "monthly_charges", "total_charges"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

_model_cache: dict = {}


def _get_db() -> sqlite3.Connection:
    path = os.environ.get("DATABASE_PATH", "data/keepme.db")
    if not Path(path).exists():
        raise RuntimeError(
            f"Database not found at {path}. "
            "Run: python scripts/setup.py"
        )
    return sqlite3.connect(path)


def _load_model() -> None:
    if _model_cache:
        return
    apath = Path(os.environ.get("ARTIFACTS_PATH", "artifacts"))
    model_path = apath / "best_model.pkl"
    if not model_path.exists():
        raise RuntimeError(
            f"Model artifact not found at {model_path}. "
            "Run: python src/ml/train.py"
        )
    with open(model_path, "rb") as f:
        _model_cache["model"] = pickle.load(f)
    with open(apath / "feature_names.json") as f:
        _model_cache["features"] = json.load(f)
    with open(apath / "model_metadata.json") as f:
        _model_cache["metadata"] = json.load(f)


# ---------------------------------------------------------------------------
# Tool 1: predict_churn
# ---------------------------------------------------------------------------

@tool
def predict_churn(customer_id: str) -> str:
    """Predict churn risk for a single customer by customer_id (e.g. 'CUST_0042').
    Returns JSON with churn_probability (0-1), churn_risk (high/medium/low),
    and the top contributing factors.
    Use this whenever you need to assess a specific customer's churn risk."""
    _load_model()
    model = _model_cache["model"]
    features = _model_cache["features"]

    conn = _get_db()
    try:
        df = pd.read_sql(
            "SELECT * FROM customers WHERE customer_id = ?",
            conn,
            params=(customer_id,),
        )
    finally:
        conn.close()

    if df.empty:
        return json.dumps({"error": f"Customer {customer_id} not found in database"})

    row = df.iloc[0]
    feature_df = pd.DataFrame([{col: row.get(col) for col in features}])
    for col in CATEGORICAL_COLS:
        feature_df[col] = feature_df[col].fillna("Unknown").astype(str)
    for col in NUMERIC_COLS:
        feature_df[col] = pd.to_numeric(feature_df[col], errors="coerce").fillna(0)

    prob = float(model.predict_proba(feature_df)[0, 1])
    risk = "high" if prob >= 0.65 else ("medium" if prob >= 0.35 else "low")

    factors = []
    if str(row.get("contract", "")) == "Month-to-month":
        factors.append("Contract type: Month-to-month (highest churn risk category)")
    tenure = int(row.get("tenure") or 72)
    if tenure < 12:
        factors.append(f"Low tenure: {tenure} months (new customer)")
    mc = float(row.get("monthly_charges") or 0)
    if mc > 80:
        factors.append(f"High monthly charges: ${mc:.2f}")
    if str(row.get("internet_service", "")) == "Fiber optic":
        factors.append("Fiber optic internet (statistically higher churn rate)")
    if str(row.get("tech_support", "")) in ("No", ""):
        factors.append("No tech support subscription")
    if str(row.get("online_security", "")) in ("No", ""):
        factors.append("No online security subscription")

    return json.dumps({
        "customer_id": customer_id,
        "churn_probability": round(prob, 4),
        "churn_risk": risk,
        "top_factors": factors[:5] or ["No strong individual signal identified"],
        "monthly_charges": round(mc, 2),
        "tenure": tenure,
        "contract": str(row.get("contract", "Unknown")),
        "internet_service": str(row.get("internet_service", "Unknown")),
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool 2: query_customer_data
# ---------------------------------------------------------------------------

@tool
def query_customer_data(query: str) -> str:
    """Answer questions about customer data with financial analysis.
    Can compute: revenue at risk from churn, ARPU by contract/plan type,
    billing discrepancies, regional breakdowns, payment failures.
    Use this for any analytics question about the customer base."""
    conn = _get_db()
    try:
        q = query.lower()

        if any(kw in q for kw in ["revenue at risk", "churn revenue", "losing"]):
            df = pd.read_sql(
                "SELECT SUM(monthly_charges) as revenue_at_risk, COUNT(*) as churner_count "
                "FROM customers WHERE churn='Yes'",
                conn,
            )
            rev = float(df["revenue_at_risk"].iloc[0] or 0)
            cnt = int(df["churner_count"].iloc[0] or 0)
            avg = rev / cnt if cnt else 0
            return (
                f"Monthly revenue at risk from churned customers: ${rev:,.2f} "
                f"across {cnt:,} customers (${avg:.2f} per churner)."
            )

        if "arpu" in q or "average revenue per user" in q:
            df = pd.read_sql(
                "SELECT contract, COUNT(*) as customers, "
                "ROUND(AVG(monthly_charges),2) as arpu "
                "FROM customers GROUP BY contract ORDER BY arpu DESC",
                conn,
            )
            return f"ARPU by contract type:\n{df.to_string(index=False)}"

        if any(kw in q for kw in ["billing discrepan", "mismatch", "overcharged", "wrong amount"]):
            df = pd.read_sql(
                "SELECT b.customer_id, b.billing_month, "
                "ROUND(b.amount_billed,2) as amount_billed, "
                "ROUND(c.monthly_charges,2) as listed_monthly, "
                "ROUND(ABS(b.amount_billed - c.monthly_charges),2) as discrepancy "
                "FROM billing_monthly b "
                "JOIN customers c ON b.customer_id = c.customer_id "
                "WHERE ABS(b.amount_billed - c.monthly_charges) > 5 "
                "ORDER BY discrepancy DESC LIMIT 20",
                conn,
            )
            if df.empty:
                return "No significant billing discrepancies found (threshold: >$5)."
            return f"Billing discrepancies (>$5):\n{df.to_string(index=False)}"

        if any(kw in q for kw in ["high-risk", "high risk", "likely to churn"]):
            df = pd.read_sql(
                "SELECT COUNT(*) as count, ROUND(AVG(c.monthly_charges),2) as avg_charges "
                "FROM customers c "
                "JOIN churn_labels cl ON c.customer_id = cl.customer_id "
                "WHERE cl.churn_flag = 1",
                conn,
            )
            cnt = int(df["count"].iloc[0])
            avg = float(df["avg_charges"].iloc[0] or 0)
            return f"Customers flagged as churned: {cnt:,} (avg monthly charges: ${avg:.2f})"

        if any(kw in q for kw in ["region", "regional", "geography"]):
            df = pd.read_sql(
                "SELECT region, COUNT(*) as customers, "
                "ROUND(AVG(monthly_charges),2) as avg_charges, "
                "ROUND(SUM(CASE WHEN churn='Yes' THEN 1.0 ELSE 0 END) * 100.0 / COUNT(*),1) "
                "as churn_rate_pct "
                "FROM customers GROUP BY region ORDER BY churn_rate_pct DESC",
                conn,
            )
            return f"Regional breakdown:\n{df.to_string(index=False)}"

        if any(kw in q for kw in ["payment fail", "failed", "outstanding balance"]):
            df = pd.read_sql(
                "SELECT status, COUNT(*) as count, ROUND(SUM(amount),2) as total_amount "
                "FROM payments GROUP BY status",
                conn,
            )
            return f"Payment status breakdown:\n{df.to_string(index=False)}"

        # Default: overall summary
        df = pd.read_sql(
            "SELECT COUNT(*) as total_customers, "
            "SUM(CASE WHEN churn='Yes' THEN 1 ELSE 0 END) as churned, "
            "ROUND(AVG(monthly_charges),2) as avg_monthly_charges, "
            "ROUND(SUM(monthly_charges),2) as total_monthly_revenue, "
            "ROUND(AVG(tenure),1) as avg_tenure_months "
            "FROM customers",
            conn,
        )
        r = df.iloc[0]
        churn_rate = 100 * r["churned"] / r["total_customers"]
        return (
            "Customer Base Summary:\n"
            f"  Total customers:        {int(r['total_customers']):,}\n"
            f"  Churned:                {int(r['churned']):,} ({churn_rate:.1f}%)\n"
            f"  Avg monthly charges:    ${r['avg_monthly_charges']:.2f}\n"
            f"  Total monthly revenue:  ${r['total_monthly_revenue']:,.2f}\n"
            f"  Avg tenure:             {r['avg_tenure_months']:.1f} months"
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Tool 3: retrieve_plan_terms
# ---------------------------------------------------------------------------

@tool
def retrieve_plan_terms(query: str) -> str:
    """Retrieve relevant passages from TelcoMax plan terms of service and plan catalog PDFs.
    Use this for questions about plan pricing, early termination fees, cancellation policy,
    billing disputes, service level commitments, promotional terms, or any policy question.
    Always cite the source document and page number in your answer."""
    result = retrieve(query)
    try:
        sanitize_external_text(result, source="RAG chunk from plan_terms")
    except InjectionAttemptError as e:
        return f"[SECURITY BLOCK] Retrieved content was blocked: {e}"
    return result


# ---------------------------------------------------------------------------
# Tool 4: ocr_document
# ---------------------------------------------------------------------------

@tool
def ocr_document(image_path: str) -> str:
    """OCR a scanned document image (PNG/JPG) using the OCR vision model via OpenRouter.
    image_path can be relative to the project root, relative to the scans directory,
    or an absolute path.
    Returns the extracted text from the document.
    Use this when you need to read a scanned contract, invoice, or plan-change form."""
    p = Path(image_path)
    if not p.exists():
        # Try scans directory
        scans_dir = Path(os.environ.get("SCANS_PATH", "data/docs/scans"))
        p = scans_dir / image_path
    if not p.exists():
        raise ValueError(
            f"Image file not found: {image_path}. "
            f"Tried both the provided path and {os.environ.get('SCANS_PATH', 'data/docs/scans')}/"
        )

    from src.agent.agent import make_llm
    client = make_llm(os.environ.get("OCR_MODEL", "google/gemini-flash-1.5"))
    
    with open(p, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"

    response = client.invoke([
        HumanMessage(content=[
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{b64}"},
            },
            {
                "type": "text",
                "text": (
                    "Extract all text from this document exactly as it appears. "
                    "Return only the extracted text with no commentary or explanation."
                ),
            },
        ])
    ])
    raw_text = str(response.content)

    try:
        sanitize_external_text(raw_text, source=f"OCR output from {p.name}")
    except InjectionAttemptError as e:
        return f"[SECURITY BLOCK] OCR output was blocked: {e}"

    return raw_text


# ---------------------------------------------------------------------------
# Tool 5: crosscheck_listing_vs_scan
# ---------------------------------------------------------------------------

@tool
def crosscheck_listing_vs_scan(customer_id: str, scan_path: str) -> str:
    """Compare a scanned contract document against the customer's database record.
    OCRs the document, then checks for discrepancies in monthly rate and contract type.
    Returns a JSON summary of all mismatches found.
    Use this to verify data integrity between signed contracts and system records."""
    # Step 1: OCR
    ocr_text = ocr_document.invoke({"image_path": scan_path})
    if ocr_text.startswith("[SECURITY BLOCK]"):
        return ocr_text

    # Step 2: Fetch customer + contract from DB
    conn = _get_db()
    try:
        df = pd.read_sql(
            "SELECT c.customer_id, c.monthly_charges, c.contract, c.payment_method, "
            "ct.contract_type, ct.monthly_rate AS contract_rate "
            "FROM customers c "
            "LEFT JOIN contracts ct ON c.customer_id = ct.customer_id "
            "WHERE c.customer_id = ?",
            conn,
            params=(customer_id,),
        )
    finally:
        conn.close()

    if df.empty:
        return json.dumps({"error": f"Customer {customer_id} not found in database"})

    row = df.iloc[0]
    mismatches = []

    # Check monthly rate
    rate_match = re.search(r"Monthly Rate:\s*\$?([\d,]+\.[\d]{2})", ocr_text, re.I)
    if rate_match:
        scan_rate = float(rate_match.group(1).replace(",", ""))
        db_rate = float(row.get("monthly_charges") or 0)
        if abs(scan_rate - db_rate) > 1.0:
            mismatches.append({
                "field": "monthly_charges",
                "db_value": round(db_rate, 2),
                "scan_value": round(scan_rate, 2),
                "difference": round(scan_rate - db_rate, 2),
            })

    # Check contract type
    for pattern, label in [
        (r"Two[\s-]+[Yy]ear", "Two year"),
        (r"One[\s-]+[Yy]ear", "One year"),
        (r"Month-to-[Mm]onth", "Month-to-month"),
    ]:
        if re.search(pattern, ocr_text):
            db_contract = str(row.get("contract") or "")
            if db_contract and label.lower() not in db_contract.lower():
                mismatches.append({
                    "field": "contract_type",
                    "db_value": db_contract,
                    "scan_value": label,
                })
            break

    return json.dumps({
        "customer_id": customer_id,
        "scan_path": scan_path,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
        "status": "DISCREPANCIES FOUND" if mismatches else "OK — records match",
        "ocr_text_preview": ocr_text[:300] + ("…" if len(ocr_text) > 300 else ""),
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool 6: list_contracts_ending_soon
# ---------------------------------------------------------------------------

REFERENCE_DATE = "2023-12-31"  # data tagihan berhenti di Desember 2023


@tool
def list_contracts_ending_soon(days: int = 90, limit: int = 10) -> str:
    """List ACTIVE customers whose One year or Two year contract ends within
    `days` days after the reference date 2023-12-31 (the last month in the data),
    sorted by monthly charges, highest first.
    Use this when the user asks who to call, which customers to prioritize,
    or whose contract is ending soon.
    This list is rule-based (contract end date + monthly charges), not a churn model score."""
    days = max(1, min(int(days), 365))
    limit = max(1, min(int(limit), 50))
    conn = _get_db()
    try:
        df = pd.read_sql(
            "SELECT c.customer_id, c.region, c.monthly_charges, "
            "c.contract AS contract_in_customers, "
            "ct.contract_type AS contract_in_contracts, ct.end_date, "
            "CAST(julianday(ct.end_date) - julianday(?) AS INTEGER) AS days_left "
            "FROM customers c "
            "JOIN contracts ct ON c.customer_id = ct.customer_id "
            "WHERE c.churn = 'No' "
            "AND ct.contract_type IN ('One year', 'Two year') "
            "AND julianday(ct.end_date) - julianday(?) BETWEEN 0 AND ? "
            "ORDER BY c.monthly_charges DESC",
            conn,
            params=(REFERENCE_DATE, REFERENCE_DATE, days),
        )
    finally:
        conn.close()

    df["data_warning"] = (
        df["contract_in_customers"] != df["contract_in_contracts"]
    ).map({True: "contract type differs between tables - run crosscheck", False: ""})
    cols = ["customer_id", "region", "monthly_charges", "contract_in_contracts",
            "end_date", "days_left", "data_warning"]
    return json.dumps({
        "reference_date": REFERENCE_DATE,
        "window_days": days,
        "total_customers": int(len(df)),
        "total_monthly_charges": round(float(df["monthly_charges"].sum()), 2),
        "sorted_by": "monthly_charges, highest first",
        "note": "Rule-based list. Churn model scores are not used because the synthetic churn labels are random.",
        "customers": json.loads(df.head(limit)[cols].to_json(orient="records")),
    }, indent=2)


# ---------------------------------------------------------------------------
# Tool 7: recommend_offer
# ---------------------------------------------------------------------------

# Sumber: TelcoMax_PlanCatalog.pdf (dibuat oleh scripts/generate_documents.py)
PROMO_RULES = {
    "LOYAL10": "10% discount for customers with 24+ months tenure. Auto-applied at renewal.",
    "FIBER20": "20% off Fiber plans for the first year when upgrading from DSL.",
}
FIBER_BASIC_PRICE = 59.99  # Plan Catalog: Fiber Basic
# Sumber: TelcoMax_ToS.pdf Section 4 (Early Termination Fee): (biaya dasar, lama kontrak dalam bulan)
ETF_BASE = {"Two year": (200.0, 24), "One year": (100.0, 12), "Month-to-month": (0.0, 1)}
APPROVAL_NOTE = "Draf - perlu disetujui staf retensi sebelum dikirim."


def _months_left(end_date: str) -> int:
    """Sisa bulan dari tanggal acuan sampai akhir kontrak (bulan yang belum penuh dihitung 1)."""
    ref = pd.Timestamp(REFERENCE_DATE)
    end = pd.Timestamp(end_date)
    if end <= ref:
        return 0
    return (end.year - ref.year) * 12 + (end.month - ref.month) + (1 if end.day > ref.day else 0)


@tool
def recommend_offer(customer_id: str) -> str:
    """Recommend a retention offer for ONE active customer (e.g. 'CUST_0042').
    Returns JSON with: promos the customer qualifies for under the TelcoMax Plan Catalog
    (with price after discount), the early termination fee (ETF) if they cancel now
    per ToS Section 4, a data-quality check, and a WhatsApp draft built from a fixed template.
    Use this when the user asks what offer to give a customer, how much it would cost
    the customer to leave, or asks for a WhatsApp/SMS message to a customer."""
    conn = _get_db()
    try:
        df = pd.read_sql(
            "SELECT c.customer_id, c.churn, c.contract, c.tenure, c.monthly_charges, "
            "c.internet_service, ct.contract_type, ct.end_date "
            "FROM customers c "
            "LEFT JOIN contracts ct ON c.customer_id = ct.customer_id "
            "WHERE c.customer_id = ?",
            conn,
            params=(customer_id,),
        )
    finally:
        conn.close()

    if df.empty:
        return json.dumps({"error": f"Customer {customer_id} not found in database"})

    row = df.iloc[0]
    if str(row["churn"]) == "Yes":
        return json.dumps({
            "customer_id": customer_id,
            "status": "ALREADY_CHURNED",
            "note": "Customer has already left. No retention offer or WhatsApp draft is generated.",
        }, indent=2)

    tenure = None if pd.isna(row["tenure"]) else int(row["tenure"])
    bill = float(row["monthly_charges"] or 0)
    internet = str(row["internet_service"] or "Unknown")
    contract_c = str(row["contract"] or "Unknown")
    contract_t = None if pd.isna(row["contract_type"]) else str(row["contract_type"])
    end_date = None if pd.isna(row["end_date"]) else str(row["end_date"])[:10]

    # Cek kualitas data
    warnings = []
    if contract_t is None:
        warnings.append("No contract record found - ETF not calculated.")
    elif contract_t != contract_c:
        warnings.append(
            f"Contract type differs: customers table says '{contract_c}', "
            f"contracts table says '{contract_t}'. ETF not calculated - run crosscheck first."
        )
    data_check = "MISMATCH" if warnings else "OK"

    # Biaya putus kontrak (ETF) sesuai ToS Section 4
    etf = None
    months = _months_left(end_date) if end_date else 0
    if data_check == "OK" and end_date and contract_t in ETF_BASE:
        base, term = ETF_BASE[contract_t]
        etf = {
            "contract_type": contract_t,
            "contract_end_date": end_date,
            "months_left": months,
            "etf_if_cancel_now": round(base / term * months, 2),
            "formula": f"${base:.0f} / {term} months x {months} months left",
            "source": "TelcoMax_ToS.pdf Section 4",
        }

    # Promo dari katalog resmi
    offers = []
    if tenure is not None and tenure >= 24:
        offers.append({
            "code": "LOYAL10",
            "terms": PROMO_RULES["LOYAL10"],
            "price_before": round(bill, 2),
            "price_after": round(bill * 0.90, 2),
            "monthly_saving": round(bill * 0.10, 2),
        })
    if internet == "DSL":
        offers.append({
            "code": "FIBER20",
            "terms": PROMO_RULES["FIBER20"],
            "example_plan": "Fiber Basic",
            "price_before": FIBER_BASIC_PRICE,
            "price_after": round(FIBER_BASIC_PRICE * 0.80, 2),
            "duration": "first 12 months",
        })

    # Draf WA dari template tetap (bukan buatan AI)
    wa = None
    if offers and data_check == "OK":
        lines = [f"Halo Bapak/Ibu, kami dari tim pelanggan TelcoMax (ID pelanggan {customer_id})."]
        has_loyal = False
        for o in offers:
            if o["code"] == "LOYAL10":
                has_loyal = True
                when = (f" saat perpanjangan kontrak ({end_date})"
                        if data_check == "OK" and end_date and months > 0 else " saat perpanjangan")
                lines.append(
                    f"Terima kasih sudah berlangganan selama {tenure} bulan. "
                    f"Anda berhak mendapat potongan 10% (kode LOYAL10){when}: "
                    f"tagihan bulanan dari ${o['price_before']:.2f} menjadi ${o['price_after']:.2f}."
                )
            elif o["code"] == "FIBER20":
                start = "Ada juga pilihan" if has_loyal else "Anda bisa"
                lines.append(
                    f"{start} upgrade dari DSL ke paket Fiber dengan potongan 20% "
                    f"selama 12 bulan pertama (kode FIBER20)."
                )
        lines.append("Balas YA jika ingin kami bantu prosesnya.")
        wa = " ".join(lines)

    return json.dumps({
        "customer_id": customer_id,
        "reference_date": REFERENCE_DATE,
        "profile": {
            "contract": contract_c,
            "contract_end_date": end_date,
            "tenure_months": tenure,
            "monthly_charges": round(bill, 2),
            "internet_service": internet,
        },
        "data_check": data_check,
        "warnings": warnings,
        "eligible_promos": offers,
        "not_applicable": {
            "NEWCUST15": "only for new customers at sign-up",
            "BUNDLE25": "only for customers switching from a competitor",
        },
        "early_termination_fee": etf,
                "whatsapp_draft": wa or ("Draft held: contract data mismatch - run crosscheck first." if data_check == "MISMATCH" else "No catalog promo fits this customer - no draft generated. Escalate to a retention supervisor."),
        "approval_note": APPROVAL_NOTE,
        "source": "Promos: TelcoMax_PlanCatalog.pdf. ETF: TelcoMax_ToS.pdf Section 4. Rule-based, not a churn model score.",
    }, indent=2)