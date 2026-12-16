# KeepMe — Shared Interface Contract

This document is the single source of truth for all interfaces between the
Foundation branch (`main`) and the Agent+UI branch (`feat/agent-ui`).
Neither side may change these without updating this document first.

---

## 1. SQLite Database — `data/keepme.db`

Created by `src/pipeline/store.py`.  Read by `src/agent/tools.py`.

```sql
CREATE TABLE IF NOT EXISTS customers (
    customer_id      TEXT PRIMARY KEY,
    gender           TEXT,
    senior_citizen   INTEGER,       -- 0 or 1
    partner          TEXT,          -- 'Yes'/'No'
    dependents       TEXT,          -- 'Yes'/'No'
    tenure           INTEGER,
    phone_service    TEXT,
    multiple_lines   TEXT,
    internet_service TEXT,
    online_security  TEXT,
    online_backup    TEXT,
    device_protection TEXT,
    tech_support     TEXT,
    streaming_tv     TEXT,
    streaming_movies TEXT,
    contract         TEXT,          -- 'Month-to-month'/'One year'/'Two year'
    paperless_billing TEXT,
    payment_method   TEXT,
    monthly_charges  REAL,
    total_charges    REAL,
    churn            TEXT,          -- 'Yes'/'No'
    region           TEXT
);

CREATE TABLE IF NOT EXISTS contracts (
    contract_id      TEXT PRIMARY KEY,
    customer_id      TEXT REFERENCES customers(customer_id),
    contract_type    TEXT,
    start_date       TEXT,          -- ISO-8601 date string
    end_date         TEXT,
    monthly_rate     REAL,
    signed_scan_path TEXT           -- relative path under data/docs/scans/ or NULL
);

CREATE TABLE IF NOT EXISTS billing_monthly (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id      TEXT REFERENCES customers(customer_id),
    billing_month    TEXT,          -- 'YYYY-MM'
    amount_billed    REAL,
    amount_paid      REAL,
    balance          REAL
);

CREATE TABLE IF NOT EXISTS payments (
    payment_id       TEXT PRIMARY KEY,
    customer_id      TEXT REFERENCES customers(customer_id),
    payment_date     TEXT,
    amount           REAL,
    payment_method   TEXT,
    status           TEXT           -- 'paid'/'pending'/'failed'
);

CREATE TABLE IF NOT EXISTS plan_catalog (
    plan_id          TEXT PRIMARY KEY,
    plan_name        TEXT,
    plan_type        TEXT,          -- 'DSL'/'Fiber'/'Phone-only'/'Bundle'
    monthly_rate     REAL,
    features         TEXT,          -- comma-separated
    region           TEXT
);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id        TEXT PRIMARY KEY,
    customer_id      TEXT REFERENCES customers(customer_id),
    created_at       TEXT,
    issue_type       TEXT,
    priority         TEXT,          -- 'low'/'medium'/'high'
    status           TEXT,          -- 'open'/'resolved'/'escalated'
    resolved_at      TEXT
);

CREATE TABLE IF NOT EXISTS usage_summary (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id      TEXT REFERENCES customers(customer_id),
    month            TEXT,          -- 'YYYY-MM'
    data_gb          REAL,
    calls_min        INTEGER,
    sms_count        INTEGER,
    overage_charges  REAL
);

CREATE TABLE IF NOT EXISTS discounts_promos (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id      TEXT REFERENCES customers(customer_id),
    promo_code       TEXT,
    discount_pct     REAL,
    start_date       TEXT,
    end_date         TEXT,
    applied          INTEGER        -- 0 or 1
);

CREATE TABLE IF NOT EXISTS churn_labels (
    customer_id      TEXT PRIMARY KEY REFERENCES customers(customer_id),
    churn_flag       INTEGER,       -- 0 or 1
    churn_date       TEXT,
    churn_reason     TEXT
);

CREATE TABLE IF NOT EXISTS regional_revenue (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    region           TEXT,
    month            TEXT,          -- 'YYYY-MM'
    total_revenue    REAL,
    total_customers  INTEGER,
    arpu             REAL
);

CREATE TABLE IF NOT EXISTS retention_offers (
    offer_id         TEXT PRIMARY KEY,
    customer_id      TEXT REFERENCES customers(customer_id),
    offer_type       TEXT,
    discount_pct     REAL,
    offered_at       TEXT,
    accepted         INTEGER,       -- 0 or 1
    accepted_at      TEXT
);
```

---

## 2. ML Model Artifacts — `artifacts/`

Written by `src/ml/train.py`.  Read by `src/agent/tools.py`.

| File | Type | Contents |
|------|------|----------|
| `artifacts/best_model.pkl` | `sklearn.pipeline.Pipeline` | Full preprocessing+classifier pipeline. Call `.predict_proba(df)` where `df` has the columns in `feature_names.json`. |
| `artifacts/feature_names.json` | `list[str]` | Ordered list of feature column names expected by the model. |
| `artifacts/model_metadata.json` | `dict` | `{"model_name": str, "roc_auc": float, "f1": float, "precision": float, "recall": float, "threshold": float}` |
| `artifacts/label_encoders.pkl` | `dict[str, LabelEncoder]` | Fitted encoders for each categorical column, in case tools need raw → encoded mapping. |

The pipeline **internally handles** encoding and scaling — the caller only needs
to pass a DataFrame with the raw feature columns (strings for categoricals, floats
for numerics).

Feature columns (match `customers` table minus `customer_id` and `churn`):
```
gender, senior_citizen, partner, dependents, tenure, phone_service,
multiple_lines, internet_service, online_security, online_backup,
device_protection, tech_support, streaming_tv, streaming_movies,
contract, paperless_billing, payment_method, monthly_charges, total_charges
```

---

## 3. Tool Function Signatures — `src/agent/tools.py`

These are the exact signatures Agent 2 must implement.
Agent 1's pipeline + ML code must support them.

```python
def predict_churn(customer_id: str) -> str:
    """Predict churn risk for a single customer.
    Returns a JSON string:
    {
      "customer_id": "...",
      "churn_probability": 0.73,
      "churn_risk": "high",          # "high" >=0.65, "medium" 0.35-0.65, "low" <0.35
      "top_factors": ["Contract: Month-to-month", "Tenure: 3 months", ...],
      "monthly_charges": 89.50,
      "tenure": 3,
      "contract": "Month-to-month"
    }
    """

def query_customer_data(query: str) -> str:
    """Answer questions about customer data with financial analysis.
    Supports natural-language questions such as:
    - "How many high-risk customers are there?"
    - "What is the ARPU for Fiber customers?"
    - "Show me customers with billing discrepancies"
    - "What is the monthly revenue at risk from churn?"
    Returns a formatted text answer with supporting numbers.
    """

def retrieve_plan_terms(query: str) -> str:
    """Retrieve relevant passages from the plan comparison / ToS PDFs via RAG.
    Returns a formatted string with:
    - Relevant passage(s)
    - Source: filename + page or section
    Example return:
    'According to Section 3.2 of TelcoMax_ToS.pdf: "Early termination fees apply..."
     Source: TelcoMax_ToS.pdf, Section 3.2'
    """

def ocr_document(image_path: str) -> str:
    """OCR a scanned document PNG/JPG using the vision model on OpenRouter.
    image_path is relative to the project root or an absolute path.
    Returns the raw extracted text from the document.
    Raises ValueError if the file does not exist.
    """

def crosscheck_listing_vs_scan(customer_id: str, scan_path: str) -> str:
    """Compare OCR output from a scanned contract against the customer's DB record.
    1. Calls ocr_document(scan_path) to extract text.
    2. Looks up the customer in the DB.
    3. Compares: monthly_charges, contract_type, payment_method.
    Returns a JSON string:
    {
      "customer_id": "...",
      "scan_path": "...",
      "mismatches": [
        {"field": "monthly_charges", "db_value": 89.99, "scan_value": 79.99},
        ...
      ],
      "ocr_text_preview": "first 300 chars of OCR output..."
    }
    If no mismatches, "mismatches" is an empty list.
    """
```

---

## 4. Data Files — `data/raw/`

Written by `scripts/generate_mock_data.py`.
Read by `src/pipeline/ingest.py`.

| File | Format | Rows | Key columns |
|------|--------|------|-------------|
| `customers.csv` | CSV | 7 000 | customer_id (CUST_NNNN), all Telco schema cols + region |
| `services.csv` | CSV | ~14 000 | customer_id, service_type, service_name, start_date, end_date, is_active |
| `contracts.csv` | CSV | 7 000 | contract_id, customer_id, contract_type, start_date, end_date, monthly_rate, signed_scan_filename |
| `billing_monthly.csv` | CSV | ~84 000 | customer_id, billing_month (YYYY-MM), amount_billed, amount_paid, balance |
| `payments.csv` | CSV | ~70 000 | payment_id, customer_id, payment_date, amount, payment_method, status |
| `plan_catalog.csv` | CSV | 20 | plan_id, plan_name, plan_type, monthly_rate, features, region |
| `support_tickets.csv` | CSV | ~21 000 | ticket_id, customer_id, created_at, issue_type, priority, status, resolved_at |
| `usage_summary.csv` | CSV | ~84 000 | customer_id, month (YYYY-MM), data_gb, calls_min, sms_count, overage_charges |
| `discounts_promos.csv` | CSV | ~3 500 | customer_id, promo_code, discount_pct, start_date, end_date, applied |
| `churn_labels.csv` | CSV | 7 000 | customer_id, churn_flag (0/1), churn_date, churn_reason |
| `regional_revenue.xlsx` | XLSX | ~288 | region, month (YYYY-MM), total_revenue, total_customers, arpu |
| `retention_offers.csv` | CSV | ~5 000 | offer_id, customer_id, offer_type, discount_pct, offered_at, accepted (0/1), accepted_at |

### Deliberate Inconsistencies (required for cross-check testing)

The following inconsistencies MUST be present so the agent has something to find:

1. **Monthly charge mismatch (10 customers)**: In `customers.csv`, customers
   CUST_0001 … CUST_0010 have `monthly_charges` values that are $10–$20 higher
   than the corresponding `monthly_rate` in `contracts.csv` for the same period.

2. **Contract type mismatch (5%)**: ~350 customers have `contract = 'Month-to-month'`
   in `customers.csv` but `contract_type = 'Two year'` in `contracts.csv`.

3. **Duplicate billing rows (20 pairs)**: 20 customer×month pairs appear twice in
   `billing_monthly.csv` with different `amount_billed` values.

4. **Missing payment_method (~50 customers)**: `payment_method` is NULL/empty.

5. **Zero-charge active customers (15)**: `monthly_charges = 0.00` and `churn = 'No'`.

---

## 5. Scanned Documents — `data/docs/scans/`

Written by `scripts/generate_mock_data.py`.

8 PNG files, one per customer from CUST_0001 to CUST_0008.
Filename pattern: `contract_CUST_NNNN.png`

Each PNG contains (printed text on a noisy, slightly-rotated white background):
```
TelcoMax Communications
SERVICE AGREEMENT

Customer ID: CUST_NNNN
Customer Name: [fake name]
Contract Type: [Two year / One year / Month-to-month]
Monthly Rate: $XX.XX
Start Date: YYYY-MM-DD
Signed: [fake signature line]
```

**For customers CUST_0001, CUST_0003, CUST_0005**: the `Monthly Rate` in the PNG
must differ from the `monthly_charges` in `customers.csv` by $10–$20 (the
crosscheck tool should flag these).

---

## 6. RAG Corpus — `data/docs/pdfs/`

Written by `scripts/generate_mock_data.py` using `fpdf2`.

| File | Pages | Contents |
|------|-------|----------|
| `TelcoMax_ToS.pdf` | 6–8 | Full terms of service: early termination, billing disputes, service levels, cancellation, arbitration |
| `TelcoMax_PlanCatalog.pdf` | 4–5 | Plan comparison table, feature lists, pricing, promotional terms |

These PDFs are the RAG corpus loaded by `src/agent/rag.py`.
They **must** include a paragraph mentioning "prompt injection" or "automated
systems" so the injection test has realistic context.

---

## 7. MLflow Configuration

| Setting | Value |
|---------|-------|
| Experiment name | `keepme-churn-prediction` |
| Tracking URI (local) | `mlruns` (relative path, resolved at runtime) |
| Tracking URI (Docker) | `http://mlflow:5000` via `MLFLOW_TRACKING_URI` env var |
| Registered model name | `KeepMe-ChurnPredictor` |
| Minimum runs to log | 3 (LR, RF, XGB) |

---

## 8. Vector Store — `data/vectorstore/`

| Setting | Value |
|---------|-------|
| Backend | ChromaDB (persistent) |
| Persist directory | `data/vectorstore/` |
| Collection name | `plan_terms` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` (local, no API key needed) |
| Chunk size | 500 tokens |
| Chunk overlap | 50 tokens |

Built by `src/pipeline/store.py` after the PDFs are present.
Read by `src/agent/rag.py`.

---

## 9. Streamlit Tool-Step Event Format

Agent 2's `src/ui/app.py` renders tool call progress using this structure:

```python
@dataclass
class ToolStep:
    tool: str          # e.g. "predict_churn"
    input: dict        # e.g. {"customer_id": "CUST_0042"}
    status: str        # "running" | "completed" | "error"
    output: str | None # first 300 chars of result, or None while running
    duration_ms: int   # 0 while running, elapsed when completed
```

Display: show each step in an `st.expander` with tool name as title,
status badge (🔄 running / ✅ done / ❌ error), and collapsed-by-default output.

---

## 10. Prompt Injection Defense Contract

Implemented in `src/security/defense.py`.  Called by tools before passing
external text (OCR output, RAG chunks) to the LLM.

```python
def sanitize_external_text(text: str, source: str) -> str:
    """Remove or neutralise prompt-injection patterns in externally-sourced text.
    source: human-readable label (e.g. "OCR output", "RAG chunk") used in logs.
    Raises InjectionAttemptError if a severe pattern is detected.
    """

class InjectionAttemptError(Exception):
    """Raised when a prompt-injection attempt is detected and blocked."""
```

Patterns to detect (at minimum):
- `ignore (previous|all|above) instructions?`
- `you are now`
- `forget (everything|your instructions)`
- `system prompt:`
- `<\|im_start\|>` / `<\|im_end\|>` (token injection)
- `\[INST\]` / `\[/INST\]`
