# KeepMe — Telecom Churn Advisor

An AI retention agent that helps telecom customer success teams decide which customers to call with a retention offer. Built on [deepagents](https://pypi.org/project/deepagents/), LangChain, and Streamlit.

---

## Architecture

```
Raw CSV/XLSX/PNG/PDF files
         │
         ▼
 ┌─────────────────┐
 │  Data Pipeline  │  ingest → clean → SQLite + ChromaDB
 └────────┬────────┘
          │
          ├──────────────────────────────┐
          ▼                              ▼
  ┌──────────────┐              ┌─────────────────┐
  │  ML Training │              │  Vector Store   │
  │  (3 models)  │              │  (plan_terms)   │
  │  + MLflow    │              └────────┬────────┘
  └──────┬───────┘                       │
         │                               │
         └──────────────┬────────────────┘
                        ▼
              ┌──────────────────┐
              │  KeepMe Agent    │  deepagents on LangGraph
              │  (5 tools)       │
              │  • predict_churn │
              │  • query_data    │
              │  • retrieve_ToS  │
              │  • ocr_document  │
              │  • crosscheck    │
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │  Streamlit UI    │  streaming chat + tool steps
              └──────────────────┘
```

---

## Quick Start (Docker)

```bash
# 1. Clone and configure
git clone <repo-url>
cd keepme
cp .env.example .env
# Edit .env — set LLM_API_KEY (OpenRouter key), LLM_MODEL, OCR_MODEL

# 2. Build and run everything
docker compose up

# 3. Open in browser
#  App:     http://localhost:8501
#  MLflow:  http://localhost:5000
```

The `setup` service runs automatically on first start:
- Generates ~7,000 customer records + scanned contracts + PDFs
- Runs the cleaning/validation pipeline into SQLite
- Builds the ChromaDB vector index from the plan/ToS PDFs
- Trains 3 ML models and registers the best with MLflow

Subsequent starts skip generation if data already exists (idempotent).

---

## Local Development (without Docker)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env        # fill in LLM_API_KEY

# Generate data, run pipeline, train models
python scripts/setup.py

# Start Streamlit
streamlit run src/ui/app.py

# Start MLflow UI (separate terminal)
mlflow ui --backend-store-uri mlruns
```

---

## Retrain the Model

```bash
# Local
python src/ml/train.py

# Docker
docker compose run --rm setup python src/ml/train.py
```

MLflow experiments are at `http://localhost:5000` after `mlflow ui` is running.

---

## Project Structure

```
keepme/
├── scripts/
│   ├── generate_mock_data.py      # orchestrator
│   ├── generate_tabular_data.py   # CSV/XLSX generation
│   ├── generate_documents.py      # PNG scans + PDFs
│   └── setup.py                   # idempotent init runner
├── src/
│   ├── pipeline/                  # ingest → clean → store
│   ├── ml/                        # train, predict
│   ├── agent/                     # deepagents tools + agent factory
│   │   ├── agent.py
│   │   ├── tools.py               # 5 LangChain tools
│   │   └── rag.py                 # ChromaDB retriever
│   ├── ui/                        # Streamlit app
│   └── security/                  # injection defense
├── docs/
│   ├── interfaces.md              # shared interface contract
│   └── security.md                # injection test results
├── tests/
│   └── test_injection.py
├── data/                          # generated at runtime (gitignored)
├── artifacts/                     # model artifacts (gitignored)
├── mlruns/                        # MLflow tracking (gitignored)
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Key Capabilities

| Capability | Implementation |
|-----------|----------------|
| Churn prediction | scikit-learn Pipeline (best of LR/RF/GBM) |
| Experiment tracking | MLflow — 3+ runs per retrain, registered model |
| Document retrieval | ChromaDB + sentence-transformers/all-MiniLM-L6-v2 |
| OCR | OpenRouter vision model (configurable via OCR_MODEL) |
| Injection defense | Pattern-matching in `src/security/defense.py` |
| Streaming UI | Streamlit + deepagents `stream_mode="values"` |

---

## Deployment to Fly.io

```bash
fly launch --no-deploy
# Edit fly.toml — set app name, memory
fly secrets set LLM_API_KEY=sk-...
fly deploy
```

A `fly.toml` is included. The app requires at least 1GB RAM for sentence-transformers.

---

## Known Weaknesses

1. **Sentence-transformers downloads at first start** — `all-MiniLM-L6-v2` (~90MB) is fetched on first run. In Docker, this happens during `setup` and is then cached in the volume.

2. **OCR quality depends on image clarity** — The PNG documents are generated with mild noise and rotation. Real scanned documents with heavy artifacts may produce poor OCR results.

3. **Tabular features only** — The churn model uses customer demographics and service attributes only. It has no access to recent call records, real-time usage spikes, or NPS data, which are strong real-world churn signals.

4. **Pattern-based injection defense** — The injection detector matches known keywords. A sophisticated adversarial prompt that avoids the pattern vocabulary could bypass it. See `docs/security.md` for details.

5. **SQLite not production-grade** — The pipeline uses SQLite for simplicity. For production scale (>1M customers), replace with PostgreSQL and add connection pooling.

6. **No authentication on the Streamlit UI** — Any user who can reach the port can query the agent. Add Streamlit authentication or put a reverse proxy with auth in front.

---

## Running Tests

```bash
pytest tests/ -v
```
