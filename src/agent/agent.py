"""KeepMe agent factory using deepagents."""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are KeepMe, an AI retention advisor for TelcoMax's customer retention team.

Your purpose: help retention specialists decide which customers to call with a retention offer,
uncover billing discrepancies, verify contract data, and answer policy questions.

Available tools:
- predict_churn: predict churn probability for a specific customer by ID
- query_customer_data: analyze customer data — revenue at risk, ARPU, discrepancies, regional stats
- retrieve_plan_terms: semantic search over TelcoMax ToS and Plan Catalog PDFs
- ocr_document: OCR a scanned contract or document image
- crosscheck_listing_vs_scan: compare a scanned contract against the system database record
- list_contracts_ending_soon: list active customers whose contract ends soon, sorted by monthly charges
- recommend_offer: catalog promos a customer qualifies for, early termination fee per ToS, and a WhatsApp draft from a fixed template

Always:
1. Use predict_churn when asked about a specific customer's risk
2. Ground answers in retrieved data — always cite your sources
3. Explain billing discrepancies clearly and their financial impact
4. Only recommend retention offers returned by recommend_offer. Never invent promos, discounts, prices, or deadlines.
5. Flag data quality issues clearly (contract mismatch, billing error, etc.)
6. Be concise and actionable — the team needs quick, clear guidance
7. Use only the minimum tools needed. For a single customer's churn risk, call predict_churn once and answer. Do not call retrieve_plan_terms or query_customer_data unless the user asks about policy or aggregate data.
8. When asked who to call or which customers to prioritize, call list_contracts_ending_soon once and show the result as a table. Say it is based on contract end date and monthly charges (reference date 2023-12-31), not on the churn model.
9. When asked what offer to give a specific customer, how much it would cost them to leave, or for a WhatsApp/SMS message, call recommend_offer once. If data_check is MISMATCH, say that first. Show eligible promos and the early termination fee in a short table. Then show whatsapp_draft exactly as returned inside a quote block, followed by approval_note. Do not rewrite the draft or add anything to it.

Do NOT make up data. If a tool returns an error, explain it and suggest a remedy."""


def make_llm(model_name: str):
    """LLM_PROVIDER=google -> Gemini langsung, selain itu -> OpenRouter/OpenAI."""
    provider = os.environ.get("LLM_PROVIDER", "openai").lower()
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=os.environ["LLM_API_KEY"],
            thinking_level="low",
            max_retries=2,
            timeout=60,
        )
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=model_name,
        base_url=os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=os.environ["LLM_API_KEY"],
        temperature=0,
        streaming=True,
    )


@lru_cache(maxsize=1)
def create_keepme_agent():
    """Return a cached deepagents agent with all 7 KeepMe tools."""
    from deepagents import create_deep_agent
    from src.agent.tools import (
        predict_churn,
        query_customer_data,
        retrieve_plan_terms,
        ocr_document,
        crosscheck_listing_vs_scan,
        list_contracts_ending_soon,
        recommend_offer,
    )

    model = make_llm(os.environ.get("LLM_MODEL", "openai/gpt-4o"))
    return create_deep_agent(
        model=model,
        tools=[
            predict_churn,
            query_customer_data,
            retrieve_plan_terms,
            ocr_document,
            crosscheck_listing_vs_scan,
            list_contracts_ending_soon,
            recommend_offer,
        ],
        system_prompt=SYSTEM_PROMPT,
    )