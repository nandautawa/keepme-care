"""KeepMe Streamlit UI — streaming chat with live tool-call display."""
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="KeepMe — Churn Advisor",
    page_icon="📞",
    layout="wide",
)

# Hosted deploys (Fly.io, Streamlit Cloud) have no setup service: make the repo
# root importable and generate data / train the model once per volume.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@st.cache_resource(show_spinner=False)
def _bootstrap() -> bool:
    if "MLFLOW_TRACKING_URI" not in os.environ:
        (_ROOT / "mlruns").mkdir(exist_ok=True)
        os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{_ROOT}/mlruns/mlflow.db"
    from scripts.setup import main as setup_main
    setup_main()  # idempotent: skips steps whose outputs already exist
    return True


with st.spinner("First start: preparing data and training the model (a few minutes)…"):
    _bootstrap()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ToolStep:
    tool: str
    input: dict = field(default_factory=dict)
    status: str = "running"      # "running" | "completed" | "error"
    output: Optional[str] = None
    duration_ms: int = 0


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def render_tool_steps(steps: list[ToolStep]) -> None:
    for step in steps:
        if step.status == "running":
            icon = "🔄"
        elif step.status == "completed":
            icon = "✅"
        else:
            icon = "❌"
        dur = f" ({step.duration_ms}ms)" if step.duration_ms > 0 else ""
        with st.expander(f"{icon} `{step.tool}`{dur}", expanded=(step.status == "running")):
            st.caption("Input:")
            st.json(step.input, expanded=False)
            if step.output:
                st.caption("Output preview:")
                preview = step.output[:400]
                if len(step.output) > 400:
                    preview += "…"
                st.code(preview, language=None)


def _extract_tool_calls(msg) -> list[dict]:
    if hasattr(msg, "tool_calls") and msg.tool_calls:
        return list(msg.tool_calls)
    if hasattr(msg, "additional_kwargs"):
        raw = msg.additional_kwargs.get("tool_calls", [])
        if raw:
            return raw
    return []


def run_agent_stream(agent, user_input: str) -> tuple[str, list[ToolStep]]:
    """
    Stream the deepagents agent using stream_mode='values'.
    Returns (final_answer, list_of_tool_steps).
    Shows tool calls and final answer live in the Streamlit UI.
    """
    tool_steps: list[ToolStep] = []
    final_answer = ""
    timers: dict[str, float] = {}

    tools_slot = st.empty()
    answer_slot = st.empty()

    for chunk in agent.stream(
        {"messages": [("user", user_input)]},
        stream_mode="values",
    ):
        messages = chunk.get("messages", [])
        if not messages:
            continue
        latest = messages[-1]

        # LLM issued tool call(s)
        tcs = _extract_tool_calls(latest)
        if tcs:
            for tc in tcs:
                name = tc.get("name") or (tc.get("function", {}).get("name", "?"))
                args = tc.get("args") or {}
                if not args and "function" in tc:
                    try:
                        args = json.loads(tc["function"].get("arguments", "{}"))
                    except Exception:
                        args = {}
                step = ToolStep(tool=name, input=args, status="running")
                tool_steps.append(step)
                timers[name] = time.time()
            with tools_slot.container():
                st.markdown("**Tool calls:**")
                render_tool_steps(tool_steps)

        # Tool execution result (message with a .name attribute, no tool_calls)
        elif hasattr(latest, "name") and latest.name and not tcs:
            tool_name = latest.name
            for step in reversed(tool_steps):
                if step.tool == tool_name and step.status == "running":
                    step.status = "completed"
                    step.output = str(latest.content)
                    elapsed = time.time() - timers.get(tool_name, time.time())
                    step.duration_ms = int(elapsed * 1000)
                    break
            with tools_slot.container():
                st.markdown("**Tool calls:**")
                render_tool_steps(tool_steps)

        # Final AI response
        elif (
            hasattr(latest, "content")
            and isinstance(latest.content, str)
            and latest.content
            and not tcs
            and not (hasattr(latest, "name") and latest.name)
        ):
            final_answer = latest.content
            answer_slot.markdown(final_answer)

    return final_answer, tool_steps


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def sidebar() -> None:
    with st.sidebar:
        st.header("📋 Customer Panel")

        mode = st.radio("Select customer by", ["Customer ID", "CSV Upload"], horizontal=True)
        selected: Optional[str] = None

        if mode == "Customer ID":
            selected = st.text_input("Customer ID", placeholder="CUST_0042")
        else:
            uploaded = st.file_uploader("Upload CSV with customer_id column", type=["csv"])
            if uploaded:
                import pandas as pd
                try:
                    df_up = pd.read_csv(uploaded)
                    if "customer_id" in df_up.columns:
                        ids = df_up["customer_id"].dropna().tolist()
                        selected = st.selectbox("Select customer", ids)
                    else:
                        st.warning("CSV must have a 'customer_id' column.")
                except Exception as e:
                    st.error(f"Could not read CSV: {e}")

        if selected:
            st.session_state["selected_customer"] = selected.strip()

        cid: Optional[str] = st.session_state.get("selected_customer")
        if cid:
            st.info(f"Active: **{cid}**")
            if st.button("🔮 Predict Churn Risk", use_container_width=True):
                with st.spinner("Running prediction..."):
                    try:
                        from src.agent.tools import predict_churn
                        result = json.loads(predict_churn.invoke({"customer_id": cid}))
                        if "error" in result:
                            st.error(result["error"])
                        else:
                            prob = result.get("churn_probability", 0)
                            risk = result.get("churn_risk", "unknown")
                            col1, col2 = st.columns(2)
                            col1.metric("Churn Probability", f"{prob:.1%}")
                            badge = {
                                "high": "🔴 HIGH",
                                "medium": "🟡 MEDIUM",
                                "low": "🟢 LOW",
                            }.get(risk, risk.upper())
                            col2.metric("Risk Level", badge)
                            factors = result.get("top_factors", [])
                            if factors:
                                st.caption("Contributing factors:")
                                for fac in factors:
                                    st.markdown(f"• {fac}")
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

        st.divider()

        # Scan crosscheck widget
        st.subheader("🔍 Document Crosscheck")
        scan_cid = st.text_input("Customer ID for scan", placeholder="CUST_0001",
                                 key="scan_cid")
        scan_name = st.text_input("Scan filename", placeholder="contract_CUST_0001.png",
                                  key="scan_name")
        if st.button("Run Crosscheck", use_container_width=True):
            if scan_cid and scan_name:
                with st.spinner("OCR + crosscheck in progress..."):
                    try:
                        from src.agent.tools import crosscheck_listing_vs_scan
                        result = json.loads(crosscheck_listing_vs_scan.invoke({
                            "customer_id": scan_cid,
                            "scan_path": scan_name,
                        }))
                        if "error" in result:
                            st.error(result["error"])
                        elif result.get("mismatch_count", 0) > 0:
                            st.warning(f"⚠️ {result['mismatch_count']} mismatch(es) found!")
                            for m in result.get("mismatches", []):
                                st.markdown(
                                    f"**{m['field']}**: DB=`{m['db_value']}` → "
                                    f"Scan=`{m['scan_value']}`"
                                )
                        else:
                            st.success("✅ Records match — no discrepancies.")
                    except Exception as e:
                        st.error(f"Crosscheck failed: {e}")
            else:
                st.warning("Please enter both customer ID and scan filename.")

        st.divider()
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        st.caption("KeepMe v1.0 | deepagents + LangChain + Streamlit")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("📞 KeepMe — Telecom Churn Advisor")
    st.caption(
        "AI-powered retention assistant for TelcoMax | "
        "Tool calls stream live · Sources shown for every retrieval"
    )

    # Session state init
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "selected_customer" not in st.session_state:
        st.session_state.selected_customer = None
    if "agent" not in st.session_state:
        with st.spinner("Loading KeepMe agent (first load may take a moment)…"):
            try:
                from src.agent.agent import create_keepme_agent
                st.session_state.agent = create_keepme_agent()
            except Exception as e:
                st.error(
                    f"Failed to load agent: {e}\n\n"
                    "Check that your `.env` file exists and `LLM_API_KEY` is set."
                )
                st.session_state.agent = None

    sidebar()

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    prompt = st.chat_input(
        "Ask about churn risk, billing, plan terms, or scan a document…"
    )

    if prompt:
        if not st.session_state.agent:
            st.warning("Agent not loaded. Check your `.env` file.")
            return

        # Prepend selected customer context
        full_prompt = prompt
        cid = st.session_state.get("selected_customer")
        if cid:
            full_prompt = f"[Working with customer {cid}] {prompt}"

        # Render user message
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Stream agent response
        with st.chat_message("assistant"):
            answer, _ = run_agent_stream(st.session_state.agent, full_prompt)

        if answer:
            st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
