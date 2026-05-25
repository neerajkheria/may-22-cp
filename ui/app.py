"""
ProShield Commercial Insurance AI Copilot — Streamlit Frontend
Run: streamlit run ui/app.py --server.port 8501
"""
import os
import uuid
import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ProShield Commercial Insurance Copilot",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for clean white styling ───────────────────────────────────────
st.markdown("""
<style>
    .confidence-high   { color: #1A6B35; font-weight: bold; }
    .confidence-medium { color: #7A4E00; font-weight: bold; }
    .confidence-low    { color: #8B0000; font-weight: bold; }
    .disclaimer-box {
        background: #FFF3CD;
        border-left: 4px solid #7A4E00;
        padding: 8px 12px;
        font-size: 0.85em;
        border-radius: 4px;
        margin-top: 8px;
    }
    .source-box {
        background: #F0F4F8;
        border-left: 3px solid #0A5C5C;
        padding: 6px 10px;
        font-size: 0.82em;
        border-radius: 3px;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏢 ProShield Copilot")
    st.markdown("Commercial & Business Insurance AI Assistant")
    st.markdown("---")

    st.markdown("### Business Context")
    st.caption("Optional — helps filter policy responses to your profile.")

    industry = st.selectbox("Industry / Business Type", [
        "", "IT Consultancy", "Restaurant / Café", "Construction Contractor",
        "Retail Shop", "Law Firm", "Marketing Agency", "Accountancy Firm",
        "Manufacturing", "Healthcare / Clinic", "Security Services",
        "Cleaning Company", "Architecture Practice", "Estate Agent", "Other",
    ])

    emp_band = st.selectbox("Number of Employees", [
        "", "1–5", "6–20", "21–50", "51–100", "101–250", "251–500", "500+",
    ])

    tier = st.selectbox("Policy Tier", ["", "sme", "corporate", "enterprise"])

    st.markdown("---")
    st.markdown("### Confidence Legend")
    st.markdown("🟢 **HIGH** — fully sourced from policy documents")
    st.markdown("🟡 **MEDIUM** — partially sourced (reflection used)")
    st.markdown("🔴 **LOW** — web search fallback; verify independently")

    st.markdown("---")
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

    st.caption("Session ID: " + st.session_state.get("session_id", "—")[:12] + "...")

# ── Session state ─────────────────────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🏢 ProShield Commercial Insurance AI Copilot")
st.caption(
    "Powered by Self-Reflective RAG (CRAG) · "
    "Covers: Property · Liability · Professional Indemnity · Cyber · Business Interruption · D&O"
)

# ── Suggested queries ─────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("#### 💡 Try asking:")
    cols = st.columns(2)
    suggestions = [
        "What does the Corporate Shield policy cover for escape of water damage?",
        "Does Professional Indemnity cover data breaches for an IT consultancy?",
        "What is the compulsory minimum Employers' Liability limit in the UK?",
        "What is the retroactive date in a PI policy and why does it matter?",
        "How is a Business Interruption claim calculated after a fire?",
        "What does the D&O Side A coverage protect?",
    ]
    for i, suggestion in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(suggestion, key=f"sug_{i}"):
                st.session_state._pending_query = suggestion
                st.rerun()

# ── Display message history ───────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            m = msg["meta"]
            conf_map  = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}
            conf_icon = conf_map.get(m.get("confidence", ""), "⚪")
            st.caption(
                f"{conf_icon} **Confidence:** {m.get('confidence', '—')}  |  "
                f"**Reflections:** {m.get('reflections', 0)}  |  "
                f"**Web search:** {'Yes' if m.get('web') else 'No'}  |  "
                f"**Compliance:** {'✅ Passed' if m.get('compliant') else '⚠️ Flagged'}"
            )
            if m.get("pii"):
                st.warning("⚠️ PII was detected and redacted from your query.")
            if m.get("sources"):
                with st.expander("📄 Source Citations", expanded=False):
                    for src in m["sources"]:
                        st.markdown(
                            f"<div class='source-box'>📄 <b>{src.get('file', '?')}</b> — "
                            f"{src.get('section', '?')}, p.{src.get('page', '?')}</div>",
                            unsafe_allow_html=True,
                        )

# ── Handle pending suggestion click ──────────────────────────────────────────
pending = st.session_state.pop("_pending_query", None)

# ── Chat input ────────────────────────────────────────────────────────────────
prompt = st.chat_input("Ask a commercial insurance question...") or pending

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Analysing policy documents..."):
            payload = {
                "query": prompt,
                "session_id": st.session_state.session_id,
                "business_context": {
                    "industry":      industry or None,
                    "employee_band": emp_band or None,
                    "policy_tier":   tier or None,
                },
            }
            try:
                resp = httpx.post(f"{API_URL}/chat", json=payload, timeout=60)
                resp.raise_for_status()
                data = resp.json()

                st.markdown(data["answer"])

                conf_map  = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}
                conf_icon = conf_map.get(data.get("confidence", ""), "⚪")
                st.caption(
                    f"{conf_icon} **Confidence:** {data.get('confidence', '—')}  |  "
                    f"**Reflections:** {data.get('reflections_used', 0)}  |  "
                    f"**Web search:** {'Yes' if data.get('used_web_search') else 'No'}  |  "
                    f"**Compliance:** {'✅ Passed' if data.get('compliance_passed') else '⚠️ Flagged'}"
                )

                if data.get("pii_detected"):
                    st.warning("⚠️ PII was detected and redacted from your query.")

                if data.get("sources"):
                    with st.expander("📄 Source Citations", expanded=False):
                        for src in data["sources"]:
                            st.markdown(
                                f"<div class='source-box'>📄 <b>{src.get('file', '?')}</b> — "
                                f"{src.get('section', '?')}, p.{src.get('page', '?')}</div>",
                                unsafe_allow_html=True,
                            )

                meta = {
                    "confidence":  data.get("confidence"),
                    "reflections": data.get("reflections_used", 0),
                    "web":         data.get("used_web_search", False),
                    "compliant":   data.get("compliance_passed", True),
                    "pii":         data.get("pii_detected", False),
                    "sources":     data.get("sources", []),
                }
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data["answer"],
                    "meta": meta,
                })

            except httpx.ConnectError:
                err = "❌ Cannot connect to the API. Is FastAPI running on port 8000?"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
            except Exception as e:
                err = f"❌ Error: {str(e)}"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
