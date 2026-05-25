import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.models import ChatRequest, ChatResponse, CitationItem, HealthResponse
from app.crag.pipeline import run_crag
from app.guardrails.rails import (
    scan_input_pii, redact_pii,
    check_prompt_injection, check_off_topic,
    apply_output_guardrails,
)
from app.config import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
settings = get_settings()

app = FastAPI(
    title="ProShield Commercial Insurance AI Copilot",
    version="1.0",
    description=(
        "Self-Reflective RAG (CRAG) copilot for commercial and business insurance. "
        "Covers: Commercial Property, Public & Employers Liability, Professional Indemnity, "
        "Cyber Liability, Business Interruption, D&O Liability."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model=settings.openai_model,
        faiss_path=settings.faiss_index_path,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    Main chat endpoint. Accepts a commercial insurance query and returns a
    CRAG-generated, compliance-checked, guardrail-screened response.
    """
    # ── 1. Input guardrails ───────────────────────────────────────────────
    if check_prompt_injection(req.query):
        return ChatResponse(
            answer="I cannot process that request. Please ask a commercial insurance question.",
            confidence="HIGH",
            sources=[],
            reflections_used=0,
            used_web_search=False,
            compliance_passed=True,
            session_id=req.session_id,
        )

    if check_off_topic(req.query):
        return ChatResponse(
            answer=(
                "I can only assist with commercial and business insurance questions. "
                "Please ask about coverage, claims, premiums, risk assessment, or compliance."
            ),
            confidence="HIGH",
            sources=[],
            reflections_used=0,
            used_web_search=False,
            compliance_passed=True,
            session_id=req.session_id,
        )

    has_pii, pii_types = scan_input_pii(req.query)
    clean_query = redact_pii(req.query) if has_pii else req.query
    if has_pii:
        logger.warning(f"PII detected and redacted: {pii_types}")

    # ── 2. Extract business context for CRAG metadata filtering ──────────
    policy_tier = None
    if req.business_context:
        policy_tier = req.business_context.policy_tier

    # ── 3. Run CRAG pipeline ──────────────────────────────────────────────
    try:
        result = await run_crag(
            query=clean_query,
            doc_type=None,
            policy_tier=policy_tier,
            business_context=req.business_context.model_dump() if req.business_context else None,
        )
    except Exception as e:
        logger.error(f"CRAG pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Pipeline error — please retry.")

    # ── 4. Output guardrails ──────────────────────────────────────────────
    safe_answer, guardrail_passed = apply_output_guardrails(result.answer, [])

    return ChatResponse(
        answer=safe_answer,
        confidence=result.confidence,
        sources=[CitationItem(**s) for s in result.sources],
        reflections_used=result.reflections,
        used_web_search=result.used_web_search,
        used_mcp_tools=result.used_mcp_tools,
        compliance_passed=result.compliance_passed and guardrail_passed,
        session_id=req.session_id,
        pii_detected=has_pii,
    )


@app.post("/ingest")
def trigger_ingest():
    """Trigger a background re-index of the data/pdfs directory."""
    import subprocess
    subprocess.Popen(["python", "ingest/build_index.py"])
    return {"message": "Ingestion started in background. Check logs for progress."}
