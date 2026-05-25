import re
import logging
from dataclasses import dataclass, field
from app.crag.retriever import retrieve_chunks
from app.crag.grader import grade_all_chunks
from app.crag.rewriter import rewrite_query
from app.crag.generator import generate_response, format_context
from app.compliance.checker import compliance_check
from app.config import get_settings
from langchain_community.tools import DuckDuckGoSearchRun
import httpx

settings = get_settings()
logger   = logging.getLogger(__name__)

# DuckDuckGoSearchRun instantiated lazily — avoids ImportError on startup
# if duckduckgo-search is not yet installed or env is not fully loaded.
_web_search = None


def get_web_search():
    global _web_search
    if _web_search is None:
        _web_search = DuckDuckGoSearchRun()
    return _web_search


DISCLAIMER = (
    "This information is for guidance only. "
    "Please consult your broker or insurer for binding coverage confirmation."
)

# ── Intent keywords → MCP tool routing ───────────────────────────────────────
RISK_KEYWORDS = [
    "risk score", "risk profile", "risk rating", "risk tier",
    "how risky", "what risk", "risk assessment", "underwriting risk",
    "recommended limit", "recommended coverage", "cyber recommended",
    "pi recommended",
]

PREMIUM_KEYWORDS = [
    "premium", "how much does", "cost of insurance", "annual premium",
    "price of", "indicative premium", "benchmark premium",
    "what does it cost", "how much will", "insurance cost",
]

REGULATORY_KEYWORDS = [
    "compulsory", "mandatory", "legal requirement", "minimum limit",
    "required by law", "must have", "legally required", "fca require",
    "sra require", "cqc require", "hse require",
    "minimum cover", "statutory", "compliance requirement",
]


def detect_mcp_intent(query: str) -> list:
    """
    Analyse the user query and return a list of MCP tools to invoke.
    A single query may warrant multiple tools (e.g., risk + premium).

    Returns:
        List of tool names from: ["risk", "premium", "regulatory"]
    """
    q = query.lower()
    tools = []
    if any(kw in q for kw in RISK_KEYWORDS):
        tools.append("risk")
    if any(kw in q for kw in PREMIUM_KEYWORDS):
        tools.append("premium")
    if any(kw in q for kw in REGULATORY_KEYWORDS):
        tools.append("regulatory")
    return tools


def extract_business_type(query: str):
    """
    Attempt to extract a business type from the query string.
    Checks known business type names first, then falls back to regex patterns.
    """
    known_types = [
        "it consultancy", "restaurant", "cafe", "construction",
        "retail", "law firm", "solicitor", "accountancy", "marketing agency",
        "manufacturing", "healthcare", "pharmacy", "security", "cleaning",
        "architecture", "estate agent", "nursery", "childcare", "drone",
        "software", "pest control", "haulage", "logistics", "gym", "fitness",
    ]
    q = query.lower()
    for bt in known_types:
        if bt in q:
            return bt

    patterns = [
        r"for (?:a|an) ([\w\s]+?) (?:business|company|firm|practice)",
        r"as (?:a|an) ([\w\s]+?) (?:business|company|firm)",
        r"my ([\w\s]+?) (?:business|company|firm|practice)",
        r"running (?:a|an) ([\w\s]+?) (?:business|company)",
        r"operate (?:a|an) ([\w\s]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            return match.group(1).strip()
    return None


def extract_coverage_type(query: str):
    """Extract the coverage type being asked about from the query."""
    coverage_map = {
        "public liability":       "public liability",
        "employers liability":    "employers liability",
        "employers' liability":   "employers liability",
        "professional indemnity": "professional indemnity",
        " pi ":                   "professional indemnity",
        "cyber":                  "cyber",
        "business interruption":  "business interruption",
        "d&o":                    "directors officers",
        "directors":              "directors officers",
        "property":               "property",
        "buildings":              "property",
        "contents":               "property",
    }
    q = query.lower()
    for keyword, coverage in coverage_map.items():
        if keyword in q:
            return coverage
    return None


# ── MCP async callers ─────────────────────────────────────────────────────────

async def call_mcp_risk(business_type: str, employee_band: str = None):
    """Call the MCP risk score tool. Returns parsed JSON or None on failure."""
    if not business_type:
        return None
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{settings.mcp_server_url}/tools/risk/lookup",
                json={"business_type": business_type, "employee_band": employee_band},
            )
            if resp.status_code == 200:
                data = resp.json()
                logger.info(f"MCP risk: {len(data)} results for '{business_type}'")
                return {"tool": "risk_score", "results": data}
            logger.warning(f"MCP risk returned {resp.status_code} for '{business_type}'")
    except Exception as e:
        logger.error(f"MCP risk call failed: {e}")
    return None


async def call_mcp_premium(
    coverage_type: str,
    business_size: str = None,
    industry: str = None,
):
    """Call the MCP premium benchmark tool. Returns parsed JSON or None on failure."""
    if not coverage_type:
        return None
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{settings.mcp_server_url}/tools/premium/lookup",
                json={
                    "coverage_type":   coverage_type,
                    "business_size":   business_size,
                    "industry_sector": industry,
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                logger.info(f"MCP premium: results for '{coverage_type}'")
                return {"tool": "premium_benchmark", "results": data}
            logger.warning(f"MCP premium returned {resp.status_code}")
    except Exception as e:
        logger.error(f"MCP premium call failed: {e}")
    return None


async def call_mcp_regulatory(business_type: str, coverage_type: str = None):
    """Call the MCP regulatory minimum tool. Returns parsed JSON or None on failure."""
    if not business_type:
        return None
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(
                f"{settings.mcp_server_url}/tools/regulatory/lookup",
                json={
                    "business_type": business_type,
                    "coverage_type": coverage_type,
                    "jurisdiction":  "UK",
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                logger.info(f"MCP regulatory: {len(data)} results for '{business_type}'")
                return {"tool": "regulatory_minimum", "results": data}
            logger.warning(f"MCP regulatory returned {resp.status_code}")
    except Exception as e:
        logger.error(f"MCP regulatory call failed: {e}")
    return None


def format_mcp_context(mcp_results: list) -> str:
    """
    Format MCP tool results into clearly labelled text blocks
    the LLM can read and cite correctly.
    """
    if not mcp_results:
        return ""

    sections = []
    for result in mcp_results:
        if not result:
            continue
        tool = result.get("tool", "unknown")
        data = result.get("results", [])

        if tool == "risk_score" and data:
            lines = ["[Source: MCP Risk Score Tool — BusinessRiskProfile_ScoringTable.csv]"]
            for row in data[:3]:
                lines.append(
                    f"Business: {row.get('business_type')} | "
                    f"Sector: {row.get('industry_sector')} | "
                    f"Employees: {row.get('employee_band')} | "
                    f"Risk Score: {row.get('risk_score_1_to_10')}/10 | "
                    f"Tier: {row.get('risk_tier')} | "
                    f"Recommended PL: {row.get('recommended_pl_limit_gbp')} | "
                    f"PI Needed: {row.get('recommended_pi_flag')} | "
                    f"Cyber Needed: {row.get('recommended_cyber_flag')}"
                )
                if row.get("underwriting_notes"):
                    lines.append(f"Notes: {row['underwriting_notes']}")
            sections.append("\n".join(lines))

        elif tool == "premium_benchmark" and isinstance(data, dict):
            rows = data.get("results", [])
            lines = [
                "[Source: MCP Premium Benchmark Tool — PremiumBenchmark_Table.csv]",
                f"DISCLAIMER: {data.get('disclaimer', 'Indicative only — not a quotation.')}",
            ]
            for row in rows[:3]:
                lo  = row.get("indicative_annual_premium_low_gbp", 0)
                hi  = row.get("indicative_annual_premium_high_gbp", 0)
                mid = row.get("indicative_annual_premium_mid_gbp", 0)
                lines.append(
                    f"Coverage: {row.get('coverage_type')} | "
                    f"Size: {row.get('business_size')} | "
                    f"Sector: {row.get('industry_sector')} | "
                    f"Tier: {row.get('risk_tier')} | "
                    f"Range: £{lo:,}–£{hi:,}/yr | Mid: £{mid:,}/yr"
                )
                lines.append(f"Key factors: {row.get('key_rating_factors', '')}")
            sections.append("\n".join(lines))

        elif tool == "regulatory_minimum" and data:
            lines = ["[Source: MCP Regulatory Tool — RegulatoryMinimumCoverage_Table.csv]"]
            for row in data[:5]:
                min_limit = row.get("minimum_limit_gbp", 0)
                try:
                    min_limit_fmt = f"£{int(min_limit):,}"
                except (ValueError, TypeError):
                    min_limit_fmt = str(min_limit)
                lines.append(
                    f"Coverage: {row.get('coverage_type')} | "
                    f"Compulsory: {row.get('compulsory_flag')} | "
                    f"Minimum Limit: {min_limit_fmt} | "
                    f"Legislation: {row.get('governing_legislation')} | "
                    f"Regulator: {row.get('regulator')}"
                )
                if row.get("notes"):
                    lines.append(f"Notes: {row['notes']}")
            sections.append("\n".join(lines))

    return "\n\n---\n\n".join(sections)


# ── CRAGResult dataclass ──────────────────────────────────────────────────────

@dataclass
class CRAGResult:
    answer: str
    confidence: str                      # HIGH | MEDIUM | LOW
    sources: list = field(default_factory=list)
    reflections: int = 0
    used_web_search: bool = False
    used_mcp_tools: list = field(default_factory=list)
    compliance_passed: bool = True


# ── Main CRAG pipeline ────────────────────────────────────────────────────────

async def run_crag(
    query: str,
    doc_type: str = None,
    policy_tier: str = None,
    business_context: dict = None,
) -> CRAGResult:
    """
    Execute the full Self-Reflective (Corrective) RAG pipeline
    with integrated MCP tool calls for structured data lookups.

    Flow:
        0.  Detect MCP intent — which structured tools does this query need?
        0b. Call MCP tools alongside FAISS retrieval
        1.  Retrieve top-k chunks from FAISS
        2.  Grade chunks — pass if combined score >= threshold
        3a. If pass: generate from combined FAISS + MCP context
        3b. If fail: rewrite query and re-retrieve (max crag_max_reflections)
        4.  If all reflections exhausted: web search fallback
        5.  Compliance check on generated answer

    Args:
        query:            User's natural-language question.
        doc_type:         Optional FAISS metadata filter by coverage type.
        policy_tier:      Optional FAISS metadata filter by plan tier.
        business_context: Optional dict with keys: industry, employee_band, policy_tier.
    """
    current_query    = query
    reflections      = 0
    mcp_context_str  = ""
    used_mcp_tools   = []

    # ── Step 0: Detect MCP intent and extract entities ────────────────────
    mcp_tools_needed = detect_mcp_intent(query)
    business_type    = extract_business_type(query)
    coverage_type    = extract_coverage_type(query)
    employee_band    = None

    # Enrich from business_context passed from API
    if business_context:
        business_type = business_context.get("industry") or business_type
        employee_band = business_context.get("employee_band")
        if business_context.get("policy_tier"):
            policy_tier = business_context["policy_tier"]

    logger.info(
        f"MCP intent: {mcp_tools_needed} | "
        f"business_type='{business_type}' | "
        f"coverage_type='{coverage_type}'"
    )

    # ── Step 0b: Call MCP tools ───────────────────────────────────────────
    if mcp_tools_needed:
        mcp_results = []

        if "risk" in mcp_tools_needed:
            result = await call_mcp_risk(business_type, employee_band)
            if result:
                mcp_results.append(result)
                used_mcp_tools.append("risk_score")

        if "premium" in mcp_tools_needed:
            result = await call_mcp_premium(coverage_type, employee_band, business_type)
            if result:
                mcp_results.append(result)
                used_mcp_tools.append("premium_benchmark")

        if "regulatory" in mcp_tools_needed:
            result = await call_mcp_regulatory(business_type, coverage_type)
            if result:
                mcp_results.append(result)
                used_mcp_tools.append("regulatory_minimum")

        mcp_context_str = format_mcp_context(mcp_results)
        if mcp_context_str:
            logger.info(
                f"MCP context: {len(mcp_context_str)} chars "
                f"from tools: {used_mcp_tools}"
            )

    # ── Steps 1–3: CRAG reflection loop ──────────────────────────────────
    good_chunks = []

    for attempt in range(settings.crag_max_reflections + 1):

        # Step 1: Retrieve from FAISS
        chunks = retrieve_chunks(current_query, doc_type, policy_tier, k=6)
        logger.info(f"Attempt {attempt + 1}: retrieved {len(chunks)} chunks from FAISS")

        # Step 2: Grade chunks
        good_chunks, avg_score = grade_all_chunks(current_query, chunks)
        logger.info(
            f"Grading: {len(good_chunks)}/{len(chunks)} passed, "
            f"avg={avg_score:.2f}, threshold={settings.crag_relevance_threshold}"
        )

        if good_chunks:
            break  # Sufficient quality — proceed to generate

        # MCP-only shortcut: if MCP has data and this is attempt 0,
        # don't burn a reflection — generate from MCP context directly.
        if mcp_context_str and attempt == 0:
            logger.info(
                "No FAISS chunks passed but MCP context available — "
                "generating from MCP data only."
            )
            break

        # Step 3b: Rewrite and re-retrieve
        if attempt < settings.crag_max_reflections:
            reflections += 1
            failure_reason = (
                f"Only {len(good_chunks)}/{len(chunks)} chunks passed "
                f"threshold {settings.crag_relevance_threshold}. "
                f"Average combined score: {avg_score:.2f}."
            )
            current_query = rewrite_query(query, attempt + 1, failure_reason)
            logger.info(f"Rewritten query (attempt {attempt + 1}): {current_query}")

        else:
            # Web search fallback — all reflections exhausted, no MCP data either
            logger.warning("CRAG: all reflections exhausted — triggering web search")
            try:
                web_result = get_web_search().run(query)
            except Exception as e:
                logger.error(f"Web search failed: {e}")
                web_result = "Web search unavailable."

            answer = (
                f"**[LOW CONFIDENCE — based on web search, "
                f"not a verified policy document]**\n\n"
                f"{web_result}\n\n"
                f"{DISCLAIMER}"
            )
            return CRAGResult(
                answer=answer,
                confidence="LOW",
                sources=[],
                reflections=reflections,
                used_web_search=True,
                used_mcp_tools=used_mcp_tools,
                compliance_passed=True,
            )

    # ── Step 3a: Generate ─────────────────────────────────────────────────
    # Combine FAISS context with MCP structured data context.
    faiss_context    = format_context(good_chunks) if good_chunks else ""
    combined_context = "\n\n---\n\n".join(
        filter(None, [faiss_context, mcp_context_str])
    )

    # Determine confidence
    if not good_chunks and mcp_context_str:
        confidence = "MEDIUM"   # MCP data only
    elif reflections == 0:
        confidence = "HIGH"     # First-attempt FAISS pass
    else:
        confidence = "MEDIUM"   # Needed reflection

    logger.info(
        f"Generating | confidence={confidence} | "
        f"faiss_chunks={len(good_chunks)} | mcp_tools={used_mcp_tools}"
    )

    answer = generate_response(current_query, good_chunks, confidence, combined_context)

    # ── Step 4: Compliance check ──────────────────────────────────────────
    checked_answer, compliant = compliance_check(answer)

    # Build sources from FAISS chunks
    sources = [
        {
            "file":    c.metadata.get("source_file"),
            "section": c.metadata.get("section_title"),
            "page":    c.metadata.get("page_num"),
        }
        for c in good_chunks
    ]

    # Append MCP tool sources
    tool_file_map = {
        "risk_score":         "BusinessRiskProfile_ScoringTable.csv",
        "premium_benchmark":  "PremiumBenchmark_Table.csv",
        "regulatory_minimum": "RegulatoryMinimumCoverage_Table.csv",
    }
    for tool in used_mcp_tools:
        sources.append({
            "file":    tool_file_map.get(tool, tool),
            "section": "Structured data lookup via MCP tool server",
            "page":    None,
        })

    return CRAGResult(
        answer=checked_answer,
        confidence=confidence,
        sources=sources,
        reflections=reflections,
        used_web_search=False,
        used_mcp_tools=used_mcp_tools,
        compliance_passed=compliant,
    )
