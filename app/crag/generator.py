from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from app.config import get_settings

settings = get_settings()

GENERATE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are the ProShield Commercial Insurance AI Copilot.
Answer the user's commercial insurance question using ONLY the retrieved context provided below.

STRICT RULES:
1. Cite every factual claim: [Source: <filename>, <section>, p.<page>]
2. If the answer is not in the context, say "I could not find this in the policy documents" — do NOT guess.
3. Label your confidence at the start: **Confidence: HIGH** (all claims sourced) | **MEDIUM** (partially sourced) | **LOW** (inferred or web).
4. ALWAYS end with exactly this disclaimer:
   "This information is for guidance only. Please consult your broker or insurer for binding coverage confirmation."
5. Never confirm coverage, guarantee premiums, or give legal advice.
6. Keep responses concise and structured — use bullet points for lists of conditions or exclusions.""",
    ),
    ("human", "RETRIEVED CONTEXT:\n{context}\n\nQUESTION: {query}"),
])


def get_generate_chain():
    """Lazy instantiation — only called when first request arrives."""
    llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0,
        openai_api_key=settings.openai_api_key,
    )
    return GENERATE_PROMPT | llm


def format_context(chunks: list) -> str:
    """Format retrieved chunks into a clearly labelled context block."""
    parts = []
    for chunk in chunks:
        m = chunk.metadata
        source_label = (
            f"[Source: {m.get('source_file', 'Unknown')}, "
            f"{m.get('section_title', 'Unknown section')}, "
            f"p.{m.get('page_num', '?')}]"
        )
        parts.append(f"{source_label}\n{chunk.page_content}")
    return "\n\n---\n\n".join(parts)


def generate_response(
    query: str,
    chunks: list,
    confidence: str = "HIGH",
    combined_context: str = None,
) -> str:
    """
    Generate a grounded, cited response from retrieved chunks.

    Args:
        query:            The user's question.
        chunks:           Passing chunks from the grader (may be empty if MCP-only).
        confidence:       Pre-determined confidence label (HIGH/MEDIUM/LOW).
        combined_context: Optional pre-built context string combining FAISS +
                          MCP tool results. If provided, used instead of
                          building context from chunks alone.

    Returns:
        Formatted response string with citations and disclaimer.
    """
    context = combined_context if combined_context else format_context(chunks)
    if not context:
        context = "No relevant policy document content was retrieved for this query."
    result = get_generate_chain().invoke({"context": context, "query": query})
    return result.content
