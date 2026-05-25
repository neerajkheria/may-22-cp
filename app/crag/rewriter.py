from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from app.config import get_settings

settings = get_settings()

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a commercial insurance query optimiser.
The original query failed to retrieve sufficiently relevant policy document chunks.
Rewrite the query using:
  - More specific insurance terminology (policy section names, clause references)
  - A different angle (broader/narrower scope, alternative phrasing)
  - Explicit coverage type if implied (e.g., add 'Professional Indemnity' if context suggests it)
Return ONLY the rewritten query — no explanation, no preamble.""",
    ),
    (
        "human",
        "ORIGINAL QUERY: {query}\n\n"
        "REFLECTION ATTEMPT: {attempt_num}\n\n"
        "REASON FOR FAILURE: {failure_reason}\n\n"
        "Rewritten query:",
    ),
])


def get_rewriter_chain():
    """Lazy instantiation — only called when first request arrives."""
    llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0.2,
        openai_api_key=settings.openai_api_key,
    )
    return REWRITE_PROMPT | llm


def rewrite_query(query: str, attempt: int, failure_reason: str) -> str:
    """
    Rewrite a query that failed retrieval grading.

    Args:
        query:          Original user query.
        attempt:        Reflection iteration number (1 or 2).
        failure_reason: Short description of why grading failed.

    Returns:
        Rewritten query string.
    """
    result = get_rewriter_chain().invoke({
        "query": query,
        "attempt_num": attempt,
        "failure_reason": failure_reason,
    })
    return result.content.strip()
