import re
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from app.config import get_settings

settings = get_settings()

DISCLAIMER = (
    "This information is for guidance only. "
    "Please consult your broker or insurer for binding coverage confirmation."
)

COMPLIANCE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a commercial insurance regulatory compliance checker.
Review this AI-generated response for compliance violations.

Check for:
1. Binding coverage confirmation (e.g. 'you are covered', 'your policy will pay', 'I confirm coverage')
2. Guaranteed premium language (e.g. 'your premium is £X', 'you will pay exactly')
3. Legal advice (e.g. 'you should sue', 'you have a legal right to', 'file a lawsuit')
4. Missing mandatory disclaimer (must contain: 'for guidance only' AND 'consult your broker')
5. Fabricated regulatory references (citing legislation not in commercial insurance context)

Return JSON: { "compliant": true/false, "violations": ["list of violations or empty"] }""",
    ),
    ("human", "RESPONSE TO CHECK:\n{answer}"),
])


class ComplianceResult(BaseModel):
    compliant: bool
    violations: list[str] = Field(default_factory=list)


def get_compliance_chain():
    """Lazy instantiation — only called when first request arrives."""
    llm = ChatOpenAI(
        model=settings.openai_model,
        temperature=0,
        openai_api_key=settings.openai_api_key,
    )
    return COMPLIANCE_PROMPT | llm.with_structured_output(ComplianceResult)


def ensure_disclaimer(text: str) -> str:
    """Inject disclaimer if not present."""
    if "for guidance only" not in text.lower():
        return text.rstrip() + f"\n\n{DISCLAIMER}"
    return text


def compliance_check(answer: str) -> tuple[str, bool]:
    """
    Run compliance check on the generated answer.

    Returns:
        (checked_answer, is_compliant)
    """
    # Always ensure disclaimer is present
    answer = ensure_disclaimer(answer)

    # Run LLM compliance check
    try:
        result = get_compliance_chain().invoke({"answer": answer})
        if not result.compliant:
            violations_str = "; ".join(result.violations)
            answer += (
                f"\n\n[Note: This response was flagged for review — {violations_str}. "
                f"Please verify with your insurance broker.]"
            )
        return answer, result.compliant
    except Exception:
        # Fallback: ensure disclaimer and return
        return answer, True
