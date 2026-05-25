from pydantic import BaseModel, Field
from typing import Optional, Literal


class BusinessContext(BaseModel):
    industry: Optional[str] = None
    employee_band: Optional[str] = None
    policy_tier: Optional[Literal["sme", "corporate", "enterprise"]] = None
    turnover_band: Optional[str] = None


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000)
    session_id: str = Field(..., min_length=5)
    business_context: Optional[BusinessContext] = None


class CitationItem(BaseModel):
    file: Optional[str] = None
    section: Optional[str] = None
    page: Optional[int] = None


class ChatResponse(BaseModel):
    answer: str
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    sources: list[CitationItem]
    reflections_used: int
    used_web_search: bool
    used_mcp_tools: list[str] = []
    compliance_passed: bool
    session_id: str
    pii_detected: bool = False


class HealthResponse(BaseModel):
    status: str
    model: str
    faiss_path: str
