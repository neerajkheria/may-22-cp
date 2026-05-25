from fastapi import FastAPI
from app.mcp.tools.risk_score import router as risk_router
from app.mcp.tools.premium import router as premium_router
from app.mcp.tools.regulatory import router as reg_router

mcp_app = FastAPI(
    title="ProShield MCP Tool Server",
    version="1.0",
    description="Structured data tool server for the ProShield Commercial Insurance AI Copilot",
)

mcp_app.include_router(risk_router,    prefix="/tools/risk",       tags=["Risk Score"])
mcp_app.include_router(premium_router, prefix="/tools/premium",    tags=["Premium Benchmark"])
mcp_app.include_router(reg_router,     prefix="/tools/regulatory", tags=["Regulatory Minimums"])


@mcp_app.get("/health")
def health():
    return {
        "status": "ok",
        "tools": ["risk_score", "premium_benchmark", "regulatory_minimum"],
    }

# Run with:
# uvicorn app.mcp.server:mcp_app --host 0.0.0.0 --port 8001
